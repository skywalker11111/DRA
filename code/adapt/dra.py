"""Coordinate per-batch visual adaptation and per-image online refinement."""

import time

import torch
import torch.nn.functional as F

from utils.misc import aggregate_pred_patches
from utils.res import TextResidue
from utils.sam_backends import create_sam_predictor

from .cache import CoOccurrence, LocalGMM
from .grpo import update_text
from .masks import CoreSelector, MaskSelector, resize_map
from .records import ExperimentLog
from .vision import VisionAdapter


class DRA:
    """Adapt visual LayerNorms, refine masks, then update text and cache state."""

    def __init__(self, ovss_type, ovss_backbone, lr, classes, vision_outputs=(-1,),
                 alpha_cls=0.0, steps=10, prompt_dir='prompts.yaml',
                 runtime_calculation=False, device='cpu', use_sam_refinement=False,
                 sam_checkpoint='./weights/sam_vit_b_01ec64.pth', sam_model_type='vit_b',
                 semantic_weight=0.0, geo_weight=1.0, cov_exp=1.0, use_semantic=False,
                 topk_num=1, nms_iou_thresh=0.7, score_thresh=0.3,
                 response_thresh_ratio=0.5, min_mask_area=100,
                 patch_size=(224, 224), patch_stride=112,
                 use_soft_merging=False, use_local_cache=False, local_cache_alpha=1.0,
                 cache_min_mask_area=100, cache_score_thresh=0.05,
                 cache_max_entropy_thresh=10.0, local_cache_sample_stride=5,
                 log_statistics=False, log_filename='mask_stats.csv',
                 grpo_debug_log='grpo_stats.csv', save_dir='./save',
                 core_prob_thresh=0.5, core_entropy_ratio=0.7, core_text_sim_thresh=0.0,
                 core_min_tokens=1, text_residue_fp32=False, sam_backend='sam',
                 dataset=None, freetta_max_tokens_per_mask=256):
        self.dataset = dataset
        self.classes = classes if classes is not None else []
        self.patch_size = tuple(patch_size)
        self.patch_stride = patch_stride
        self.use_sam_refinement = use_sam_refinement
        self.text_residue_fp32 = text_residue_fp32
        self.runtime = runtime_calculation
        self.adapt_times = []
        self.eval_times = []
        self.processed_images = 0
        self.last_grpo_debug_rows = []
        self.log = ExperimentLog(save_dir, log_filename, grpo_debug_log) if log_statistics else None

        self.cache = LocalGMM(local_cache_sample_stride, freetta_max_tokens_per_mask, local_cache_alpha)
        self.use_local_cache = use_local_cache
        self.cache_min_mask_area = cache_min_mask_area
        self.cache_score_thresh = cache_score_thresh
        self.cache_max_entropy_thresh = cache_max_entropy_thresh
        self.vision = VisionAdapter(ovss_type, ovss_backbone, device, lr, vision_outputs,
                                    steps, alpha_cls, self.classes, prompt_dir)
        self.model = self.vision.model
        self.sam_stats = None
        if use_sam_refinement:
            _, predictor = create_sam_predictor(sam_backend, sam_model_type, sam_checkpoint, device)
            self.masks = MaskSelector(
                predictor, use_semantic, semantic_weight, geo_weight, cov_exp, min_mask_area,
                response_thresh_ratio, score_thresh, nms_iou_thresh, topk_num, use_soft_merging
            )
            self.cores = CoreSelector(core_prob_thresh, core_entropy_ratio, core_text_sim_thresh,
                                      max(1, int(core_min_tokens)))
            self.history = CoOccurrence(len(self.classes), device)
            self.reset_sam_stats()

    def reset_sam_stats(self):
        self.sam_stats = self.masks.new_stats()

    def reset(self):
        self.vision.reset()

    def adapt(self, x):
        self.reset()
        start = time.time()
        losses = self.vision.adapt(x)
        if self.runtime:
            self.adapt_times.append(time.time() - start)
        return losses

    @torch.no_grad()
    def evaluate(self, x, original_imgs=None, meta=None):
        start = time.time()
        grid = meta.get('patch_grid_shape') if meta else None
        shapes = meta.get('img_shape') if meta else None
        if self.use_sam_refinement and original_imgs is not None and grid is not None and shapes is not None:
            # Keep the same CLIP forward mode as the visual adaptation step.
            with torch.enable_grad():
                patches = self.vision.predict(x)
            coarse = aggregate_pred_patches(patches.detach(), grid, shapes, self.patch_size, self.patch_stride)
            results = []
            for i, image in enumerate(original_imgs):
                self.sam_stats['total_images'] += 1
                prediction = coarse[i] if image is None else self._refine(image, coarse[i], shapes[i])
                results.append(prediction)
                self.processed_images += 1
        else:
            results = self.vision.predict(x, save_weights=True)
        if self.runtime:
            self.eval_times.append(time.time() - start)
        return results

    def _fuse_cache_logits(self, cache_logits, coarse_logits_ori):
        """Blend cache and coarse logits using the dataset weights once the cache is ready."""
        if cache_logits is None:
            return coarse_logits_ori.clone()
        if self.dataset == 'CityscapesDataset':
            return 0.99 * cache_logits + 0.01 * coarse_logits_ori
        return 0.6 * cache_logits + 0.4 * coarse_logits_ori

    def _cache_action(self, score, area, entropy, core):
        """Report the first failed criterion in the same order as the mask CSV."""
        if not score >= self.cache_score_thresh:
            return 'Rejected_Low_Score'
        if area < self.cache_min_mask_area:
            return 'Rejected_Small_Area'
        if not entropy < self.cache_max_entropy_thresh:
            return 'Rejected_High_Entropy'
        if core is None:
            return 'Rejected_No_Core'
        return 'Update_Cache'

    def _refine(self, image, coarse, shape):
        size = image.shape[:2]
        coarse = F.interpolate(coarse[None], size=size, mode='bilinear', align_corners=False)[0]
        text = self.vision.text[-1]
        residue = TextResidue(text)
        if self.text_residue_fp32:
            residue = residue.float()
        prototypes = residue(text)

        self.masks.predictor.set_image(image)
        try:
            features = None
            if self.masks.use_semantic or self.use_local_cache:
                features = self.vision.spatial_features(image, shape)
            # Read the cache before learning from any masks in this image.
            cache_logits = self.cache.logits(features, size) if self.use_local_cache else None
            fused = self._fuse_cache_logits(cache_logits, coarse)
            prior = self.history.prior
            refined, regions, scores = self._refine_masks(fused, coarse, features, prototypes, prior)

            updated, rows = update_text(residue, text, prototypes, regions, list(scores),
                                        prior, self.processed_images)
            if rows:
                self.last_grpo_debug_rows = rows
                if self.log:
                    self.log.grpo(rows)
            if updated is not None and self.use_local_cache:
                self.cache.calibrate(updated)
            self.history.update(scores)
        finally:
            self.masks.predictor.reset_image()
        return F.interpolate(refined[None], size=shape, mode='bilinear', align_corners=False)[0]

    def _refine_masks(self, fused, coarse, features, prototypes, prior):
        probs = fused.softmax(dim=0)
        entropy = -(probs * fused.log_softmax(dim=0)).sum(dim=0)
        grid_entropy = None
        if features is not None:
            grid_entropy = resize_map(entropy, features.shape[:2]).clamp(min=0.0)

        # Class evidence grows in prediction order. Each E-step sees only classes found so far.
        scores = {}
        regions = []
        for idx, prob in enumerate(probs):
            name = self.classes[idx] if idx < len(self.classes) else str(idx)
            if name.lower() == 'background':
                continue
            masks = self.masks.select(prob, features, self.vision.text[-1, idx], self.sam_stats)
            if not masks:
                continue
            scores[idx] = max(score for _, score in masks)
            for mask, score in masks:
                area = mask.sum().item()
                mean_entropy = entropy[mask].mean().item() if area else 0.0
                core, region = self.cores.select(mask, prob, features, grid_entropy, prototypes, idx, score)
                # GRPO also uses valid cores from masks that fail a cache threshold.
                if region is not None:
                    regions.append(region)
                action = self._cache_action(score, area, mean_entropy, core)
                if self.log:
                    self.log.mask(self.processed_images, idx, name, score, mean_entropy,
                                  area, prob.numel(), action)
                if self.use_local_cache and action == 'Update_Cache':
                    self.cache.update(features, core, grid_entropy, prototypes, list(scores), prior)

                boosted = torch.maximum(fused[idx], coarse[idx] + 5.0 * score)
                fused[idx] = torch.where(mask, boosted, fused[idx])
        return fused, regions, scores
