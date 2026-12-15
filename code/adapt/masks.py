"""Generate SAM box prompts, rank candidate masks and select reliable patch tokens."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import batched_nms


def _semantic_score(mask, features, text):
    if features is None or text is None or features.shape[-1] != text.numel():
        return 0.0
    height, width = features.shape[:2]
    # Preserve OpenCV's nearest-neighbor sampling for the semantic score.
    small = cv2.resize(mask.cpu().numpy().astype(np.float32), (width, height),
                       interpolation=cv2.INTER_NEAREST)
    selected = torch.from_numpy(small.astype(bool)).to(features.device)
    if not selected.any():
        return 0.0
    visual = F.normalize(features[selected].mean(dim=0), dim=-1)
    text = F.normalize(text.reshape(-1), dim=-1)
    if visual.dtype != text.dtype:
        return 0.0
    return max(0.0, torch.dot(visual, text).item())


def _soft_merge(masks, scores, features):
    """Discount a mask when higher-scoring masks cover the same semantic region."""
    height, width, channels = features.shape
    small = F.interpolate(masks[:, None].float(), size=(height, width), mode='nearest')[:, 0].bool()
    vectors = [features[m].mean(dim=0) if m.any() else features.new_zeros(channels) for m in small]
    # Empty masks give zero vectors. Normalize in FP32 so the epsilon is representable.
    vectors = F.normalize(torch.stack(vectors).float(), dim=-1)
    similarity = (vectors @ vectors.t()).clamp(0.0, 1.0)
    scores, order = torch.sort(scores, descending=True)
    masks = masks[order]
    similarity = similarity[order][:, order]

    flat = masks.flatten(1).float()
    overlap = torch.tril(flat @ flat.t(), diagonal=-1)
    coverage = overlap / (flat.sum(dim=1)[:, None] + 1e-6)
    penalty = (coverage * similarity).max(dim=-1)[0]
    return masks, scores * torch.pow((1.0 - penalty).clamp(min=0.0), 0.5)


@dataclass
class MaskSelector:
    predictor: object
    use_semantic: bool
    semantic_weight: float
    geo_weight: float
    cov_exp: float
    min_mask_area: int
    response_thresh_ratio: float
    score_thresh: float
    nms_iou_thresh: float
    topk_num: int
    use_soft_merging: bool

    @staticmethod
    def new_stats():
        return dict(total_images=0, total_classes_processed=0, total_masks_generated=0,
                    total_masks_kept=0, classes_refined=0, avg_score=[])

    def _boxes(self, response):
        contours, _ = cv2.findContours(response.cpu().numpy().astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours:
            if cv2.contourArea(contour) >= self.min_mask_area:
                x, y, width, height = cv2.boundingRect(contour)
                boxes.append([x, y, x + width, y + height])
        if not boxes:
            return None
        boxes = torch.tensor(boxes, dtype=torch.float32, device=response.device)
        return self.predictor.transform.apply_boxes_torch(boxes, tuple(response.shape))

    def _score(self, mask, prob, response, features, text):
        pixels = mask.float()
        purity = (pixels * prob).sum() / (pixels.sum() + 1e-6)
        coverage = (pixels * response).sum() / (response.sum() + 1e-6)
        geometric = purity.item() * (coverage.item() ** self.cov_exp)
        semantic = _semantic_score(mask, features, text) if self.use_semantic else 0.0
        return self.semantic_weight * semantic + self.geo_weight * geometric

    def _candidates(self, masks, prob, response, features, text):
        """Keep the first winning mask for each prompt, preserving the original tie order."""
        size = masks.shape[-2:]
        response = response.float()
        if prob.shape != size:
            prob = F.interpolate(prob[None, None], size, mode='bilinear', align_corners=False)[0, 0]
            response = F.interpolate(response[None, None], size, mode='nearest')[0, 0]
        for group in masks:
            best_score, best_mask = -1, None
            for mask in group:
                score = self._score(mask, prob, response, features, text)
                if score > best_score:
                    best_score, best_mask = score, mask
            if best_mask is None or best_score <= self.score_thresh:
                continue
            ys, xs = torch.where(best_mask)
            if xs.numel():
                box = torch.stack([xs.min(), ys.min(), xs.max(), ys.max()]).float()
                yield best_mask, best_score, box

    def select(self, prob, features, text, stats):
        stats['total_classes_processed'] += 1
        peak = prob.max()
        if peak < 0.1:
            return []
        response = prob > self.response_thresh_ratio * peak
        if response.sum() < self.min_mask_area:
            return []
        boxes = self._boxes(response)
        if boxes is None:
            return []
        try:
            masks, _, _ = self.predictor.predict_torch(
                point_coords=None, point_labels=None, boxes=boxes, multimask_output=True
            )
        except Exception:
            # Preserve the coarse prediction if SAM cannot process this class.
            return []
        stats['total_masks_generated'] += masks.shape[0] * masks.shape[1]
        candidates = list(self._candidates(masks, prob, response, features, text))
        if not candidates:
            return []

        masks, scores, boxes = zip(*candidates)
        scores = torch.tensor(scores, device=prob.device)
        groups = torch.zeros(len(candidates), dtype=torch.long, device=prob.device)
        keep = batched_nms(torch.stack(boxes), scores, groups, self.nms_iou_thresh)
        if self.topk_num > 0:
            keep = keep[:self.topk_num * 10]
        masks, scores = torch.stack(masks)[keep], scores[keep]
        if self.use_soft_merging and features is not None and len(keep):
            masks, scores = _soft_merge(masks, scores, features)
        scores = scores.tolist()
        stats['total_masks_kept'] += len(scores)
        stats['avg_score'].extend(scores)
        stats['classes_refined'] += int(bool(scores))
        return list(zip(masks, scores))


@dataclass
class Region:
    """Only the pooled feature and scalar evidence survive until the GRPO step."""

    cls_idx: int
    score: float
    feature: torch.Tensor
    purity: float
    entropy: float
    cover: float
    tokens: int


@dataclass
class CoreSelector:
    prob_thresh: float
    entropy_ratio: float
    text_sim_thresh: float
    min_tokens: int

    def select(self, mask, prob, features, entropy, text, cls_idx, score):
        """Return the reliable token mask and its pooled evidence for text adaptation."""
        if features is None or text.shape[-1] != features.shape[-1]:
            return None, None
        shape = features.shape[:2]
        small = F.interpolate(mask[None, None].float(), size=shape, mode='nearest')[0, 0].bool()
        mask_tokens = int(small.sum().item())
        if not mask_tokens:
            return None, None
        prob = resize_map(prob, shape).clamp(0.0, 1.0)
        visual = F.normalize(features.float(), dim=-1)
        prototype = F.normalize(text[cls_idx].float().reshape(-1), dim=-1)
        similarity = (visual * prototype.view(1, 1, -1)).sum(dim=-1)
        scale = float(np.log(max(len(text), 2)))
        core = (small & (prob > self.prob_thresh) & (entropy < self.entropy_ratio * scale)
                & (similarity > self.text_sim_thresh))
        tokens = int(core.sum().item())
        if tokens < self.min_tokens:
            return None, None
        feature = F.normalize(features[core].mean(dim=0).float(), dim=-1)
        purity = prob[core].mean().clamp(0.0, 1.0).item()
        mean_entropy = entropy[core].mean().clamp(min=0.0).item()
        cover = (tokens / mask_tokens) * purity
        return core, Region(cls_idx, score, feature, purity, mean_entropy, cover, tokens)


def resize_map(values, shape):
    return F.interpolate(values[None, None].float(), size=shape, mode='bilinear', align_corners=False)[0, 0]
