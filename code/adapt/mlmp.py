"""组合多层视觉适应、SAM 掩码筛选、文本残差更新和局部在线 GMM。"""

import time
import copy
import cv2
import numpy as np
import csv
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision.ops import batched_nms
from ovss import load_ovss
from utils.misc import load_prompts_from_yaml, print_clip_parameters, print_optimizer_parameters, aggregate_pred_patches
from utils.res import TextResidue
from utils.sam_backends import create_sam_predictor
from .gmm_covariance import OnlineCovariance, validate_covariance_config

REFERENCE_PROMPT = 'a photo of a {}'


class RobustPromptSampler:
    """
    Scoring module for SAM mask candidates based on Semantic Consistency + Geometric metrics.
    """

    def __init__(self, alpha=0.0, beta=1.0, exp=1.0, use_semantic=False):#为SAM生成的候选掩码打分，结合语义一致性和几何质量指标。
        self.alpha = alpha#语义分数权重
        self.beta = beta#几何分数权重
        self.exp = exp#指数覆盖调节
        self.use_semantic = use_semantic# 是否启用语义评分

    def compute_semantic_score(self, mask, visual_feature_map, text_embedding, device):#计算掩码区域的视觉特征与文本嵌入的余弦相似度
        if visual_feature_map is None or text_embedding is None:
            return 0.0

        try:
            feat_h, feat_w = visual_feature_map.shape[:2]
            mask_resized = cv2.resize(#调整掩码尺寸：将掩码调整到特征图大小
                mask.astype(np.float32),
                (feat_w, feat_h),
                interpolation=cv2.INTER_NEAREST
            ).astype(bool)

            mask_tensor = torch.from_numpy(mask_resized).to(device)

            if mask_tensor.sum() == 0:
                return 0.0

            masked_features = visual_feature_map[mask_tensor]
            avg_visual_feat = masked_features.mean(dim=0)
            avg_visual_feat = F.normalize(avg_visual_feat, p=2, dim=-1)#L2归一化
            text_emb_norm = F.normalize(text_embedding, p=2, dim=-1)
            cosine_sim = torch.dot(avg_visual_feat, text_emb_norm).item()#计算文本和视觉的余弦相似度
            semantic_score = max(0.0, cosine_sim)
            return semantic_score

        except Exception:
            return 0.0

    def get_mask_scores(self, mask, prob_map, high_response_mask,
                        visual_feature_map=None, text_embedding=None, device=None):
        if device is None:
            device = prob_map.device

        mask_tensor = torch.from_numpy(mask.astype(np.float32)).to(device)
        mask_area = mask_tensor.sum() + 1e-6

        purity = (mask_tensor * prob_map).sum() / mask_area
        intersection = (mask_tensor * high_response_mask.float()).sum()
        coverage = intersection / (high_response_mask.float().sum() + 1e-6)

        semantic_score = 0.0
        if self.use_semantic:
            if visual_feature_map is not None and text_embedding is not None:
                vis_dim = visual_feature_map.shape[-1]
                text_dim = text_embedding.shape[-1] if text_embedding.dim() > 0 else 1

                if vis_dim == text_dim:
                    semantic_score = self.compute_semantic_score(
                        mask, visual_feature_map, text_embedding, device
                    )

        geometric_score = purity.item() * (coverage.item() ** self.exp)
        score = self.alpha * semantic_score + self.beta * geometric_score

        metrics = {
            'purity': purity.item(),
            'coverage': coverage.item(),
            'semantic': semantic_score,
            'geometric': geometric_score,
            'score': score
        }

        return score, metrics


class MLMP:
    """
    Multi-Layer Multi-Prompt adaptation with CLIP-based Semantic Consistency refinement
    and Online Test-Time Cache with Herding.
    """

    # 交叉熵使用独立日志列，避免将其损失误记为 GRPO 的策略损失。
    _RELIABILITY_CE_LOG_FIELDS = (
        'img_idx', 'epoch', 'num_items', 'weight_mean', 'weight_sum',
        'ce_loss', 'kl_loss', 'total_loss', 'grad_norm',
        'residual_norm', 'chosen_prob_delta',
    )

    def __init__(self, ovss_type, ovss_backbone, lr, classes, vision_outputs=(-1,),
                 alpha_cls=0.0, steps=10, prompt_dir='prompts.yaml',
                 prompt_integration='loss', runtime_calculation=False,
                 device='cpu',
                 # Semantic Consistency parameters
                 use_sam_refinement=False,
                 sam_checkpoint='./weights/sam_vit_b_01ec64.pth',
                 sam_model_type='vit_b',
                 semantic_weight=0.0,
                 geo_weight=1.0,
                 cov_exp=1.0,
                 use_semantic=False,
                 prompt_type='box',
                 post_process='nms',
                 topk_num=1,
                 nms_iou_thresh=0.7,
                 score_thresh=0.3,
                 response_thresh_ratio=0.5,
                 min_mask_area=100,  # Prompt 生成专用
                 num_sample_points=10,
                 patch_size=(224, 224),
                 patch_stride=112,
                 # === 双缓存参数 ===
                 use_soft_merging=False,
                # Global Cache
                use_global_cache=False,
                global_cache_capacity=20,
                global_cache_beta=5.0,
                global_cache_alpha=1.0,
                # Local Cache
                use_local_cache=False,
                local_cache_capacity=100,
                local_cache_beta=10.0,
                local_cache_alpha=1.0,
                 # Fusion
                 temperature=15.0,
                 # Herding (Common)
                 use_herding=False,
                 herding_overshoot_factor=1.0,
                 use_mode_in_herding=False,
                 # === Cache 作用域控制 ===
                 use_cache_for_prompt=True,
                 use_cache_for_final=True,
                 # === 新增：消融实验参数 ===
                 area_threshold_type='ratio',
                 cache_min_mask_area=100,
                 cache_min_mask_ratio=0.001,
                 cache_score_thresh=0.05,
                 cache_max_entropy_thresh=10.0,
                 local_cache_sample_stride=5,
                 log_statistics=False,
                 log_filename='mask_stats.csv',
                 grpo_debug_log='grpo_stats.csv',
                 save_dir='./save',
                 grpo_lr=1e-4,
                 grpo_num_epochs=3,
                 grpo_clip_ratio=0.2,
                 grpo_kl_coef=0.01,
                 grpo_reward_quality_weight=0.7,
                 grpo_reward_purity_weight=0.2,
                 grpo_reward_co_weight=0.2,
                 grpo_reward_entropy_weight=0.1,
                 grpo_reward_core_cover_weight=0.2,
                 grpo_min_reward_std=1e-4,
                 core_prob_thresh=0.5,
                 core_entropy_ratio=0.7,
                 core_text_sim_thresh=0.0,
                 core_min_tokens=1,
                 text_residue_objective='grpo',
                 reliability_ce_kl_coef=0.0,
                 text_residue_fp32=False,
                 sam_backend='sam',
                 sam_preserve_rng=False,
                 gmm_covariance_type='shared_diag',
                 gmm_cov_rank=16,
                 gmm_cov_reg=1e-4,
                 gmm_init_count=1.0,
                 gmm_init_cov_scale=1.0,
                 dataset=None,
                 freetta_max_tokens_per_mask=256,
                 ):
        """Initialize MLMP with Semantic Consistency, Soft Merging, and Dual Cache."""
        self.ovss_type = ovss_type
        self.ovss_backbone = ovss_backbone
        self.lr = lr
        self.classes = classes if classes is not None else []
        self.vision_outputs = vision_outputs
        print(f"+++ Vision output layers: {self.vision_outputs}")

        self.alpha_cls = alpha_cls
        self.steps = steps
        self.prompt_dir = prompt_dir
        self.runtime = runtime_calculation
        self.device = device
        self.sam_backend = sam_backend
        self.sam_preserve_rng = bool(sam_preserve_rng)

        # 原共享对角方法保持默认，新增模式只替换协方差统计与判别。
        validate_covariance_config(gmm_covariance_type, gmm_cov_rank, gmm_cov_reg)
        self.gmm_covariance_type = gmm_covariance_type
        self.gmm_cov_rank = gmm_cov_rank
        self.gmm_cov_reg = gmm_cov_reg
        self.gmm_covariance = None
        print(f'+++ GMM covariance: {gmm_covariance_type}; rank={gmm_cov_rank}; reg={gmm_cov_reg:g}')

        # 初始化消融仅改变原共享对角 GMM 的先验强度和初始方差，默认值保持原行为。
        if not np.isfinite(gmm_init_count) or gmm_init_count <= 0:
            raise ValueError('GMM 初始有效计数必须是有限正数')
        if not np.isfinite(gmm_init_cov_scale) or gmm_init_cov_scale <= 0:
            raise ValueError('GMM 初始协方差尺度必须是有限正数')
        if gmm_covariance_type != 'shared_diag' and (gmm_init_count != 1 or gmm_init_cov_scale != 1):
            raise ValueError('初始化超参数消融仅支持原 shared_diag 模式')
        self.gmm_init_count = float(gmm_init_count)
        self.gmm_init_cov_scale = float(gmm_init_cov_scale)
        print(f'+++ GMM initialization: N_k0={self.gmm_init_count:g}; '
              f'Sigma0={self.gmm_init_cov_scale:g}*I')

        # 两种目标共享观测和更新预算，仅替换文本残差的优化目标。
        if text_residue_objective not in ('grpo', 'reliability_ce'):
            raise ValueError(f'不支持的文本残差目标：{text_residue_objective}')
        if not np.isfinite(reliability_ce_kl_coef) or reliability_ce_kl_coef < 0:
            raise ValueError('可靠性交叉熵的 KL 系数必须是有限非负数')
        self.text_residue_objective = text_residue_objective
        self.text_residue_fp32 = bool(text_residue_fp32) or text_residue_objective == 'reliability_ce'
        self.reliability_ce_kl_coef = float(reliability_ce_kl_coef)
        print(f'+++ TextResidue objective: {self.text_residue_objective}')
        print(f'+++ TextResidue precision: {"float32" if self.text_residue_fp32 else "original float16"}')

        # Semantic Consistency parameters
        self.use_sam_refinement = use_sam_refinement
        self.semantic_weight = semantic_weight
        self.geo_weight = geo_weight
        self.cov_exp = cov_exp
        self.use_semantic = use_semantic
        self.prompt_type = prompt_type
        self.post_process = post_process
        self.topk_num = topk_num
        self.nms_iou_thresh = nms_iou_thresh
        self.score_thresh = score_thresh
        self.response_thresh_ratio = response_thresh_ratio
        self.min_mask_area = min_mask_area  # 用于 Prompt 生成
        self.num_sample_points = num_sample_points
        self.patch_size = patch_size if isinstance(patch_size, tuple) else tuple(patch_size)
        self.patch_stride = patch_stride

        # === 双缓存参数 ===
        self.use_soft_merging = use_soft_merging

        # Global Cache (Mask-level)
        self.use_global_cache = use_global_cache
        self.global_cache_capacity = global_cache_capacity
        self.global_cache_beta = global_cache_beta
        self.global_cache_alpha = global_cache_alpha

        # Local Cache (Pixel-level)
        self.use_local_cache = use_local_cache
        self.local_cache_capacity = local_cache_capacity
        self.local_cache_beta = local_cache_beta
        self.local_cache_alpha = local_cache_alpha

        # 数据集名称由启动参数传入，决定局部缓存与粗分割预测的融合比例。
        self.dataset = dataset
        self.temperature = temperature

        # === 新增：Cache 作用域控制与评分 ===
        self.use_cache_for_prompt = use_cache_for_prompt
        self.use_cache_for_final = use_cache_for_final

        # === 保存消融实验参数 ===
        self.area_threshold_type = area_threshold_type
        self.cache_min_mask_area = cache_min_mask_area      # 用于 Cache 更新 (pixel)
        self.cache_min_mask_ratio = cache_min_mask_ratio    # 用于 Cache 更新 (ratio)
        self.cache_score_thresh = cache_score_thresh
        self.cache_max_entropy_thresh = cache_max_entropy_thresh
        if local_cache_sample_stride < 1:
            raise ValueError('local_cache_sample_stride 必须为正整数')
        self.local_cache_sample_stride = local_cache_sample_stride
        # 单个掩码的上限作用于按熵采样后的 token，加载模型前先排除无效配置。
        if freetta_max_tokens_per_mask < 1:
            raise ValueError('freetta_max_tokens_per_mask 必须为正整数')
        self.freetta_max_tokens_per_mask = freetta_max_tokens_per_mask

        # === 日志 ===
        self.log_statistics = log_statistics
        self.log_path = os.path.join(save_dir, log_filename)
        self.grpo_log_path = os.path.join(save_dir, grpo_debug_log) if grpo_debug_log else None
        self.reliability_ce_log_path = os.path.join(save_dir, 'reliability_ce_stats.csv')
        self.last_reliability_ce_debug_rows = []
        self.processed_images = 0  # 添加全局图像计数器
        if self.log_statistics:
            os.makedirs(save_dir, exist_ok=True)
            if not os.path.exists(self.log_path):
                with open(self.log_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['img_idx', 'class_idx', 'class_name', 'score', 'entropy', 'area', 'ratio', 'action'])
            if self.grpo_log_path and not os.path.exists(self.grpo_log_path):
                with open(self.grpo_log_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        'img_idx', 'epoch', 'num_items', 'reward_mean', 'reward_std',
                        'advantage_std', 'pg_loss', 'kl_loss', 'total_loss',
                        'ratio_mean', 'ratio_std', 'clip_frac', 'grad_norm',
                        'residual_norm', 'chosen_prob_delta',
                        'core_purity_mean', 'core_entropy_quality_mean',
                        'core_cover_mean', 'core_token_mean'
                    ])
            if self.text_residue_objective == 'reliability_ce' and not os.path.exists(self.reliability_ce_log_path):
                with open(self.reliability_ce_log_path, 'w', newline='') as f:
                    csv.writer(f).writerow(self._RELIABILITY_CE_LOG_FIELDS)

        # Load OVSS model
        self.model, self.tokenize = load_ovss(self.ovss_type, self.ovss_backbone, device=self.device)

        if self.prompt_dir:
            self.prompt_templates = load_prompts_from_yaml(prompt_dir)
            print(f"Number of prompt templates: {len(self.prompt_templates)}")
        else:
            self.prompt_templates = [REFERENCE_PROMPT]

        assert prompt_integration in ['loss', 'text']
        self.prompt_integration = prompt_integration

        # Setup LayerNorm gradients
        self.model.transformer.requires_grad_(False)
        self.model.ln_final.requires_grad_(False)
        self.model.token_embedding.requires_grad_(False)
        self.model.visual = self.set_ln_grads(self.model.visual)

        params, _ = self.collect_ln_params(self.model.visual)
        print_clip_parameters(self.model)

        self.optimizer = optim.Adam(params, lr=self.lr, betas=(0.9, 0.999), weight_decay=0.0)
        print_optimizer_parameters(self.optimizer, self.model)

        self.model_state, self.optimizer_state = self.copy_model_and_optimizer(self.model, self.optimizer)

        # Extract text features
        with torch.no_grad():
            self.text_x = self.extract_text_embeddings(self.classes, self.prompt_templates, average=True).squeeze()
        if self.gmm_covariance_type == 'low_rank' and self.gmm_cov_rank >= self.text_x.shape[-1]:
            raise ValueError(f'低秩维数 {self.gmm_cov_rank} 必须小于特征维数 {self.text_x.shape[-1]}')

        # Initialize SAM if enabled
        if self.use_sam_refinement:
            print(f"\n{'='*60}")
            print(f"+++ SAM REFINEMENT ENABLED +++")
            print(f"+++ SAM model: {sam_model_type} from {sam_checkpoint}")
            # 从项目内加载 SAM，为后续提示分割构建预测器。
            self.sam_model, self.sam_predictor = create_sam_predictor(
                sam_backend, sam_model_type, sam_checkpoint, device,
                preserve_rng=self.sam_preserve_rng,
            )

            self.sampler = RobustPromptSampler(
                alpha=semantic_weight,
                beta=geo_weight,
                exp=cov_exp,
                use_semantic=use_semantic
            )
            print(f"+++ Semantic Consistency: weight={semantic_weight}, use_semantic={use_semantic}")
            print(f"+++ Geometric: weight={geo_weight}, exp={cov_exp}")
            print(f"+++ Prompt type: {prompt_type}, Post-process: {post_process}")
            print(f"+++ Score threshold: {score_thresh}, Response ratio: {response_thresh_ratio}")
            print(f"+++ Patch size: {self.patch_size}, Patch stride: {self.patch_stride}")
            print(f"+++ Soft Merging: {'Enabled' if self.use_soft_merging else 'Disabled'}")
            print(f"+++ Global Cache: {'Enabled' if self.use_global_cache else 'Disabled'}")
            print(f"+++ Local Cache: {'Enabled' if self.use_local_cache else 'Disabled'}")
            if self.use_local_cache:
                print(f"+++   Local GMM logits enabled")
            if self.use_global_cache or self.use_local_cache:
                print(f"+++ Cache for Prompt: {'Enabled' if self.use_cache_for_prompt else 'Disabled'}")
                print(f"+++ Cache for Final: {'Enabled' if self.use_cache_for_final else 'Disabled'}")
                print(f"+++ Temperature: {self.temperature}")
                print(f"+++ Safety Gate: Score>={self.cache_score_thresh}, Entropy<{self.cache_max_entropy_thresh}")
            print(f"+++ Mode: Threshold Type = {self.area_threshold_type}")
            print(f"+++ Strategy: Entropy Stride {self.local_cache_sample_stride} + Local GMM Update")
            print(f"{'='*60}\n")

            self.sam_stats = {
                'total_images': 0,
                'total_classes_processed': 0,
                'total_masks_generated': 0,
                'total_masks_kept': 0,
                'classes_refined': 0,
                'avg_score': [],
            }
        else:
            print(f"\n{'='*60}")
            print(f"+++ SAM REFINEMENT DISABLED +++")
            print(f"{'='*60}\n")
            self.sam_model = None
            self.sam_predictor = None
            self.sampler = None
            self.sam_stats = None

        if self.runtime:
            self.adapt_times = []
            self.eval_times = []
        # =========================
        # FreeTTA-in-LocalCache (GMM + Online EM)
        # =========================
        self.use_freetta_local = True  # 只用 local_cache 时建议 True
        self.freetta_beta = 4.5        # 论文里 beta 的量级，dense 任务可调
        self.freetta_eps = 1e-6
        # 使用启动脚本传入的步长，确保采样与日志和结果目录中的设置一致。
        self.freetta_stride = self.local_cache_sample_stride

        # 共享对角协方差（强烈建议）
        self.freetta_shared_diag = self.gmm_covariance_type == 'shared_diag'
        self.freetta_var_min = 1e-4
        self.freetta_var_max = 10.0

        # GMM 统计量：延迟到第一次拿到 text residual 后初始化
        self.local_gmm = {
            "initialized": False,
            "mu": None,     # [C, D]
            "var": None,    # 原共享对角矩阵为 [D,D]；新增模式由 gmm_covariance 管理
            "pi": None,     # [C]
            "N": None,      # [C]
            "n_eff": None   # scalar
        }
        # === 类别间共现关系建模 ===
        C = len(self.classes)
        self.use_co_occurrence = True          # 开关，可通过参数控制
        self.co_occurrence_lambda = 0.2        # 条件先验注入强度
        self.co_occurrence_warmup = 50         # 积累多少有效类别样本后才启用
        self.co_occurrence_matrix = torch.ones(C, C, device=self.device) / max(C, 1)  # [C, C]
        self.co_occurrence_counts = torch.zeros(C, C, device=self.device)              # [C, C]
        self.class_presence_counts = torch.zeros(C, device=self.device)               # [C]
        self.co_occurrence_matrix.fill_diagonal_(1.0)
        self.grpo_lr = grpo_lr
        self.grpo_num_epochs = max(1, int(grpo_num_epochs))
        self.grpo_clip_ratio = grpo_clip_ratio
        self.grpo_kl_coef = grpo_kl_coef
        self.grpo_temperature = 10.0
        self.grpo_reward_quality_weight = grpo_reward_quality_weight
        self.grpo_reward_purity_weight = grpo_reward_purity_weight
        self.grpo_reward_co_weight = grpo_reward_co_weight
        self.grpo_reward_entropy_weight = grpo_reward_entropy_weight
        self.grpo_reward_core_cover_weight = grpo_reward_core_cover_weight
        self.grpo_min_group_size = 2
        self.grpo_min_reward_std = grpo_min_reward_std
        self.grpo_reward_tie_break = 0.05
        self.grpo_wrong_threshold = 0.20
        self.grpo_abstain_threshold = 0.35
        self.grpo_generic_threshold = 0.50
        self.grpo_specific_threshold = 0.65
        self.grpo_more_specific_threshold = 0.80
        self.core_prob_thresh = core_prob_thresh
        self.core_entropy_ratio = core_entropy_ratio
        self.core_text_sim_thresh = core_text_sim_thresh
        self.core_min_tokens = max(1, int(core_min_tokens))
        self.last_grpo_debug_rows = []

    def _init_or_calibrate_local_gmm(self, text_proto: torch.Tensor, calibrate_only=False, momentum=0.0):
        """
        text_proto: [C, D] 残差后的文本原型（clip_weights_residual）
        calibrate_only: True 表示不强行重置，只把 mu 朝 text_proto 拉一点
        momentum: 校准强度，0 表示不校准，0.01~0.1 较稳
        """
        if text_proto is None:
            return
        C, D = text_proto.shape
        device = text_proto.device
        eps = self.freetta_eps

        text_proto = F.normalize(text_proto, p=2, dim=-1).detach().float()

        if (not self.local_gmm["initialized"]) or (self.local_gmm["mu"] is None):
            # 均值沿用残差文本原型；仅首次初始化应用 sI，后续校准不重置在线统计。
            self.local_gmm["mu"] = text_proto.clone()
            if getattr(self, 'gmm_covariance_type', 'shared_diag') == 'shared_diag':
                self.local_gmm["var"] = torch.eye(D, device=device, dtype=text_proto.dtype)#[D,D]
                initial_scale = getattr(self, 'gmm_init_cov_scale', 1.0)
                if initial_scale != 1.0:
                    self.local_gmm['var'].mul_(initial_scale)
            else:
                self.gmm_covariance = OnlineCovariance(
                    self.gmm_covariance_type, C, D, device, rank=self.gmm_cov_rank,
                    regularization=self.gmm_cov_reg, var_min=self.freetta_var_min,
                    var_max=self.freetta_var_max,
                )
                # 新模式的实际统计由专用对象管理，不用占位矩阵冒充实际协方差。
                self.local_gmm['var'] = None
            self.local_gmm["pi"] = torch.ones(C, device=device, dtype=text_proto.dtype) / float(C)
            # 总有效计数必须同步设为 C×N_k0，使均值与协方差使用一致的先验强度。
            initial_count = getattr(self, 'gmm_init_count', 1.0)
            self.local_gmm["N"] = torch.ones(C, device=device, dtype=text_proto.dtype)
            if initial_count != 1.0:
                self.local_gmm['N'].mul_(initial_count)
            self.local_gmm["n_eff"] = torch.tensor(float(C) * initial_count, device=device, dtype=text_proto.dtype)
            self.local_gmm["initialized"] = True
            return

        # 已初始化：可选校准（让 mu 轻微对齐新的 residual text proto）
        if calibrate_only and momentum > 0.0:
            mu = self.local_gmm["mu"]
            mu = F.normalize((1.0 - momentum) * mu + momentum * text_proto, p=2, dim=-1)
            self.local_gmm["mu"] = mu


    @torch.no_grad()
    def _gmm_e_step(self, X: torch.Tensor, confirmed_classes=None):
        """
        X: [B, D] (L2 normalized)
        confirmed_classes: List[int]，当前图像已确认存在的类别，用于条件先验注入
        return gamma: [B, C]
        """
        eps = self.freetta_eps
        X = X.float()
        mu = self.local_gmm["mu"].float()
        pi = self.local_gmm["pi"].float()

        if getattr(self, 'gmm_covariance_type', 'shared_diag') == 'shared_diag':
            var_mat = self.local_gmm["var"].float()
            var_diag = torch.diagonal(var_mat, offset=0).contiguous()   # [D]
            dist2 = ((X[:, None, :] - mu[None, :, :]) ** 2
                    / (var_diag[None, None, :] + eps)).sum(dim=-1)     # [B, C]
        else:
            dist2 = self.gmm_covariance.mahalanobis(X, mu)
        # 先准备全局先验的 log
        base_log_prior = torch.log(pi.clamp(min=eps))               # [C]

        # 默认只用全局先验
        final_log_prior = base_log_prior

        # === 条件先验注入：改成“插值先验”而不是直接叠加 ===
        if (self.use_co_occurrence
                and confirmed_classes is not None
                and len(confirmed_classes) > 0
                and self.class_presence_counts.sum() > self.co_occurrence_warmup):

            confirmed_t = torch.tensor(
                confirmed_classes, dtype=torch.long, device=self.device
            )

            # [C]，由已确认类别得到条件先验
            co_prior = self.co_occurrence_matrix[confirmed_t].mean(dim=0)
            co_prior = co_prior.clamp(min=eps)

            cond_log_prior = torch.log(co_prior)                    # [C]

            lam = self.co_occurrence_lambda
            lam = max(0.0, min(1.0, lam))  # 建议限制在 [0, 1]

            # 插值先验：
            # log p_final = (1-lam) log P(y) + lam log q(y|S)
            final_log_prior = (1.0 - lam) * base_log_prior + lam * cond_log_prior

        # 最终 logits
        logits = final_log_prior[None, :] - 0.5 * dist2            # [B, C]
        if getattr(self, 'gmm_covariance_type', 'shared_diag') == 'class_specific_full':
            # 类别独立矩阵的体积项随类别变化，不能像共享矩阵一样省略。
            logits = logits - 0.5 * self.gmm_covariance.logdet()[None, :]

        gamma = torch.softmax(logits, dim=1)
        return gamma

    def _compute_semantic_ios(self, masks, obj_sim):
        n_masks = masks.shape[0]
        if n_masks == 0:
            return torch.zeros(0, device=masks.device)

        flat_masks = masks.flatten(1).float()
        inter_num = flat_masks @ flat_masks.t()
        inter_num.fill_diagonal_(0.0)
        inter_num = torch.tril(inter_num, diagonal=0)
        pos_num = flat_masks.sum(dim=1)
        _ios = inter_num / (pos_num[:, None] + 1e-6)

        if obj_sim is not None:
            _ios = _ios * obj_sim

        ios = _ios.max(dim=-1)[0]
        return ios

    def _post_process_masks(self, candidates, cls_idx=None, spatial_feature_map=None):
        if not candidates:
            return [], []

        masks_list = [c['mask'] for c in candidates]
        scores = torch.tensor([c['score'] for c in candidates], device=self.device)
        boxes = torch.stack([c['box'] for c in candidates])
        masks_tensor = torch.stack(masks_list)

        if self.post_process == 'nms':
            idxs = torch.zeros(len(candidates), dtype=torch.long, device=self.device)
            keep = batched_nms(boxes, scores, idxs, self.nms_iou_thresh)
            if self.topk_num > 0:
                keep = keep[:self.topk_num * 10]

        elif self.post_process == 'topk':
            k = min(self.topk_num, len(candidates))
            _, keep = torch.topk(scores, k)

        elif self.post_process == 'none':
            keep = torch.arange(len(candidates), device=self.device)
        else:
            raise ValueError(f"Unknown post_process strategy: {self.post_process}")

        if self.use_soft_merging and spatial_feature_map is not None and len(keep) > 0:
            scores_out = scores[keep]
            masks_out_binary = masks_tensor[keep]

            feat_H, feat_W, D = spatial_feature_map.shape

            masks_small = F.interpolate(
                masks_out_binary.unsqueeze(1).float(),
                size=(feat_H, feat_W),
                mode='nearest'
            ).squeeze(1).bool()

            obj_feats_out = []
            for i in range(len(keep)):
                m = masks_small[i]
                if m.sum() > 0:
                    f = spatial_feature_map[m].mean(dim=0)
                else:
                    f = torch.zeros(D, device=self.device, dtype=spatial_feature_map.dtype)
                obj_feats_out.append(f)

            obj_feats_out = torch.stack(obj_feats_out)
            # 小掩码可能不覆盖任何特征 token；FP32 可避免半精度零向量的 eps 下溢。
            obj_feats_out = F.normalize(obj_feats_out.float(), p=2, dim=-1)

            obj_sim = obj_feats_out @ obj_feats_out.t()
            obj_sim = obj_sim.clamp(min=0.0, max=1.0)

            sorted_vals, sorted_idx = torch.sort(scores_out, descending=True)

            masks_out_binary_sorted = masks_out_binary[sorted_idx]
            obj_sim_sorted = obj_sim[sorted_idx][:, sorted_idx]

            ios = self._compute_semantic_ios(masks_out_binary_sorted, obj_sim_sorted)
            # 余弦和 IoS 的理论范围为 [0, 1]，防止舍入误差导致负数开方。
            score_decay = (1.0 - ios).clamp(min=0.0)
            scores_decayed = sorted_vals * torch.pow(score_decay, 0.5)

            final_masks_tensor = masks_out_binary_sorted
            final_scores_tensor = scores_decayed

        else:
            final_masks_tensor = masks_tensor[keep]
            final_scores_tensor = scores[keep]

        final_masks = [m for m in final_masks_tensor]
        final_scores = final_scores_tensor.tolist()

        return final_masks, final_scores

    def adapt(self, x):
        self.reset()
        loss_report = self.perform_adaptation(x)
        return loss_report

    @torch.no_grad()
    def evaluate(self, x, original_imgs=None, meta=None):#主评估流程 x:clip输入的图像patch
        t1 = time.time()

        patch_grid_shape = None
        image_shapes = None
        if meta is not None:#meta:包含Patch网格信息
            patch_grid_shape = meta.get('patch_grid_shape')
            image_shapes = meta.get('img_shape')

        if self.use_sam_refinement and original_imgs is not None and patch_grid_shape is not None and image_shapes is not None:
            results = self._evaluate_with_sam(x, original_imgs, patch_grid_shape, image_shapes)#使用sam
        else:

            logits, _, _ = self.model(x, self.text_x[-1], True, vision_outputs=self.vision_outputs,
                                      interpolate=True, vision_out_type="adaptive_weighted_mean",
                                      save_weights=True)
            results = logits[0]

        t2 = time.time()
        if self.runtime:
            self.eval_times.append(t2 - t1)

        return results

    def _extract_spatial_features(self, img_np, target_shape):
        '''
        输入:img_np(numpy 的 H*W*3 图像）和 target_shape=(H_t, W_t)
        输出:spatial_feature_map(大小约为 grid_h × grid_w × C 的特征图)，其中每个格子对应 ViT 的一个 patch token。
        '''
        mean = torch.tensor([122.7709, 116.7460, 104.0937], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([68.5005, 66.6322, 70.3232], device=self.device).view(1, 3, 1, 1)

        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        img_tensor = F.interpolate(img_tensor, size=target_shape, mode='bilinear', align_corners=False)
        img_tensor = (img_tensor - mean) / std

        features = self.model.encode_image(
            img_tensor,
            output_layers=(-1,),
            out_type="mean"
        )

        spatial_tokens = features[:, 1:, :]

        if hasattr(self.model.visual, 'proj') and self.model.visual.proj is not None:
            proj_matrix = self.model.visual.proj
            proj_in_dim, proj_out_dim = proj_matrix.shape

            if proj_in_dim == spatial_tokens.shape[-1]:
                spatial_tokens = spatial_tokens @ proj_matrix

        n_patches = spatial_tokens.shape[1]
        patch_size = self.model.visual.patch_size
        grid_h = target_shape[0] // patch_size
        grid_w = target_shape[1] // patch_size

        if grid_h * grid_w != n_patches:
            grid_size = int(n_patches ** 0.5)
            grid_h, grid_w = grid_size, grid_size

        spatial_feature_map = spatial_tokens.reshape(1, grid_h, grid_w, -1).squeeze(0)
        return spatial_feature_map

    def _fuse_cache_logits(self, cache_logits, coarse_logits_ori):
        """按数据集融合预测。缓存尚未建立时保留完整的粗分割结果。"""
        if cache_logits is None:
            return coarse_logits_ori.clone()
        if self.dataset == 'CityscapesDataset':
            return 0.99 * cache_logits + 0.01 * coarse_logits_ori
        return 0.6 * cache_logits + 0.4 * coarse_logits_ori

    def _evaluate_with_sam(self, x, original_imgs, patch_grid_shape, image_shapes, reset_text_residue=True):
        """Evaluation with SAM-based mask refinement and dual cache (Global+Local)."""

        for img_idx, img_np in enumerate(original_imgs):#img_np: 当前图像的NumPy数组 [H, W, 3]
            text_residue = None
            optimizer = None
            clip_weights_residual = self.text_x[-1]
            with torch.enable_grad():

                if reset_text_residue:#文本残差学习
                    text_residue = TextResidue(self.text_x[-1])
                    # CE 在单区域或低梯度场景下使用 FP32 残差，避免半精度 Adam 状态下溢。
                    if self.text_residue_fp32:
                        text_residue = text_residue.float()
                    #print(self.text_x.shape, self.text_x[-1].shape)
                    clip_weights_residual = text_residue(self.text_x[-1])
                else:
                    clip_weights_residual = self.text_x[-1]

                patch_logits, _, _ = self.model(#对图像Patch进行CLIP推理
                    x, self.text_x[-1], True, # clip_weights_residual:[num_classes, D]
                    vision_outputs=self.vision_outputs,
                    interpolate=True,
                    vision_out_type="adaptive_weighted_mean"
                )
                patch_logits = patch_logits[0]#[B, num_classes, H_patch, W_patch]

                coarse_logits = aggregate_pred_patches(#聚合Patch预测到完整图像
                    patch_logits, patch_grid_shape, image_shapes,
                    self.patch_size, self.patch_stride
                )
                coarse_logits = coarse_logits[0]
                final_results = []
                num_classes = coarse_logits.shape[0]#类别数量

                if self.sam_stats:#累计处理的图像总数
                    self.sam_stats['total_images'] += len(original_imgs)

                ###########
                global_img_idx = self.processed_images + img_idx  # 使用全局索引

                if img_np is None:#无原始图片：直接用粗略
                    final_results.append(coarse_logits)#
                    continue

                if coarse_logits.dim() == 4:#[C, H, W]移除batch维度
                    coarse_logits = coarse_logits.squeeze(0)

                ori_H, ori_W = img_np.shape[:2]
                logit_H, logit_W = coarse_logits.shape[1], coarse_logits.shape[2]

                coarse_logits_ori = F.interpolate(#Logits上采样到原始分辨率
                    coarse_logits.unsqueeze(0),
                    size=(ori_H, ori_W),
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0)
                #将原始图像加载到SAM预测器
                self.sam_predictor.set_image(img_np)#SAM内部会：对图像进行预处理，提取图像编码特征（耗时操作，只需做一次），存储以供后续快速mask生成


            # === clip提取全图特征图 ===
            spatial_feature_map = None#全图特征
            if self.use_semantic or self.use_global_cache or self.use_local_cache:
                target_shape = image_shapes[img_idx]#每张图希望 resize 到的 (H, W)
                spatial_feature_map = self._extract_spatial_features(img_np, target_shape)#把 CLIP/ViT 的 patch token 按空间位置还原成一张特征图”
                # Ensure spatial_feature_map requires grad for gradient flow to pos_cache_residue
                if self.use_local_cache:
                    spatial_feature_map = spatial_feature_map.requires_grad_(True)

            # === 计算 Cache Logits ===
            cache_logits = None
            optimizer = None

            # 仅优化文本残差，两种目标沿用相同的学习率和迭代预算。
            if text_residue is not None and spatial_feature_map is not None:
                optimizer = torch.optim.AdamW([
                    {'params': text_residue.parameters(), 'lr': self.grpo_lr, 'eps': 1e-8, 'weight_decay': 0.0},
                ])

            if self.use_local_cache and spatial_feature_map is not None:#计算local缓存logits(残差)
                cache_logits = self._compute_local_cache_logits_freetta(
                    spatial_feature_map,
                    (ori_H, ori_W),
                    alpha=self.local_cache_alpha
                )

            fused_logits = self._fuse_cache_logits(cache_logits, coarse_logits_ori)

            if cache_logits is not None and optimizer is not None:
                text_residue.eval()

            # === 根据参数决定用于 Prompt 生成的 Logits ===
            if self.use_cache_for_prompt and cache_logits is not None:
                logits_for_prompt = fused_logits
            else:
                logits_for_prompt = coarse_logits_ori

            # === 根据参数决定用于最终输出的基础 Logits ===
            if self.use_cache_for_final and cache_logits is not None:
                final_logit_ori = fused_logits.clone()
            else:
                final_logit_ori = coarse_logits_ori.clone()

            probs = logits_for_prompt.softmax(dim=0)
            entropy_map = self.softmax_entropy(fused_logits, dim=0)

            classes_with_masks = 0
            total_masks_this_image = 0
            confirmed_this_image = []        # ← 新增
            confirmed_scores_this_image = {} # ← 新增：记录各类别最高得分
            grpo_items = []

            for cls_idx in range(num_classes):
                if self.classes and len(self.classes) > cls_idx:
                    class_name = self.classes[cls_idx].lower()
                    if class_name == 'background':
                        continue

                prob_map = probs[cls_idx]
                max_prob = prob_map.max()

                if self.sam_stats:
                    self.sam_stats['total_classes_processed'] += 1

                if max_prob < 0.1:
                    continue

                thresh = self.response_thresh_ratio * max_prob
                high_response_mask = (prob_map > thresh)

                if high_response_mask.sum() < self.min_mask_area:
                    continue

                prompts = self._generate_sam_prompts_v2(prob_map, high_response_mask, (ori_H, ori_W))

                if prompts is None:
                    continue

                points, point_labels, boxes = prompts

                try:
                    masks, scores, _ = self.sam_predictor.predict_torch(
                        point_coords=points,
                        point_labels=point_labels,
                        boxes=boxes,
                        multimask_output=True
                    )

                    if self.sam_stats:
                        self.sam_stats['total_masks_generated'] += masks.shape[0] * 3

                except Exception:
                    continue

                text_emb = self.text_x[-1, cls_idx] if self.text_x.dim() > 1 else self.text_x[cls_idx]

                candidates = self._score_and_select_masks_v2(
                    masks, scores, prob_map, high_response_mask,
                    cls_idx=cls_idx,
                    spatial_feature_map=spatial_feature_map,
                    text_embedding=text_emb
                )

                if not candidates:
                    continue

                final_masks, final_scores = self._post_process_masks(
                    candidates,
                    cls_idx=cls_idx,
                    spatial_feature_map=spatial_feature_map
                )

                if len(final_masks) == 0:
                    continue

                classes_with_masks += 1
                total_masks_this_image += len(final_masks)
                # ← 新增：记录该类别为已确认，取最高分 mask
                confirmed_this_image.append(cls_idx)
                confirmed_scores_this_image[cls_idx] = max(final_scores)

                if self.sam_stats:
                    self.sam_stats['total_masks_kept'] += len(final_masks)
                    self.sam_stats['avg_score'].extend(final_scores)

                # === [修改] 遍历处理生成的掩码 (Ablation Mode) ===
                img_h, img_w = ori_H, ori_W
                total_pixels = img_h * img_w

                for mask, score in zip(final_masks, final_scores):
                    # 1. 基础数据准备
                    area = mask.sum().item()
                    ratio = area / (total_pixels + 1e-6)

                    # 计算掩码区域内的平均熵值
                    if area > 0:
                        mask_entropy = entropy_map[mask].mean().item()
                    else:
                        mask_entropy = 0.0

                    # 2. 判断是否满足 Cache 更新条件
                    should_update_cache = False
                    action = "Inference_Only"

                    # (A) 分数安全底线检查
                    pass_score = (score >= self.cache_score_thresh)

                    # (B) 熵值上限检查（新增）
                    pass_entropy = (mask_entropy < self.cache_max_entropy_thresh)

                    # (C) 面积/比例门槛检查
                    pass_area_check = False
                    if self.area_threshold_type == 'pixel':
                        if area >= self.cache_min_mask_area:
                            pass_area_check = True
                    elif self.area_threshold_type == 'ratio':
                        if ratio >= self.cache_min_mask_ratio:
                            pass_area_check = True

                    # 综合判断（按优先级）
                    if not pass_score:
                        should_update_cache = False
                        action = "Rejected_Low_Score"
                    elif not pass_area_check:
                        should_update_cache = False
                        action = "Rejected_Small_Area"
                    elif not pass_entropy:
                        should_update_cache = False
                        action = "Rejected_High_Entropy"
                    else:
                        should_update_cache = True
                        action = "Update_Cache"

                    core_meta = None
                    if spatial_feature_map is not None and area > 0:
                        core_meta = self._build_semantic_core(
                            mask=mask,
                            prob_map=prob_map,
                            entropy_map=entropy_map,
                            spatial_feature_map=spatial_feature_map,
                            text_proto=clip_weights_residual[cls_idx],
                            num_classes=num_classes,
                        )
                        if core_meta is not None:
                            mask_prob = prob_map[mask].mean().item()
                            grpo_items.append({
                                'cls_idx': cls_idx,
                                'feature': core_meta['feature'],
                                'score': float(score),
                                'entropy': float(mask_entropy),
                                'prob': float(mask_prob),
                                'core_purity': core_meta['core_purity'],
                                'core_entropy': core_meta['core_entropy'],
                                'core_entropy_quality': core_meta['core_entropy_quality'],
                                'core_cover': core_meta['core_cover'],
                                'core_tokens': core_meta['core_tokens'],
                                'mask_tokens': core_meta['mask_tokens'],
                                'cache_eligible': bool(should_update_cache),
                                'mask': mask.detach().clone(),
                                'core_mask': core_meta['core_mask'].detach().clone(),
                            })

                    if should_update_cache and core_meta is None:
                        should_update_cache = False
                        action = "Rejected_No_Core"

                    # 3. 日志记录 (使用 global_img_idx)
                    if self.log_statistics:
                        with open(self.log_path, 'a', newline='') as f:
                            writer = csv.writer(f)
                            cls_name = self.classes[cls_idx] if cls_idx < len(self.classes) else str(cls_idx)
                            writer.writerow([global_img_idx, cls_idx, cls_name, f"{score:.4f}", f"{mask_entropy:.4f}", area, f"{ratio:.6f}", action])

                    # 4. 执行 Cache 更新
                    if should_update_cache and core_meta is not None:
                        if (self.use_global_cache or self.use_local_cache) and spatial_feature_map is not None:
                            if self.use_local_cache:
                                self._update_local_cache(
                                    cls_idx,
                                    spatial_feature_map,
                                    core_meta['core_mask'],
                                    core_meta['entropy_small'],
                                    text_proto_residual=clip_weights_residual,
                                    confirmed_classes=confirmed_this_image  # ← 新增
                                )

                    # 5. Logits 更新 (Boosting)
                    boost_value = 5.0 * score
                    final_logit_ori[cls_idx] = torch.where(
                        mask,
                        torch.maximum(final_logit_ori[cls_idx],
                                     coarse_logits_ori[cls_idx] + boost_value),
                        final_logit_ori[cls_idx]
                    )
            if text_residue is not None and optimizer is not None:
                co_occurrence_snapshot = self.co_occurrence_matrix.detach().clone()
                co_occurrence_ready = bool(
                    self.class_presence_counts.sum().item() > self.co_occurrence_warmup
                )
                with torch.enable_grad():
                    updated_text_proto, _ = self._update_text_residue_from_regions(
                        text_residue=text_residue,
                        optimizer=optimizer,
                        grpo_items=grpo_items,
                        confirmed_classes=confirmed_this_image,
                        base_text_proto=self.text_x[-1],
                        old_text_proto=clip_weights_residual.detach(),
                        num_classes=num_classes,
                        co_occurrence_matrix=co_occurrence_snapshot,
                        co_occurrence_ready=co_occurrence_ready,
                        image_idx=global_img_idx,
                    )
                if updated_text_proto is not None:
                    clip_weights_residual = updated_text_proto
                    if self.use_local_cache:
                        self._init_or_calibrate_local_gmm(
                            clip_weights_residual, calibrate_only=True, momentum=0.8
                        )

            if len(confirmed_this_image) >= 2:
                self._update_co_occurrence(
                    confirmed_this_image,
                    confirmed_scores=confirmed_scores_this_image
                )

            if self.sam_stats:
                self.sam_stats['classes_refined'] += classes_with_masks

            self.sam_predictor.reset_image()

            final_logit = F.interpolate(
                final_logit_ori.unsqueeze(0),
                size=(logit_H, logit_W),
                mode='bilinear',
                align_corners=False
            ).squeeze(0)

            final_results.append(final_logit)

        # 更新全局图像计数器
        self.processed_images += len(original_imgs)

        return final_results

    def _generate_sam_prompts_v2(self, prob_map, high_response_mask, img_shape):
        points, point_labels, boxes = None, None, None

        ys, xs = torch.where(high_response_mask)

        if len(xs) == 0:
            return None

        if self.prompt_type == 'box':
            mask_np = high_response_mask.cpu().numpy().astype(np.uint8)
            contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            box_list = []
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < self.min_mask_area:
                    continue
                x_c, y_c, w_c, h_c = cv2.boundingRect(contour)
                box = [x_c, y_c, x_c + w_c, y_c + h_c]
                box_list.append(box)

            if box_list:
                boxes = torch.tensor(box_list, dtype=torch.float32, device=self.device)
                boxes = self.sam_predictor.transform.apply_boxes_torch(boxes, img_shape)

        elif self.prompt_type == 'point':
            vals = prob_map[ys, xs]
            k = min(len(vals), self.num_sample_points)
            _, topk_idx = torch.topk(vals, k)

            sampled_xs = xs[topk_idx].float()
            sampled_ys = ys[topk_idx].float()

            points = torch.stack([sampled_xs, sampled_ys], dim=1).unsqueeze(1)
            point_labels = torch.ones(points.shape[0], 1, dtype=torch.int, device=self.device)
            points = self.sam_predictor.transform.apply_coords_torch(points, img_shape)

        if boxes is None and points is None:
            return None

        return points, point_labels, boxes

    def _score_and_select_masks_v2(self, masks, sam_scores, prob_map, high_response_mask,
                                    cls_idx=None, spatial_feature_map=None, text_embedding=None):
        """Score mask candidates using Semantic Consistency + Geometric metrics."""
        candidates = []

        mask_H, mask_W = masks.shape[2], masks.shape[3]
        prob_H, prob_W = prob_map.shape

        if prob_H != mask_H or prob_W != mask_W:
            prob_map_resized = F.interpolate(
                prob_map.unsqueeze(0).unsqueeze(0),
                size=(mask_H, mask_W),
                mode='bilinear',
                align_corners=False
            ).squeeze()
            hr_mask_resized = F.interpolate(
                high_response_mask.float().unsqueeze(0).unsqueeze(0),
                size=(mask_H, mask_W),
                mode='nearest'
            ).squeeze().bool()
        else:
            prob_map_resized = prob_map
            hr_mask_resized = high_response_mask

        for idx in range(masks.shape[0]):
            best_score = -1
            best_mask = None

            for layer_idx in range(3):
                mask = masks[idx, layer_idx]
                mask_np = mask.cpu().numpy().astype(np.uint8)

                text_emb_for_scoring = text_embedding
                if text_embedding is not None and text_embedding.dim() > 1:
                    text_emb_for_scoring = text_embedding.squeeze()

                score, metrics = self.sampler.get_mask_scores(
                    mask_np, prob_map_resized, hr_mask_resized,
                    visual_feature_map=spatial_feature_map,
                    text_embedding=text_emb_for_scoring,
                    device=self.device
                )

                if score > best_score:
                    best_score = score
                    best_mask = mask

            if best_score > self.score_thresh and best_mask is not None:
                ys_m, xs_m = torch.where(best_mask)
                if len(xs_m) > 0:
                    box = torch.tensor(
                        [xs_m.min().item(), ys_m.min().item(),
                         xs_m.max().item(), ys_m.max().item()],
                        dtype=torch.float32, device=self.device
                    )
                    candidates.append({
                        'mask': best_mask,
                        'score': best_score,
                        'box': box
                    })

        return candidates

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("Cannot reset without saved model/optimizer state")
        self.load_model_and_optimizer(self.model, self.optimizer,
                                      self.model_state, self.optimizer_state)

    def perform_adaptation(self, x):
        t1 = time.time()
        loss_report = []
        for iter in range(self.steps):
            if self.prompt_integration == 'loss':
                logits, _, _, cls_logits = self.model(x, self.text_x[:-1], True, interpolate=False,
                                                      vision_outputs=self.vision_outputs, return_vanilla_cls=True,
                                                      vision_out_type="mean")

                entropy_per_pixel = self.softmax_entropy(logits)
                entropy_per_cls = self.softmax_entropy(cls_logits, dim=2)

                loss = entropy_per_pixel.mean() + self.alpha_cls * entropy_per_cls.mean()

            elif self.prompt_integration == 'text':
                logits, _, _ = self.model(x, self.text_x[-1], True, interpolate=False,
                                         vision_outputs=self.vision_outputs)
                entropy_per_pixel = self.softmax_entropy(logits)
                loss = entropy_per_pixel.mean()
            else:
                raise Exception("prompt_integration should be either on 'loss' or 'text'")

            loss_report.append(loss.item())
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()

        t2 = time.time()
        if self.runtime:
            self.adapt_times.append(t2-t1)

        return loss_report

    def extract_text_embeddings(self, class_names, prompts, average=True):
        text_features = []
        for class_name in class_names:
            texts = [p.format(class_name) for p in prompts]
            texts = self.tokenize(texts).to(self.device)
            class_embeddings = self.model.encode_text(texts)
            class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
            if average:
                class_embeddings_avg = class_embeddings.mean(dim=0)
                class_embeddings_avg = class_embeddings_avg / class_embeddings_avg.norm()
                class_embeddings = torch.cat([class_embeddings, class_embeddings_avg.unsqueeze(0)], dim=0)
            text_features.append(class_embeddings)
        text_features = torch.stack(text_features, dim=1).to(self.device)
        return text_features

    @staticmethod
    def set_ln_grads(model):
        model.requires_grad_(False)
        for m in model.modules():
            if isinstance(m, nn.LayerNorm):
                m.requires_grad_(True)
        return model

    @staticmethod
    def collect_ln_params(model):
        params = []
        names = []
        for nm, m in model.named_modules():
            if isinstance(m, nn.LayerNorm):
                for np, p in m.named_parameters():
                    if np in ['weight', 'bias']:
                        params.append(p)
                        names.append(f"visual.{nm}.{np}")
        return params, names

    @staticmethod
    def copy_model_and_optimizer(model, optimizer):
        model_state = copy.deepcopy(model.state_dict())
        optimizer_state = copy.deepcopy(optimizer.state_dict())
        return model_state, optimizer_state

    @staticmethod
    def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
        model.load_state_dict(model_state, strict=True)
        optimizer.load_state_dict(optimizer_state)

    @staticmethod
    def softmax_entropy(x: torch.Tensor, dim=-3) -> torch.Tensor:
        return -(x.softmax(dim) * x.log_softmax(dim)).sum(dim)

    @torch.no_grad()
    def _build_semantic_core(
        self,
        mask,
        prob_map,
        entropy_map,
        spatial_feature_map,
        text_proto,
        num_classes,
    ):
        if spatial_feature_map is None or text_proto is None:
            return None

        feat_h, feat_w, feat_dim = spatial_feature_map.shape
        mask_small = F.interpolate(
            mask.float().unsqueeze(0).unsqueeze(0),
            size=(feat_h, feat_w),
            mode='nearest'
        ).squeeze(0).squeeze(0).bool()
        mask_token_count = int(mask_small.sum().item())
        if mask_token_count <= 0:
            return None

        prob_small = F.interpolate(
            prob_map.float().unsqueeze(0).unsqueeze(0),
            size=(feat_h, feat_w),
            mode='bilinear',
            align_corners=False
        ).squeeze(0).squeeze(0).clamp(0.0, 1.0)
        entropy_small = F.interpolate(
            entropy_map.float().unsqueeze(0).unsqueeze(0),
            size=(feat_h, feat_w),
            mode='bilinear',
            align_corners=False
        ).squeeze(0).squeeze(0).clamp(min=0.0)

        text_proto = text_proto.to(spatial_feature_map.device).float().reshape(-1)
        if text_proto.numel() != feat_dim:
            return None

        feature_norm = F.normalize(spatial_feature_map.float(), p=2, dim=-1)
        text_norm = F.normalize(text_proto, p=2, dim=-1)
        sim_small = (feature_norm * text_norm.view(1, 1, -1)).sum(dim=-1)

        entropy_scale = max(float(np.log(max(num_classes, 2))), 1e-6)
        entropy_thresh = float(self.core_entropy_ratio) * entropy_scale
        core_mask = (
            mask_small
            & (prob_small > float(self.core_prob_thresh))
            & (entropy_small < entropy_thresh)
            & (sim_small > float(self.core_text_sim_thresh))
        )
        core_token_count = int(core_mask.sum().item())
        if core_token_count < self.core_min_tokens:
            return None

        core_feature = spatial_feature_map[core_mask].mean(dim=0)
        core_feature = F.normalize(core_feature.float(), p=2, dim=-1).detach()
        core_purity = prob_small[core_mask].mean().clamp(0.0, 1.0)
        core_entropy = entropy_small[core_mask].mean().clamp(min=0.0)
        core_entropy_quality = 1.0 - (core_entropy / entropy_scale).clamp(0.0, 1.0)
        core_cover = (float(core_token_count) / float(mask_token_count)) * float(core_purity.item())

        return {
            'mask_small': mask_small.detach(),
            'core_mask': core_mask.detach(),
            'entropy_small': entropy_small.detach(),
            'feature': core_feature,
            'core_purity': float(core_purity.item()),
            'core_entropy': float(core_entropy.item()),
            'core_entropy_quality': float(core_entropy_quality.item()),
            'core_cover': float(core_cover),
            'core_tokens': core_token_count,
            'mask_tokens': mask_token_count,
        }

    def _compute_grpo_cooccurrence_rewards(
        self,
        grpo_items,
        confirmed_classes,
        num_classes,
        co_occurrence_matrix=None,
        co_occurrence_ready=None,
    ):
        if not grpo_items:
            return None

        scores = torch.tensor(
            [item['score'] for item in grpo_items], device=self.device, dtype=torch.float32
        )
        core_purities = torch.tensor(
            [item.get('core_purity', item.get('prob', 0.0)) for item in grpo_items],
            device=self.device,
            dtype=torch.float32
        ).clamp(0.0, 1.0)
        core_entropies = torch.tensor(
            [item.get('core_entropy', item.get('entropy', 0.0)) for item in grpo_items],
            device=self.device,
            dtype=torch.float32
        )
        core_covers = torch.tensor(
            [item.get('core_cover', 0.0) for item in grpo_items],
            device=self.device,
            dtype=torch.float32
        ).clamp(0.0, 1.0)
        actions = torch.tensor(
            [item['cls_idx'] for item in grpo_items], device=self.device, dtype=torch.long
        )

        scores = scores.clamp(0.0, 1.0)
        entropy_scale = float(np.log(max(num_classes, 2)))
        core_entropy_quality = 1.0 - (core_entropies / max(entropy_scale, 1e-6)).clamp(0.0, 1.0)

        if co_occurrence_matrix is None:
            co_occurrence_matrix = self.co_occurrence_matrix
        if co_occurrence_ready is None:
            co_occurrence_ready = bool(
                self.class_presence_counts.sum().item() > self.co_occurrence_warmup
            )

        co_scores = torch.zeros_like(scores)
        if co_occurrence_ready and confirmed_classes and len(confirmed_classes) > 1:
            confirmed_t = torch.tensor(confirmed_classes, device=self.device, dtype=torch.long)
            for i, cls_idx in enumerate(actions.tolist()):
                others = confirmed_t[confirmed_t != cls_idx]
                if others.numel() > 0:
                    co_scores[i] = co_occurrence_matrix[others, cls_idx].mean()
                else:
                    co_scores[i] = 1.0
        else:
            co_scores.zero_()

        quality_weight = float(self.grpo_reward_quality_weight)
        purity_weight = float(self.grpo_reward_purity_weight)
        co_weight = float(self.grpo_reward_co_weight) if co_occurrence_ready else 0.0
        entropy_weight = float(self.grpo_reward_entropy_weight)
        cover_weight = float(self.grpo_reward_core_cover_weight)
        weight_sum = max(
            quality_weight + purity_weight + co_weight + entropy_weight + cover_weight,
            1e-6
        )
        judge_scores = (
            quality_weight * scores
            + purity_weight * core_purities
            + co_weight * co_scores
            + entropy_weight * core_entropy_quality
            + cover_weight * core_covers
        ) / weight_sum
        #print(judge_scores)
        wrong_threshold = float(getattr(self, 'grpo_wrong_threshold', 0.20))
        abstain_threshold = float(getattr(self, 'grpo_abstain_threshold', 0.35))
        generic_threshold = float(getattr(self, 'grpo_generic_threshold', 0.50))
        specific_threshold = float(getattr(self, 'grpo_specific_threshold', 0.65))
        more_specific_threshold = float(getattr(self, 'grpo_more_specific_threshold', 0.80))
        tie_break = float(getattr(self, 'grpo_reward_tie_break', 0.05))

        levels = torch.zeros_like(judge_scores, dtype=torch.long)
        levels = torch.where(
            judge_scores >= wrong_threshold,
            torch.ones_like(levels),
            levels
        )
        levels = torch.where(
            judge_scores >= abstain_threshold,
            torch.full_like(levels, 2),
            levels
        )
        levels = torch.where(
            judge_scores >= generic_threshold,
            torch.full_like(levels, 3),
            levels
        )
        levels = torch.where(
            judge_scores >= specific_threshold,
            torch.full_like(levels, 4),
            levels
        )
        levels = torch.where(
            judge_scores >= more_specific_threshold,
            torch.full_like(levels, 5),
            levels
        )

        best_level = int(levels.max().item())
        if best_level >= 5:
            target_level = 4
        elif best_level <= 0:
            target_level = 1
        else:
            target_level = best_level

        rewards = (levels >= target_level).float()
        score_span = judge_scores.max() - judge_scores.min()
        if score_span.item() > 1e-6:
            normalized_judge_scores = (judge_scores - judge_scores.min()) / (score_span + 1e-6)
        else:
            normalized_judge_scores = judge_scores.clamp(0.0, 1.0)
        rewards = rewards + tie_break * normalized_judge_scores

        for item, judge_score, level, entropy_quality in zip(
            grpo_items,
            judge_scores.tolist(),
            levels.tolist(),
            core_entropy_quality.tolist()
        ):
            item['grpo_judge_score'] = float(judge_score)
            item['grpo_specificity_level'] = int(level)
            item['grpo_target_level'] = int(target_level)
            item['grpo_core_entropy_quality'] = float(entropy_quality)
        return rewards.detach(), actions

    def _write_grpo_debug_rows(self, rows):
        self.last_grpo_debug_rows = rows
        if not self.log_statistics or not self.grpo_log_path or not rows:
            return
        with open(self.grpo_log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            for row in rows:
                writer.writerow([
                    row['img_idx'], row['epoch'], row['num_items'],
                    f"{row['reward_mean']:.6f}", f"{row['reward_std']:.6f}",
                    f"{row['advantage_std']:.6f}", f"{row['pg_loss']:.6f}",
                    f"{row['kl_loss']:.6f}", f"{row['total_loss']:.6f}",
                    f"{row['ratio_mean']:.6f}", f"{row['ratio_std']:.6f}",
                    f"{row['clip_frac']:.6f}", f"{row['grad_norm']:.6f}",
                    f"{row['residual_norm']:.6f}", f"{row['chosen_prob_delta']:.6f}",
                    f"{row.get('core_purity_mean', 0.0):.6f}",
                    f"{row.get('core_entropy_quality_mean', 0.0):.6f}",
                    f"{row.get('core_cover_mean', 0.0):.6f}",
                    f"{row.get('core_token_mean', 0.0):.6f}",
                ])

    def _update_text_residue_from_regions(self, **kwargs):
        """按配置分派文本更新，默认直接调用原有 GRPO 实现。"""
        if self.text_residue_objective == 'grpo':
            return self._grpo_update_text_residue_from_cooccurrence(**kwargs)
        return self._reliability_ce_update_text_residue(**kwargs)

    def _reliability_ce_update_text_residue(
        self,
        text_residue,
        optimizer,
        grpo_items,
        confirmed_classes,
        base_text_proto,
        old_text_proto,
        num_classes,
        co_occurrence_matrix=None,
        co_occurrence_ready=None,
        image_idx=None,
    ):
        """以区域可靠性加权内部 token 汇聚特征的分类交叉熵。"""
        self.last_reliability_ce_debug_rows = []
        if not grpo_items:
            return None, None

        # 复用原评分器的连续可靠性，不使用分组等级奖励、优势归一化或概率比裁剪。
        rewards_actions = self._compute_grpo_cooccurrence_rewards(
            grpo_items,
            confirmed_classes,
            num_classes,
            co_occurrence_matrix=co_occurrence_matrix,
            co_occurrence_ready=co_occurrence_ready,
        )
        if rewards_actions is None:
            return None, None
        _, actions = rewards_actions
        weights = torch.tensor(
            [item['grpo_judge_score'] for item in grpo_items],
            device=self.device,
            dtype=torch.float32,
        ).detach()
        if not torch.isfinite(weights).all():
            return None, None
        weights = weights.clamp(0.0, 1.0)
        weight_sum = weights.sum()
        # 单区域或相同正权重仍可学习；没有可靠观测时保持原预测和 GMM 状态。
        if weight_sum.item() <= 1e-8:
            return None, None

        features = torch.stack([item['feature'] for item in grpo_items]).to(self.device).float().detach()
        if not torch.isfinite(features).all():
            return None, None
        features = F.normalize(features, p=2, dim=-1)
        base_text_proto = base_text_proto.to(self.device).float().detach()
        old_text_proto = F.normalize(old_text_proto.to(self.device).float().detach(), p=2, dim=-1)
        old_logits = (features @ old_text_proto.t()) * self.grpo_temperature
        old_log_probs = F.log_softmax(old_logits, dim=-1).detach()
        old_probs = old_log_probs.exp()
        old_chosen_probs = old_probs.gather(1, actions[:, None]).squeeze(1)

        debug_rows = []
        for epoch in range(self.grpo_num_epochs):
            current_text_proto = F.normalize(text_residue(base_text_proto).float(), p=2, dim=-1)
            logits = (features @ current_text_proto.t()) * self.grpo_temperature
            per_region_ce = F.cross_entropy(logits, actions, reduction='none')
            ce_loss = (weights * per_region_ce).sum() / weight_sum

            # 默认系数为零即纯可靠性加权 CE；可显式启用与旧策略的 KL 对照。
            log_probs = F.log_softmax(logits, dim=-1)
            kl_loss = (log_probs.exp() * (log_probs - old_log_probs)).sum(dim=-1).mean()
            loss = ce_loss + self.reliability_ce_kl_coef * kl_loss
            if not torch.isfinite(loss) or not loss.requires_grad:
                return None, None
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(text_residue.parameters(), max_norm=1.0)
            if not torch.isfinite(grad_norm):
                optimizer.zero_grad()
                return None, None
            optimizer.step()

            with torch.no_grad():
                updated_proto = F.normalize(text_residue(base_text_proto).float(), p=2, dim=-1)
                if not torch.isfinite(updated_proto).all():
                    return None, None
                updated_probs = F.softmax((features @ updated_proto.t()) * self.grpo_temperature, dim=-1)
                chosen_probs = updated_probs.gather(1, actions[:, None]).squeeze(1)
                residual_norm = text_residue.residual.detach().float().norm().item()
                debug_rows.append({
                    'img_idx': -1 if image_idx is None else image_idx,
                    'epoch': epoch,
                    'num_items': len(grpo_items),
                    'weight_mean': weights.mean().item(),
                    'weight_sum': weight_sum.item(),
                    'ce_loss': ce_loss.detach().item(),
                    'kl_loss': kl_loss.detach().item(),
                    'total_loss': loss.detach().item(),
                    'grad_norm': grad_norm.detach().item(),
                    'residual_norm': residual_norm,
                    'chosen_prob_delta': (chosen_probs - old_chosen_probs).mean().item(),
                })

        self.last_reliability_ce_debug_rows = debug_rows
        if self.log_statistics:
            with open(self.reliability_ce_log_path, 'a', newline='') as f:
                csv.DictWriter(f, fieldnames=self._RELIABILITY_CE_LOG_FIELDS).writerows(debug_rows)
        return updated_proto.detach(), chosen_probs.detach()

    def _grpo_update_text_residue_from_cooccurrence(
        self,
        text_residue,
        optimizer,
        grpo_items,
        confirmed_classes,
        base_text_proto,
        old_text_proto,
        num_classes,
        co_occurrence_matrix=None,
        co_occurrence_ready=None,
        image_idx=None,
    ):
        if len(grpo_items) < self.grpo_min_group_size:
            return None, None

        rewards_actions = self._compute_grpo_cooccurrence_rewards(
            grpo_items,
            confirmed_classes,
            num_classes,
            co_occurrence_matrix=co_occurrence_matrix,
            co_occurrence_ready=co_occurrence_ready,
        )

        if rewards_actions is None:
            return None, None
        rewards, actions = rewards_actions

        if rewards.numel() < self.grpo_min_group_size:
            return None, None

        mean_reward = rewards.mean()
        if rewards.numel() > 1:
            reward_std = rewards.std(unbiased=False)
        else:
            reward_std = torch.tensor(1.0, device=self.device)
        if reward_std.item() < self.grpo_min_reward_std:
            return None, None
        advantages = (rewards - mean_reward) / (reward_std + 1e-6)

        base_text_proto = base_text_proto.to(self.device).float()
        features = torch.stack([item['feature'] for item in grpo_items]).to(self.device).float()
        features = F.normalize(features, p=2, dim=-1)

        old_text_proto = F.normalize(old_text_proto.to(self.device).float(), p=2, dim=-1)
        old_policy_logits = (features @ old_text_proto.t()).detach() * self.grpo_temperature
        old_log_probs = F.log_softmax(old_policy_logits, dim=-1).detach()
        old_policy_probs = F.softmax(old_policy_logits, dim=-1).detach()
        chosen_old_log_probs = old_log_probs.gather(1, actions[:, None]).squeeze(1)
        old_chosen_probs = old_policy_probs.gather(1, actions[:, None]).squeeze(1).detach()

        core_purity_mean = float(np.mean([item.get('core_purity', 0.0) for item in grpo_items]))
        core_entropy_quality_mean = float(np.mean([
            item.get('grpo_core_entropy_quality', item.get('core_entropy_quality', 0.0))
            for item in grpo_items
        ]))
        core_cover_mean = float(np.mean([item.get('core_cover', 0.0) for item in grpo_items]))
        core_token_mean = float(np.mean([item.get('core_tokens', 0.0) for item in grpo_items]))

        debug_rows = []
        chosen_probs = old_chosen_probs
        for epoch in range(self.grpo_num_epochs):
            current_text_proto = text_residue(base_text_proto).float()
            current_text_proto = F.normalize(current_text_proto, p=2, dim=-1)
            policy_logits = (features @ current_text_proto.t()) * self.grpo_temperature
            log_probs = F.log_softmax(policy_logits, dim=-1)
            chosen_log_probs = log_probs.gather(1, actions[:, None]).squeeze(1)

            ratio = torch.exp(chosen_log_probs - chosen_old_log_probs)
            clipped_ratio = torch.clamp(
                ratio, 1.0 - self.grpo_clip_ratio, 1.0 + self.grpo_clip_ratio
            )
            pg_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()

            policy_probs = F.softmax(policy_logits, dim=-1)
            kl_loss = (
                policy_probs * (log_probs - torch.log(old_policy_probs.clamp(min=1e-8)))
            ).sum(dim=-1).mean()
            loss = pg_loss + self.grpo_kl_coef * kl_loss
            if not torch.isfinite(loss) or not loss.requires_grad:
                return None, None

            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(text_residue.parameters(), max_norm=1.0)
            optimizer.step()

            with torch.no_grad():
                updated_text_proto_epoch = text_residue(base_text_proto).detach()
                updated_text_proto_epoch = F.normalize(updated_text_proto_epoch.float(), p=2, dim=-1)
                updated_logits = (features @ updated_text_proto_epoch.t()) * self.grpo_temperature
                updated_probs = F.softmax(updated_logits, dim=-1)
                chosen_probs = updated_probs.gather(1, actions[:, None]).squeeze(1).detach()
                chosen_prob_delta = (chosen_probs - old_chosen_probs).mean()
                clip_frac = (
                    (ratio.detach() < 1.0 - self.grpo_clip_ratio)
                    | (ratio.detach() > 1.0 + self.grpo_clip_ratio)
                ).float().mean()
                residual = getattr(text_residue, 'residual', None)
                residual_norm = residual.detach().float().norm() if residual is not None else torch.tensor(0.0, device=self.device)
                ratio_std = ratio.detach().std(unbiased=False) if ratio.numel() > 1 else torch.tensor(0.0, device=self.device)
                debug_rows.append({
                    'img_idx': -1 if image_idx is None else image_idx,
                    'epoch': epoch,
                    'num_items': int(rewards.numel()),
                    'reward_mean': mean_reward.detach().item(),
                    'reward_std': reward_std.detach().item(),
                    'advantage_std': advantages.detach().std(unbiased=False).item(),
                    'pg_loss': pg_loss.detach().item(),
                    'kl_loss': kl_loss.detach().item(),
                    'total_loss': loss.detach().item(),
                    'ratio_mean': ratio.detach().mean().item(),
                    'ratio_std': ratio_std.item(),
                    'clip_frac': clip_frac.item(),
                    'grad_norm': float(grad_norm.detach().item() if isinstance(grad_norm, torch.Tensor) else grad_norm),
                    'residual_norm': residual_norm.item(),
                    'chosen_prob_delta': chosen_prob_delta.item(),
                    'core_purity_mean': core_purity_mean,
                    'core_entropy_quality_mean': core_entropy_quality_mean,
                    'core_cover_mean': core_cover_mean,
                    'core_token_mean': core_token_mean,
                })

        with torch.no_grad():
            updated_text_proto = text_residue(base_text_proto).detach()
            updated_text_proto = F.normalize(updated_text_proto.float(), p=2, dim=-1)
            updated_logits = (features @ updated_text_proto.t()) * self.grpo_temperature
            updated_probs = F.softmax(updated_logits, dim=-1)
            chosen_probs = updated_probs.gather(1, actions[:, None]).squeeze(1).detach()

        self._write_grpo_debug_rows(debug_rows)
        return updated_text_proto, chosen_probs

    def _update_co_occurrence(self, confirmed_classes, confirmed_scores=None):
        """
        更新类别共现矩阵。

        Args:
            confirmed_classes: List[int]，当前图像中有高质量 mask 的类别索引
            confirmed_scores:  Dict[int, float]，各类别对应的最高 mask 得分（可选）
        """
        if not self.use_co_occurrence:
            return
        if len(confirmed_classes) < 2:
            # 只有一个类别无法建立共现关系
            if len(confirmed_classes) == 1:
                cls = confirmed_classes[0]
                weight = confirmed_scores[cls] if confirmed_scores else 1.0
                self.class_presence_counts[cls] += weight
            return

        # 对所有已确认类别对，加权更新共现计数
        for j in confirmed_classes:
            w_j = confirmed_scores[j] if confirmed_scores else 1.0
            self.class_presence_counts[j] += w_j
            for k in confirmed_classes:
                if j != k:
                    w_k = confirmed_scores[k] if confirmed_scores else 1.0
                    # 共现权重取两个 mask 得分的几何均值，双方质量都高才贡献更多
                    co_weight = (w_j * w_k) ** 0.5
                    self.co_occurrence_counts[j, k] += co_weight

        # 重新归一化：A[j,k] = count(j,k) / count(j)
        denom = self.class_presence_counts.clamp(min=1e-6)
        self.co_occurrence_matrix = self.co_occurrence_counts / denom[:, None]
        self.co_occurrence_matrix.fill_diagonal_(1.0)  # 自身共现概率恒为 1
    @torch.no_grad()
    def _compute_local_cache_logits_freetta(self, spatial_feature_map, image_shape, alpha=1.0):
        """
        用 local_gmm（FreeTTA 的统计量）生成 local_cache logits（GDA 线性判别）
        输出形状: [C, H, W]
        """
        if (not self.local_gmm["initialized"]) or (self.local_gmm["mu"] is None):
            return None

        feat_h, feat_w, D = spatial_feature_map.shape
        orig_dtype = spatial_feature_map.dtype

        X = F.normalize(spatial_feature_map, p=2, dim=-1).reshape(-1, D).float()  # [N, D]
        mu = self.local_gmm["mu"].float()                                          # [C, D]
        pi = self.local_gmm["pi"].float()                                          # [C]
        eps = self.freetta_eps

        if getattr(self, 'gmm_covariance_type', 'shared_diag') == 'shared_diag':
            # 保留原共享对角分支的运算顺序，避免默认实验产生额外数值变化。
            var_mat = self.local_gmm["var"].float()                                    # [D, D]
            var_diag = torch.diagonal(var_mat, offset=0).contiguous()                  # [D]
            W = mu / (var_diag[None, :] + eps)                                         # [C, D]
            b = torch.log(pi + eps) - 0.5 * (mu * W).sum(dim=-1)                       # [C]
            scores = X @ W.t() + b[None, :]                                            # [N, C]
        else:
            scores = self.gmm_covariance.discriminant(X, mu, pi, eps)
        scores = scores.t().reshape(mu.shape[0], feat_h, feat_w)                   # [C, feat_h, feat_w]
        scores = (alpha * scores).to(orig_dtype)

        scores_up = F.interpolate(
            scores.unsqueeze(0),
            size=image_shape,
            mode='bilinear',
            align_corners=False
        ).squeeze(0)
        return scores_up

    @torch.no_grad()
    def _update_local_cache(self, cls_idx, spatial_feature_map, mask_bool,
                            entropy_map_small, text_proto_residual=None,
                            confirmed_classes=None):   # ← 新增参数
        """
        FreeTTA-in-local-cache，新增条件先验支持。
        """
        if not self.use_local_cache:
            return
        if not self.use_freetta_local:
            return

        # 1) 初始化/校准 GMM
        if text_proto_residual is not None:
            self._init_or_calibrate_local_gmm(
                text_proto_residual, calibrate_only=True, momentum=0.8)
        else:
            if not self.local_gmm["initialized"]:
                self._init_or_calibrate_local_gmm(self.text_x[-1], calibrate_only=False)

        if not self.local_gmm["initialized"]:
            return

        # 2) 提取 mask 内 token 特征 + token 熵
        feats = spatial_feature_map[mask_bool]
        ents = entropy_map_small[mask_bool]
        if feats.numel() == 0:
            return

        # 3) 采样
        sorted_idx = torch.argsort(ents, descending=False)
        sorted_idx = sorted_idx[::max(1, self.freetta_stride)]
        if sorted_idx.numel() > self.freetta_max_tokens_per_mask:
            sorted_idx = sorted_idx[:self.freetta_max_tokens_per_mask]

        X = feats[sorted_idx]
        h = ents[sorted_idx]
        if X.numel() == 0:
            return

        # 4) 归一化
        X = F.normalize(X, p=2, dim=-1).float()
        h = h.float()

        # 5) FreeTTA 权重
        #w = torch.exp(-self.freetta_beta * h).clamp(min=0.0, max=1.0).float()
        w = torch.ones_like(h).float()
        # 6) E-step：传入 confirmed_classes 注入条件先验
        gamma = self._gmm_e_step(X, confirmed_classes=confirmed_classes).float()

        # 7) M-step
        r = w[:, None] * gamma.float()
        dN = r.sum(dim=0)
        total_r = dN.sum()

        if total_r.item() < 1e-8:
            return

        mu = self.local_gmm["mu"]
        N = self.local_gmm["N"]
        pi = self.local_gmm["pi"]
        n_eff = self.local_gmm["n_eff"]
        eps = self.freetta_eps

        S1 = r.t() @ X

        denom = (N + dN).clamp(min=eps)
        mu_new = (N[:, None] * mu + S1) / denom[:, None]
        mu_new = F.normalize(mu_new, p=2, dim=-1)

        N_new = N + dN
        n_eff_new = n_eff + total_r
        pi_new = (N_new / (N_new.sum() + eps)).clamp(min=eps)

        if getattr(self, 'gmm_covariance_type', 'shared_diag') == 'shared_diag':
            var_mat = self.local_gmm["var"]
            var_diag = torch.diagonal(var_mat, offset=0).contiguous()
            sum_w = w.sum().clamp(min=eps)
            sum_x = (w[:, None] * X).sum(dim=0)
            sum_x2 = (w[:, None] * (X * X)).sum(dim=0)
            mean_x = sum_x / sum_w
            mean_x2 = sum_x2 / sum_w
            var_batch_diag = (mean_x2 - mean_x * mean_x).clamp(
                min=self.freetta_var_min, max=self.freetta_var_max)
            m = (total_r / (n_eff + total_r + eps)).clamp(0.0, 1.0).item()
            var_new_diag = ((1.0 - m) * var_diag + m * var_batch_diag).clamp(
                min=self.freetta_var_min, max=self.freetta_var_max)
            var_new_mat = torch.diag(var_new_diag)
        else:
            self.gmm_covariance.update(X, w, r, N, n_eff, eps)
            var_new_mat = None

        self.local_gmm["mu"] = mu_new
        self.local_gmm["var"] = var_new_mat
        self.local_gmm["pi"] = pi_new
        self.local_gmm["N"] = N_new
        self.local_gmm["n_eff"] = n_eff_new
