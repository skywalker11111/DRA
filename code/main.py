"""运行 MLMP 测试时适应，按数据集扰动条件汇总分割指标。"""

import argparse
import os
import time

import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from adapt import get_method
from utils import segmentation_datasets
from utils.metrics import intersect_and_union, process_metrics
from utils.misc import set_global_seeds, save_configuration, aggregate_pred_patches


def argparser():
    parser = argparse.ArgumentParser(
        description="Test-Time Adaptation of Vision-Language Models for Open-Vocabulary Semantic Segmentation"
    )

    # 输入与输出路径
    parser.add_argument(
        '--save_dir',
        type=str,
        default='save/',
        help='Directory to save model weights and results'
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        default='.data/',
        help='Root directory for datasets'
    )
    parser.add_argument(
        '--prompt_dir',
        type=str,
        default='prompts.yaml',
        help='Path to the YAML file containing prompt templates'
    )

    # 数据集与图像分块
    parser.add_argument(
        '--dataset',
        type=str,
        default='COCOStuffDataset',
        choices=(
            'COCOStuffDataset', 'COCOObjectDataset', 'CityscapesDataset',
            'PascalVOC20Dataset', 'PascalVOC21Dataset',
            'PascalContext59Dataset', 'PascalContext60Dataset'
        ),
        help='Which dataset to load'
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=0,
        help='Number of data-loading workers'
    )
    parser.add_argument(
        '--init_resize',
        nargs='+',
        type=int,
        default=None,
        help=(
            'Resize images before patch extraction. '
            'Order doesn’t matter (e.g., (560,448) same as (448,560)). '
            'If None, use original size (batch_size must be 1).'
        )
    )
    parser.add_argument(
        '--patch_size',
        nargs='+',
        type=int,
        default=None,
        help='Size of each image patch after resize (model input size)'
    )
    parser.add_argument(
        '--patch_stride',
        type=int,
        default=112,
        help='Stride for extracting patches'
    )
    parser.add_argument(
        '--corruptions_list',
        nargs='+',
        type=str,
        default=None,
        help='List of corruptions to apply for robustness (e.g., gaussian, motion_blur)'
    )

    # 视觉骨干网络和类别扩展
    parser.add_argument(
        '--ovss_type',
        type=str,
        default='naclip',
        choices=['naclip'],
        help='Open-Vocabulary Semantic Segmentation type'
    )
    parser.add_argument(
        '--ovss_backbone',
        type=str,
        default='ViT-L/14',
        help='CLIP vision backbone (e.g., ViT-B/32, ViT-L/14)'
    )
    parser.add_argument(
        '--class_extensions',
        action='store_true',
        help='Enable dataset-specific class extensions if available'
    )

    # 测试时适应参数
    parser.add_argument(
        '--adapt',
        action='store_true',
        help='Enable test-time adaptation'
    )
    parser.add_argument(
        '--method',
        type=str,
        default='mlmp', choices=['mlmp'],
        help='测试时适应方法'
    )
    parser.add_argument(
        '--batch_size', '--batch-size',
        type=int,
        default=128,
        dest='batch_size',
        help='Batch size for adaptation'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=1e-4,
        help='Learning rate for adaptation optimizer'
    )
    parser.add_argument(
        '--steps',
        type=int,
        default=10,
        help='Number of adaptation iterations per batch'
    )
    parser.add_argument(
        '--trials',
        type=int,
        default=1,
        help='Number of experimental repetitions'
    )

    # 随机种子与运行记录
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    parser.add_argument(
        '--plot_loss',
        action='store_true',
        help='Plot the loss curve (averaged over batches and seeds)'
    )
    parser.add_argument(
        '--runtime_calculation',
        action='store_true',
        help='Calculate the runtime of adaptation and evaluation'
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug mode'
    )

    # 多层视觉特征、SAM 掩码细化和局部缓存参数。
    parser.add_argument(
        '--vision_outputs',
        nargs='+',
        type=int,
        default=(-1,),
        help='Indices of vision layers to extract outputs from'
    )
    parser.add_argument(
        '--prompt_integration',
         type=str, default='loss',
         help='If we have different prompt templates, how to integrate them (loss-level or text-level). MLMP uses loss-level integration by default.'
         )
    parser.add_argument(
        '--alpha_cls',
        type=float,
        default=1.0,
        help='Weight for the classification loss in MLMP'
        )

    # 各入口均使用本地 SAM 生成候选掩码。
    parser.add_argument('--sam_backend', choices=['sam'], default='sam')
    parser.add_argument('--sam_preserve_rng', action='store_true',
                        help='隔离掩码模型初始化时的随机数消耗。')
    parser.add_argument(
        '--use_sam_refinement',
        action='store_true',
        help='Enable SAM-based mask refinement in evaluation (NTTT style)'
    )
    parser.add_argument(
        '--sam_checkpoint',
        type=str,
        default='./weights/sam_vit_b_01ec64.pth',
        help='Path to SAM model checkpoint'
    )
    parser.add_argument(
        '--sam_model_type',
        type=str,
        default='vit_b',
        choices=['vit_b', 'vit_l', 'vit_h'],
        help='SAM model type'
    )

    # 掩码评分权重
    parser.add_argument(
        '--semantic_weight',
        type=float,
        default=0.0,
        help='Weight for Semantic Consistency Score (Alpha)'
    )
    parser.add_argument(
        '--geo_weight',
        type=float,
        default=1.0,
        help='Weight for Purity/Coverage Score (Beta)'
    )
    parser.add_argument(
        '--cov_exp',
        type=float,
        default=1.0,
        help='Exponent for Coverage penalty'
    )
    parser.add_argument(
        '--use_semantic',
        action='store_true',
        help='Enable CLIP-based Semantic Consistency calculation'
    )

    # 提示生成与掩码筛选
    parser.add_argument(
        '--prompt_type',
        type=str,
        default='box',
        choices=['box', 'point'],
        help='Strategy to generate SAM prompts: "box" (connected component bounding box) or "point" (high response point sampling)'
    )
    parser.add_argument(
        '--post_process',
        type=str,
        default='nms',
        choices=['nms', 'topk', 'none'],
        help='Post-processing strategy: "nms" (Batched NMS), "topk" (NTTT original score-based), or "none"'
    )
    parser.add_argument(
        '--topk_num',
        type=int,
        default=1,
        help='Number of masks to keep per class if using topk post-processing'
    )
    parser.add_argument(
        '--nms_iou_thresh',
        type=float,
        default=0.7,
        help='IoU threshold for NMS post-processing'
    )
    parser.add_argument(
        '--score_thresh',
        type=float,
        default=0.3,
        help='Minimum score threshold for mask candidates'
    )
    parser.add_argument(
        '--response_thresh_ratio',
        type=float,
        default=0.5,
        help='Ratio of max probability to set as threshold for high response region'
    )
    parser.add_argument(
        '--min_mask_area',
        type=int,
        default=100,
        help='【Prompt 生成】Minimum area for valid mask/contour in SAM prompt generation'
    )
    parser.add_argument(
        '--num_sample_points',
        type=int,
        default=10,
        help='Number of points to sample when using point prompt strategy'
    )

    # 软合并与缓存开关
    parser.add_argument(
        '--use_soft_merging',
        action='store_true',
        help='Enable Soft Merging (IoS-based decay) in mask post-processing'
    )

    # 掩码级全局缓存
    parser.add_argument(
        '--use_global_cache',
        action='store_true',
        help='Enable Global Cache (Mask-level) during evaluation'
    )
    parser.add_argument(
        '--global_cache_capacity',
        type=int,
        default=20,
        help='Maximum number of mask-level prototypes per class in Global Cache'
    )
    parser.add_argument(
        '--global_cache_beta',
        type=float,
        default=5.0,
        help='Beta parameter for affinity computation in Global Cache'
    )

    # 像素级局部缓存
    parser.add_argument(
        '--use_local_cache',
        action='store_true',
        help='Enable Local Cache (Pixel-level) during evaluation'
    )
    parser.add_argument(
        '--local_cache_capacity',
        type=int,
        default=100,
        help='Maximum number of pixel-level prototypes per class in Local Cache'
    )
    parser.add_argument(
        '--local_cache_beta',
        type=float,
        default=10.0,
        help='Beta parameter for affinity computation in Local Cache'
    )

    # 融合温度
    parser.add_argument(
        '--temperature',
        type=float,
        default=15.0,
        help='Temperature for dynamic weight computation in cache fusion'
    )

    # 缓存样本选择
    parser.add_argument(
        '--use_herding',
        action='store_true',
        help='Enable Herding algorithm for intelligent cache sample selection'
    )
    parser.add_argument(
        '--herding_overshoot_factor',
        type=float,
        default=1.0,
        help='Overshoot factor in Herding algorithm'
    )
    parser.add_argument(
        '--use_mode_in_herding',
        action='store_true',
        help='Use mode instead of mean for prototype selection in Herding'
    )

    # 缓存作用范围
    parser.add_argument(
        '--use_cache_for_prompt',
        action='store_true',
        dest='use_cache_for_prompt',
        help='Use cache fusion for generating SAM prompts'
    )
    parser.add_argument(
        '--no_cache_for_prompt',
        action='store_false',
        dest='use_cache_for_prompt',
        help='Disable cache fusion for generating SAM prompts'
    )
    parser.set_defaults(use_cache_for_prompt=True)

    parser.add_argument(
        '--use_cache_for_final',
        action='store_true',
        dest='use_cache_for_final',
        help='Use cache fusion for final logits'
    )
    parser.add_argument(
        '--no_cache_for_final',
        action='store_false',
        dest='use_cache_for_final',
        help='Disable cache fusion for final logits'
    )
    parser.set_defaults(use_cache_for_final=True)

    # 局部缓存的写入阈值
    parser.add_argument(
        '--area_threshold_type',
        type=str,
        default='ratio',
        choices=['pixel', 'ratio'],
        help='Choose thresholding method: "pixel" (absolute area) or "ratio" (relative to image size).'
    )
    parser.add_argument(
        '--cache_min_mask_area',
        type=int,
        default=100,
        help='【Cache 更新 - pixel 模式】Minimum pixel area for cache update when area_threshold_type="pixel"'
    )
    parser.add_argument(
        '--cache_min_mask_ratio',
        type=float,
        default=0.001,
        help='【Cache 更新 - ratio 模式】Relative mask area threshold (e.g., 0.001 for 0.1%% of image).'
    )
    parser.add_argument(
        '--cache_score_thresh',
        type=float,
        default=0.05,
        help='Safety score threshold to filter out pure noise.'
    )
    parser.add_argument(
        '--cache_max_entropy_thresh',
        type=float,
        default=10.0,
        help='Maximum allowed entropy for a mask to update the cache. Masks with higher entropy are rejected.'
    )
    parser.add_argument(
        '--local_cache_sample_stride',
        type=int,
        default=5,
        help='Stride for entropy-based sampling in Local Cache.'
    )
    parser.add_argument(
        '--freetta_max_tokens_per_mask',
        type=int,
        default=256,
        help='局部 GMM 按熵排序并按步长采样后，单个掩码可用于更新的最大 token 数。'
    )
    # 统计日志
    parser.add_argument('--log_statistics', action='store_true')
    parser.add_argument('--log_filename', type=str, default='mask_stats.csv')
    parser.add_argument('--grpo_debug_log', type=str, default='grpo_stats.csv')
    # 文本残差更新可选原 GRPO 或区域可靠性加权交叉熵，默认保持原实验设置。
    parser.add_argument('--text_residue_objective', choices=['grpo', 'reliability_ce'], default='grpo')
    parser.add_argument('--text_residue_fp32', action='store_true',
                        help='显式使用 FP32 文本残差；可用于与默认 FP32 的可靠性 CE 对齐数值精度。')
    parser.add_argument('--reliability_ce_kl_coef', type=float, default=0.0,
                        help='可靠性交叉熵的可选 KL 系数；默认 0 表示纯加权交叉熵。')
    parser.add_argument('--grpo_lr', type=float, default=1e-4)
    parser.add_argument('--grpo_num_epochs', type=int, default=3)
    parser.add_argument('--grpo_clip_ratio', type=float, default=0.2)
    parser.add_argument('--grpo_kl_coef', type=float, default=0.01)
    parser.add_argument('--grpo_reward_quality_weight', type=float, default=0.7)
    parser.add_argument('--grpo_reward_co_weight', type=float, default=0.2)
    parser.add_argument('--grpo_reward_entropy_weight', type=float, default=0.1)
    parser.add_argument('--grpo_min_reward_std', type=float, default=1e-4)

    # 协方差消融只影响局部 GMM，原共享对角模式继续作为默认设计。
    parser.add_argument('--gmm_covariance_type', default='shared_diag',
                        choices=['shared_diag', 'identity', 'shared_full', 'class_specific_full', 'low_rank'])
    parser.add_argument('--gmm_cov_rank', type=int, default=16,
                        help='低秩因子的列数，必须小于 CLIP 特征维数。')
    parser.add_argument('--gmm_cov_reg', type=float, default=1e-4,
                        help='新增完整矩阵的对角正则和低秩模式的正对角下界。')
    # 原方法的初始化敏感性实验；不传参数时继续使用 N_k0=1、Sigma0=I。
    parser.add_argument('--gmm_init_count', type=float, default=1.0,
                        help='shared_diag 每类初始有效计数，总有效计数同步设为类别数乘此值。')
    parser.add_argument('--gmm_init_cov_scale', type=float, default=1.0,
                        help='shared_diag 初始协方差 Sigma0=sI 中的正尺度 s。')

    # 中间结果输出间隔
    parser.add_argument(
        '--output_interval',
        type=int,
        default=50,
        help='Output intermediate results every N batches (0 to disable). Default: 50'
    )
    return parser


def main(args):

    save_configuration(args)

    start_time = time.time()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    all_results_path = os.path.join(args.save_dir, "results.txt")
    os.makedirs(os.path.dirname(all_results_path), exist_ok=True)

    all_results = dict()
    headers = "mIoU, mDice, mAcc"
    adapt_time_all_corr = []
    eval_time_all_corr = []

    for c_idx, corruption in enumerate(args.corruptions_list):#逐个corruption
        data_loader, org_classes = segmentation_datasets.prepare_data(args.dataset, args.data_dir, args.init_resize,
                                                                  args.patch_size, args.patch_stride, corruption=corruption,
                                                                  batch_size=args.batch_size, num_workers=args.workers)

        # 类别扩展用于文本编码，计算指标前合并回原类别。
        if args.class_extensions and data_loader.dataset.class_extensions is not None:#是否使用类扩展
            ext_classes = data_loader.dataset.class_extensions
            args.classes = ext_classes
            print(f"\n+++ Using class extensions")
            print(f"+++ The number of classes [no extension]: {len(org_classes)}")
            print(f"+++ The number of classes after extension:  {len(ext_classes)}")

        else:
            args.classes = org_classes
            print(f"\n+++ The number of classes [no extension]: {len(org_classes)}")

        num_org_classes = len(org_classes)
        ignore_index = data_loader.dataset.ignore_index

        adapt_method = get_method(args, device)

        c_results_path = os.path.join(args.save_dir, f"{c_idx:02}_{corruption}", "results.txt")
        os.makedirs(os.path.dirname(c_results_path), exist_ok=True)

        miou_seeds = []
        dice_seeds = []
        acc_seeds = []
        loss_seed_report = []#每个 trial 的“平均每步 loss 曲线”

        for t in range(args.trials):#逐个trial（不同种子）
            results = []#存结果
            loss_batch_report = []#存每个 batch 的 loss 曲线（shape 大致 [num_batches, steps]）
            for batch_idx, data in tqdm(enumerate(data_loader), total=len(data_loader)):

                inputs = data['img_patches'] #patch输入
                labels = data['gt_patches']  #patch GT
                original_gts = data['gt'] #原图GT
                original_imgs = data['original_imgs'] #原图输入

                patch_grid_shape = data['meta']['patch_grid_shape'] #每张原图被切成 (gh, gw) 的 patch 网格
                image_shapes = data['meta']['img_shape'] #resize后的尺寸
                inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)

                # 每个批次开始时恢复原始模型和优化器状态。
                adapt_method.reset()
                if args.adapt:
                    loss_iter_report = adapt_method.adapt(inputs)
                    loss_batch_report.append(loss_iter_report)

                # 启用 SAM 时同时传入原图与切块元信息。
                with torch.no_grad():
                    if adapt_method.use_sam_refinement:
                        reconstructed_preds = adapt_method.evaluate(
                            inputs,
                            original_imgs=original_imgs,
                            meta=data['meta']
                        )
                    else:
                        patch_preds = adapt_method.evaluate(inputs)
                        if args.init_resize:
                            # 从 meta 中获取所需参数
                            patch_grid_shape = data['meta']['patch_grid_shape']
                            image_shapes = data['meta']['img_shape']
                            reconstructed_preds = aggregate_pred_patches(
                                patch_preds, patch_grid_shape, image_shapes,
                                args.patch_size, args.patch_stride
                            )
                        else:
                            reconstructed_preds = patch_preds

                for idx, (pd, gt) in enumerate(zip(reconstructed_preds, original_gts)):#计算指标逐张图累计
                    pd = pd.softmax(dim=0)

                    if args.class_extensions and data_loader.dataset.class_extensions is not None:
                        ext_to_real_cls_indx = torch.Tensor(data_loader.dataset.extentions_to_real_class_idx).to(torch.int64).to(device)
                        num_cls, num_queries = max(ext_to_real_cls_indx) + 1, len(ext_to_real_cls_indx)
                        ext_to_real_cls_indx = torch.nn.functional.one_hot(ext_to_real_cls_indx)
                        ext_to_real_cls_indx = ext_to_real_cls_indx.T.view(num_cls, num_queries, 1, 1)
                        pd = pd.unsqueeze(0)
                        pd = (pd * ext_to_real_cls_indx).max(1)[0]

                    pd = pd.argmax(dim=0)
                    pd = pd.to(gt.device)
                    gt = gt[0]
                    results.append(intersect_and_union(pd, gt, num_org_classes, ignore_index))

                # 定期输出中间结果
                if hasattr(args, 'output_interval') and args.output_interval > 0:
                    if (batch_idx + 1) % args.output_interval == 0 and len(results) > 0:
                        # 计算当前累积的指标
                        current_metrics = process_metrics(results, org_classes)
                        num_images = len(results)
                        total_batches = len(data_loader)
                        progress = (batch_idx + 1) / total_batches * 100
                        print(f"\n[Intermediate Results @ batch {batch_idx+1}/{total_batches} ({progress:.1f}%)] "
                              f"Images processed: {num_images}, "
                              f"mIoU: {current_metrics['mIoU']:.4f}, "
                              f"mDice: {current_metrics['mDice']:.4f}, "
                              f"mAcc: {current_metrics['mAcc']:.4f}")

                # 每100张图片打印一次 SAM 统计
                if hasattr(args, 'use_sam_refinement') and args.use_sam_refinement:
                    if hasattr(adapt_method, 'sam_stats') and adapt_method.sam_stats:
                        if (batch_idx + 1) % 100 == 0:
                            stats = adapt_method.sam_stats
                            print(f"\n[SAM Stats @ batch {batch_idx+1}] "
                                  f"Images: {stats['total_images']}, "
                                  f"Masks generated: {stats['total_masks_generated']}, "
                                  f"Masks kept: {stats['total_masks_kept']}, "
                                  f"Classes refined: {stats['classes_refined']}")
                            if stats['avg_score']:
                                print(f"  Avg score: {np.mean(stats['avg_score']):.4f}")

            loss_batch_report = np.array(loss_batch_report) if loss_batch_report else np.array([[0]])

            # 汇总每步适应损失。
            avg_loss_per_iter = np.mean(loss_batch_report, axis=0)  # Shape: [10] (for 10 iterations)
            loss_seed_report.append(avg_loss_per_iter)

            metrics = process_metrics(results, org_classes)
            miou_seeds.append(metrics['mIoU'])
            dice_seeds.append(metrics['mDice'])
            acc_seeds.append(metrics['mAcc'])
            print(f"Results for corruption: {corruption}, trial: {t}, mIoU:  {metrics['mIoU']}, mDice:  {metrics['mDice']}, mAcc: {metrics['mAcc']}")

            # 在每个 trial 结束时打印完整的 SAM 统计
            if hasattr(args, 'use_sam_refinement') and args.use_sam_refinement:
                if hasattr(adapt_method, 'sam_stats') and adapt_method.sam_stats:
                    stats = adapt_method.sam_stats
                    print(f"\n{'='*60}")
                    print(f"[SAM Final Statistics for {corruption}, trial {t}]")
                    print(f"  - Total images processed: {stats['total_images']}")
                    print(f"  - Total classes processed: {stats['total_classes_processed']}")
                    print(f"  - Total masks generated by SAM: {stats['total_masks_generated']}")
                    print(f"  - Total masks kept after filtering: {stats['total_masks_kept']}")
                    print(f"  - Classes with SAM refinement: {stats['classes_refined']}")
                    if stats['avg_score']:
                        print(f"  - Average mask score: {np.mean(stats['avg_score']):.4f}")
                        print(f"  - Score range: [{min(stats['avg_score']):.4f}, {max(stats['avg_score']):.4f}]")
                    if stats['total_masks_generated'] > 0:
                        keep_rate = stats['total_masks_kept'] / stats['total_masks_generated'] * 100
                        print(f"  - Mask keep rate: {keep_rate:.1f}%")
                    print(f"{'='*60}\n")

                    # 重置统计
                    adapt_method.sam_stats = {
                        'total_images': 0,
                        'total_classes_processed': 0,
                        'total_masks_generated': 0,
                        'total_masks_kept': 0,
                        'classes_refined': 0,
                        'avg_score': [],
                    }

            # 保留各层权重及其均值和标准差。
            if adapt_method.model.weights_track:
                weights_path = os.path.join(args.save_dir, "weights")
                weights = adapt_method.model.weights_track
                weights = np.hstack(weights)
                os.makedirs(weights_path, exist_ok=True)
                np.save(os.path.join(weights_path, f"{corruption}_s{t}.npy"), np.array(weights))
                weights_mean = np.mean(weights, axis=1)
                weights_std = np.std(weights, axis=1)
                plt.figure()
                plt.errorbar(range(len(weights_mean)), weights_mean, yerr=weights_std, fmt='o')
                plt.xlabel('Layer')
                plt.ylabel('Weight')
                plt.title(f'Mean and Std of Weights for {corruption}')
                plt.savefig(os.path.join(weights_path, f"{corruption}_s{t}.png"))
                plt.close()
                adapt_method.model.weights_track = []

        miou_mean, miou_std = np.array(miou_seeds).mean(), np.array(miou_seeds).std()
        dice_mean, dice_std = np.array(dice_seeds).mean(), np.array(dice_seeds).std()
        acc_mean, acc_std = np.array(acc_seeds).mean(), np.array(acc_seeds).std()

        print(f"mIoU:  {miou_mean:.2f},{miou_std:.2f}")
        print(f"mDice: {dice_mean:.2f},{dice_std:.2f}")
        print(f"mAcc:  {acc_mean:.2f},{acc_std:.2f}")

        c_results_print = f"{miou_mean:.2f} +/- {miou_std:.2f}, {dice_mean:.2f} +/- {dice_std:.2f}, {acc_mean:.2f} +/- {acc_std:.2f}"
        with open(c_results_path, 'w') as f:
            f.write(headers + "\n")
            f.write(c_results_print)

        all_results[corruption] = c_results_print

        # 对同一扰动条件的多次运行取平均。
        loss_seed_report = np.array(loss_seed_report)
        avg_loss_over_seeds = np.mean(loss_seed_report, axis=0)  # 每个适应步骤对应一个均值

        if args.plot_loss and args.adapt:

            plt.figure()
            plt.plot(range(1, len(avg_loss_over_seeds)+1), avg_loss_over_seeds)
            plt.xlabel('Iteration')
            plt.ylabel('Average Loss')
            plt.title(f'Average Loss per Iteration for {corruption}')

            save_path = os.path.join(args.save_dir, f'loss_{corruption}.png')
            plt.savefig(save_path)
            plt.close()

        # 统计运行时间时排除前二十次预热。
        if args.runtime_calculation:
            if args.adapt:
                mean_adapt_time = np.mean(adapt_method.adapt_times[20:]) if len(adapt_method.adapt_times) > 20 else 0
                std_adapt_time = np.std(adapt_method.adapt_times[20:]) if len(adapt_method.adapt_times) > 20 else 0
            else:
                mean_adapt_time = 0
                std_adapt_time = 0

            mean_eval_time = np.mean(adapt_method.eval_times[20:]) if len(adapt_method.eval_times) > 20 else 0
            std_eval_time = np.std(adapt_method.eval_times[20:]) if len(adapt_method.eval_times) > 20 else 0

            mean_total_time = mean_adapt_time + mean_eval_time

            run_time_txt = f"{corruption}, {mean_adapt_time:0.3f} +/- {std_adapt_time:0.3f}, {mean_eval_time:0.3f} +/- {std_eval_time:0.3f}, {mean_total_time:0.3f}"
            print(run_time_txt)

            runtime_save_dir = os.path.join(args.save_dir, "runtime.txt")
            with open(runtime_save_dir, 'a+') as f:
                f.write(run_time_txt + "\n")

            adapt_time_all_corr.append(mean_adapt_time)
            eval_time_all_corr.append(mean_eval_time)

    total_duration = time.time() - start_time
    mean_duration_per_seed = total_duration / args.trials
    gpu_info = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    with open(all_results_path, 'w') as f:
        f.write(headers + "\n")
        for corruption, results in all_results.items():
            f.write(f"{corruption}, {results}\n")
        f.write(f"\nGPU: {gpu_info}\n")
        f.write(f"Total Duration (s): {total_duration:.2f}\n")
        f.write(f"Mean Duration per Seed (s): {mean_duration_per_seed:.2f}\n")


if __name__ == "__main__":
    args = argparser().parse_args()
    set_global_seeds(args.seed)
    main(args)
