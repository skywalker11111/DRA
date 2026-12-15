"""Run MLMP test-time adaptation and summarize segmentation metrics for each condition."""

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

    # Input and output locations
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

    # Dataset and image tiling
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
        help='List of corruptions to apply for robustness (e.g., gaussian_noise, motion_blur)'
    )

    # Vision backbone and class name extensions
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

    # Test-time adaptation
    parser.add_argument(
        '--adapt',
        action='store_true',
        help='Enable test-time adaptation'
    )
    parser.add_argument(
        '--method',
        type=str,
        default='mlmp', choices=['mlmp'],
        help='Test-time adaptation method'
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

    # Random seed and reporting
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

    # Visual features and classification loss
    parser.add_argument(
        '--vision_outputs',
        nargs='+',
        type=int,
        default=(-1,),
        help='Indices of vision layers to extract outputs from'
    )
    parser.add_argument(
        '--alpha_cls',
        type=float,
        default=1.0,
        help='Weight for the classification loss in MLMP'
        )

    # SAM generates candidate masks from bounding boxes.
    parser.add_argument('--sam_backend', choices=['sam'], default='sam')
    parser.add_argument(
        '--use_sam_refinement',
        action='store_true',
        help='Enable SAM-based mask refinement in evaluation'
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
        choices=['vit_b'],
        help='SAM model type'
    )

    # Mask scoring weights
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

    # Box prompts and mask selection
    parser.add_argument(
        '--topk_num',
        type=int,
        default=1,
        help='Keep at most ten times this many masks per class after NMS.'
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
        help='Minimum contour area in pixels for a SAM box prompt'
    )

    # Mask merging
    parser.add_argument(
        '--use_soft_merging',
        action='store_true',
        help='Enable Soft Merging (IoS-based decay) in mask post-processing'
    )

    # Local Gaussian mixture model
    parser.add_argument(
        '--use_local_cache',
        action='store_true',
        help='Enable Local Cache (Pixel-level) during evaluation'
    )
    # Thresholds for updating the local cache
    parser.add_argument(
        '--cache_min_mask_area',
        type=int,
        default=100,
        help='Minimum mask area in pixels for a cache update'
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
        help='Maximum number of tokens per mask after entropy sorting and strided sampling.'
    )
    # Mask and GRPO statistics
    parser.add_argument('--log_statistics', action='store_true')
    parser.add_argument('--log_filename', type=str, default='mask_stats.csv')
    parser.add_argument('--grpo_debug_log', type=str, default='grpo_stats.csv')
    parser.add_argument('--text_residue_fp32', action='store_true',
                        help='Use FP32 text residuals for VOC21.')

    # Progress reporting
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

    for c_idx, corruption in enumerate(args.corruptions_list):
        data_loader, org_classes = segmentation_datasets.prepare_data(args.dataset, args.data_dir, args.init_resize,
                                                                  args.patch_size, args.patch_stride, corruption=corruption,
                                                                  batch_size=args.batch_size, num_workers=args.workers)

        # Encode class name variants separately and merge them before computing metrics.
        if args.class_extensions and data_loader.dataset.class_extensions is not None:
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
        loss_seed_report = []  # Mean loss per step for each trial

        for t in range(args.trials):
            results = []
            loss_batch_report = []  # One loss curve per batch
            for batch_idx, data in tqdm(enumerate(data_loader), total=len(data_loader)):

                inputs = data['img_patches']
                labels = data['gt_patches']  # Patch labels
                original_gts = data['gt']  # Full-image labels
                original_imgs = data['original_imgs']  # Images for SAM

                patch_grid_shape = data['meta']['patch_grid_shape']  # Patch grid for each image
                image_shapes = data['meta']['img_shape']  # Resized image shapes
                inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)

                # Restore the model and optimizer at the start of each batch.
                adapt_method.reset()
                if args.adapt:
                    loss_iter_report = adapt_method.adapt(inputs)
                    loss_batch_report.append(loss_iter_report)

                # SAM needs the full images and their patch layouts.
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
                            # Recover the image layout from the batch metadata.
                            patch_grid_shape = data['meta']['patch_grid_shape']
                            image_shapes = data['meta']['img_shape']
                            reconstructed_preds = aggregate_pred_patches(
                                patch_preds, patch_grid_shape, image_shapes,
                                args.patch_size, args.patch_stride
                            )
                        else:
                            reconstructed_preds = patch_preds

                for idx, (pd, gt) in enumerate(zip(reconstructed_preds, original_gts)):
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

                # Report cumulative metrics at the requested interval.
                if hasattr(args, 'output_interval') and args.output_interval > 0:
                    if (batch_idx + 1) % args.output_interval == 0 and len(results) > 0:
                        current_metrics = process_metrics(results, org_classes)
                        num_images = len(results)
                        total_batches = len(data_loader)
                        progress = (batch_idx + 1) / total_batches * 100
                        print(f"\n[Intermediate Results @ batch {batch_idx+1}/{total_batches} ({progress:.1f}%)] "
                              f"Images processed: {num_images}, "
                              f"mIoU: {current_metrics['mIoU']:.4f}, "
                              f"mDice: {current_metrics['mDice']:.4f}, "
                              f"mAcc: {current_metrics['mAcc']:.4f}")

                # Report SAM statistics every 100 batches.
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

            # Average the adaptation loss at each step.
            avg_loss_per_iter = np.mean(loss_batch_report, axis=0)  # Shape: [10] (for 10 iterations)
            loss_seed_report.append(avg_loss_per_iter)

            metrics = process_metrics(results, org_classes)
            miou_seeds.append(metrics['mIoU'])
            dice_seeds.append(metrics['mDice'])
            acc_seeds.append(metrics['mAcc'])
            print(f"Results for corruption: {corruption}, trial: {t}, mIoU:  {metrics['mIoU']}, mDice:  {metrics['mDice']}, mAcc: {metrics['mAcc']}")

            # Summarize SAM masks for this trial.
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

                    # Reset counters for the next trial.
                    adapt_method.sam_stats = {
                        'total_images': 0,
                        'total_classes_processed': 0,
                        'total_masks_generated': 0,
                        'total_masks_kept': 0,
                        'classes_refined': 0,
                        'avg_score': [],
                    }

            # Save the layer weights and their summary statistics.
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

        # Average over trials of the same corruption.
        loss_seed_report = np.array(loss_seed_report)
        avg_loss_over_seeds = np.mean(loss_seed_report, axis=0)  # One mean per adaptation step

        if args.plot_loss and args.adapt:

            plt.figure()
            plt.plot(range(1, len(avg_loss_over_seeds)+1), avg_loss_over_seeds)
            plt.xlabel('Iteration')
            plt.ylabel('Average Loss')
            plt.title(f'Average Loss per Iteration for {corruption}')

            save_path = os.path.join(args.save_dir, f'loss_{corruption}.png')
            plt.savefig(save_path)
            plt.close()

        # Exclude the first 20 timing samples as warm-up.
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
