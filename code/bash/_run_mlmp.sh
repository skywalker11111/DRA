#!/usr/bin/env bash
# 七个数据集共用同一套模型和适应参数，数据路径、图像尺寸及测试条件由各入口指定。
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# 以 224×224 为基准，按入口设置的输入面积等比例换算，先乘后除保留 12.5 倍的比例。
BASE_AREA=$((224 * 224))
INPUT_AREA=$((INIT_RESIZE[0] * INIT_RESIZE[1]))
AREA_THRESHOLD_TYPE=pixel
PROMPT_MIN_MASK_AREA=$((50 * INPUT_AREA / BASE_AREA))
CACHE_MIN_MASK_AREA=$((350 * INPUT_AREA / BASE_AREA))
FREETTA_MAX_TOKENS_PER_MASK=$((256 * INPUT_AREA / BASE_AREA))
# Cityscapes 每隔 3 个位置取一个 token，提高掩码内的采样密度。
if [[ "$DATASET" == CityscapesDataset ]]; then
    LOCAL_CACHE_SAMPLE_STRIDE=3
else
    LOCAL_CACHE_SAMPLE_STRIDE=5
fi
CACHE_MAX_ENTROPY_THRESH=2.0

# 默认输出目录使用换算后的缓存面积，区分不同阈值的结果。
RUN_NAME=mlmp_SAM_IoS_LocalCache50
TEXT_ARGS=()
if [[ "$DATASET" == PascalVOC21Dataset ]]; then
    # VOC21 默认用 FP32 更新文本残差，其余入口保留 Python 的原始精度设置。
    RUN_NAME=mlmp_momentum_0.4
    TEXT_RESIDUE_OBJECTIVE="${TEXT_RESIDUE_OBJECTIVE:-grpo}"
    case "$TEXT_RESIDUE_OBJECTIVE" in
        grpo|reliability_ce) ;;
        *) printf '不支持的文本残差目标：%s\n' "$TEXT_RESIDUE_OBJECTIVE" >&2; exit 2 ;;
    esac
    TEXT_ARGS+=(--text_residue_objective "$TEXT_RESIDUE_OBJECTIVE")
    case "${TEXT_RESIDUE_FP32:-1}" in
        1) TEXT_ARGS+=(--text_residue_fp32) ;;
        0) ;;
        *) printf 'TEXT_RESIDUE_FP32 只能为 0 或 1\n' >&2; exit 2 ;;
    esac
    TEXT_ARGS+=(--reliability_ce_kl_coef "${RELIABILITY_CE_KL_COEF:-0.0}")
fi
BASE_SAVE_DIR=".save/${DATASET}/${RUN_NAME}_${AREA_THRESHOLD_TYPE}${CACHE_MIN_MASK_AREA}_Stride${LOCAL_CACHE_SAMPLE_STRIDE}_MAXentropy${CACHE_MAX_ENTROPY_THRESH}/"
if [[ "$DATASET" == PascalVOC21Dataset && "$TEXT_RESIDUE_OBJECTIVE" == reliability_ce ]]; then
    BASE_SAVE_DIR="${BASE_SAVE_DIR%/}_text_reliability_ce/"
fi

# 使用数组传递多值参数，防止路径含空格时被拆分。
args=(
    --adapt --method mlmp --prompt_dir prompts.yaml
    --vision_outputs {-1..-18} --alpha_cls 1.0
    --ovss_type naclip --ovss_backbone ViT-L/14
    --save_dir "${SAVE_DIR:-$BASE_SAVE_DIR}" "${TEXT_ARGS[@]}"
    --data_dir "$DATA_DIR" --dataset "$DATASET" --workers 4
    --init_resize "${INIT_RESIZE[@]}" --patch_size 224 224 --patch_stride 112
    --corruptions_list "${CORRUPTIONS[@]}"
    --lr 0.001 --steps 10 --batch-size 1 --trials "$TRIALS" --seed 0
    --plot_loss --class_extensions

    # SAM 候选掩码使用语义和几何评分，随后执行非极大值抑制及软合并。
    --use_sam_refinement --sam_checkpoint ./weights/sam_vit_b_01ec64.pth --sam_model_type vit_b
    --semantic_weight 0.4 --geo_weight 0.6 --cov_exp 1.0 --use_semantic
    --prompt_type box --post_process nms --topk_num 1 --nms_iou_thresh 0.9
    --score_thresh 0.1 --response_thresh_ratio 0.3 --min_mask_area "$PROMPT_MIN_MASK_AREA" --num_sample_points 10
    --use_soft_merging

    # 保留全局缓存的参数值，默认只启用局部缓存。
    --global_cache_capacity 4 --global_cache_beta 5.0
    --use_local_cache --local_cache_capacity 20 --local_cache_beta 5.0
    --temperature 15 --use_herding --herding_overshoot_factor 1.0
    --area_threshold_type "$AREA_THRESHOLD_TYPE" --cache_min_mask_area "$CACHE_MIN_MASK_AREA"
    --cache_min_mask_ratio 0.001 --cache_score_thresh 0.05
    --cache_max_entropy_thresh "$CACHE_MAX_ENTROPY_THRESH"
    --local_cache_sample_stride "$LOCAL_CACHE_SAMPLE_STRIDE"
    --freetta_max_tokens_per_mask "$FREETTA_MAX_TOKENS_PER_MASK"
    --log_statistics --log_filename "${DATASET}_mask_stats_analysis.csv"
)
CUDA_VISIBLE_DEVICES="$GPU_ID" exec "${PYTHON_BIN:-python}" main.py "${args[@]}" "$@"
