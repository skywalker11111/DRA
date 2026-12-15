#!/usr/bin/env bash
# Each launcher sets the dataset, input size and evaluation conditions.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# Multiply before dividing to preserve the 12.5x area scale for Cityscapes.
BASE_AREA=$((224 * 224))
INPUT_AREA=$((INIT_RESIZE[0] * INIT_RESIZE[1]))
AREA_THRESHOLD_TYPE=pixel
PROMPT_MIN_MASK_AREA=$((50 * INPUT_AREA / BASE_AREA))
CACHE_MIN_MASK_AREA=$((350 * INPUT_AREA / BASE_AREA))
FREETTA_MAX_TOKENS_PER_MASK=$((256 * INPUT_AREA / BASE_AREA))
# Sample every third token on the larger Cityscapes grid.
if [[ "$DATASET" == CityscapesDataset ]]; then
    LOCAL_CACHE_SAMPLE_STRIDE=3
else
    LOCAL_CACHE_SAMPLE_STRIDE=5
fi
CACHE_MAX_ENTROPY_THRESH=2.0

# Include the scaled cache threshold and stride in the output path.
RUN_NAME=mlmp_SAM_IoS_LocalCache50
TEXT_ARGS=()
if [[ "$DATASET" == PascalVOC21Dataset ]]; then
    # VOC21 uses FP32 text residuals. The other launchers keep FP16.
    TEXT_ARGS+=(--text_residue_fp32)
    RUN_NAME=mlmp_momentum_0.4
fi
BASE_SAVE_DIR=".save/${DATASET}/${RUN_NAME}_${AREA_THRESHOLD_TYPE}${CACHE_MIN_MASK_AREA}_Stride${LOCAL_CACHE_SAMPLE_STRIDE}_MAXentropy${CACHE_MAX_ENTROPY_THRESH}/"

# Preserve argument boundaries for lists and paths containing spaces.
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

    # Score SAM masks by semantic agreement and geometry, then apply NMS and soft merging.
    --use_sam_refinement --sam_checkpoint ./weights/sam_vit_b_01ec64.pth --sam_model_type vit_b
    --semantic_weight 0.4 --geo_weight 0.6 --cov_exp 1.0 --use_semantic
    --topk_num 1 --nms_iou_thresh 0.9
    --score_thresh 0.1 --response_thresh_ratio 0.3 --min_mask_area "$PROMPT_MIN_MASK_AREA"
    --use_soft_merging

    # Update the local GMM with reliable mask regions.
    --use_local_cache
    --cache_min_mask_area "$CACHE_MIN_MASK_AREA"
    --cache_score_thresh 0.05
    --cache_max_entropy_thresh "$CACHE_MAX_ENTROPY_THRESH"
    --local_cache_sample_stride "$LOCAL_CACHE_SAMPLE_STRIDE"
    --freetta_max_tokens_per_mask "$FREETTA_MAX_TOKENS_PER_MASK"
    --log_statistics --log_filename "${DATASET}_mask_stats_analysis.csv"
)
CUDA_VISIBLE_DEVICES="$GPU_ID" exec "${PYTHON_BIN:-python}" main.py "${args[@]}" "$@"
