#!/usr/bin/env bash
# 在 COCOStuffDataset 验证集上运行 MLMP，保留该数据集的默认测试条件。
set -euo pipefail
GPU_ID="${GPU_ID:-0}"
DATASET=COCOStuffDataset
DATA_DIR="./data/coco_stuff164k/"
INIT_RESIZE=(224 224)
CORRUPTIONS=(original)
TRIALS=1

source "$(dirname -- "${BASH_SOURCE[0]}")/../_run_mlmp.sh"
