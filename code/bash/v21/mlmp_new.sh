#!/usr/bin/env bash
# 在 PascalVOC21Dataset 验证集上运行 MLMP，保留该数据集的默认测试条件。
set -euo pipefail
GPU_ID="${GPU_ID:-0}"
DATASET=PascalVOC21Dataset
DATA_DIR="./data/VOC2012/"
INIT_RESIZE=(224 224)
CORRUPTIONS=(original gaussian_noise defocus_blur snow contrast)
TRIALS=1

source "$(dirname -- "${BASH_SOURCE[0]}")/../_run_mlmp.sh"
