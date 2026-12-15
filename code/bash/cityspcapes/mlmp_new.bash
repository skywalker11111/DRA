#!/usr/bin/env bash
# 在 CityscapesDataset 验证集上运行 MLMP，保留该数据集的默认测试条件。
set -euo pipefail
GPU_ID="${GPU_ID:-0}"
DATASET=CityscapesDataset
DATA_DIR="./data/cityscapes/"
INIT_RESIZE=(1120 560)
CORRUPTIONS=(original)
TRIALS=1

source "$(dirname -- "${BASH_SOURCE[0]}")/../_run_mlmp.sh"
