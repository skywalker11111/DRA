#!/usr/bin/env bash
# Evaluate MLMP on the Cityscapes validation set.
set -euo pipefail
GPU_ID="${GPU_ID:-0}"
DATASET=CityscapesDataset
DATA_DIR="./data/cityscapes/"
INIT_RESIZE=(1120 560)
CORRUPTIONS=(original)
TRIALS=1

source "$(dirname -- "${BASH_SOURCE[0]}")/../_run_mlmp.sh"
