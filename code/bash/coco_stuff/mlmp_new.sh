#!/usr/bin/env bash
# Evaluate MLMP on the COCO-Stuff validation set.
set -euo pipefail
GPU_ID="${GPU_ID:-0}"
DATASET=COCOStuffDataset
DATA_DIR="./data/coco_stuff164k/"
INIT_RESIZE=(224 224)
CORRUPTIONS=(original)
TRIALS=1

source "$(dirname -- "${BASH_SOURCE[0]}")/../_run_mlmp.sh"
