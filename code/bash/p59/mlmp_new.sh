#!/usr/bin/env bash
# Evaluate MLMP on the Context59 validation set.
set -euo pipefail
GPU_ID="${GPU_ID:-0}"
DATASET=PascalContext59Dataset
DATA_DIR="data/VOC2010/"
INIT_RESIZE=(224 224)
CORRUPTIONS=(original gaussian_noise shot_noise impulse_noise defocus_blur glass_blur motion_blur zoom_blur snow frost fog brightness contrast elastic_transform pixelate jpeg_compression)
TRIALS=1

source "$(dirname -- "${BASH_SOURCE[0]}")/../_run_mlmp.sh"
