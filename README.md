# Distributional Residual Adaptation for Open-Vocabulary Segmentation

This is the official repository for our **AAAI-27** paper on Distributional Residual Adaptation (DRA). DRA adapts open-vocabulary segmentation models to corrupted images at test time using reliable regions and class-specific feature distributions.

- **Camera-ready paper** — `paper/camera_ready.pdf` (pending release)
- **Extended version with appendices, additional experiments, and derivations** — `paper/extended_with_appendix.pdf` (pending release)
- **arXiv preprint** — Link pending
- **Code** — [Installation, evaluation scripts and settings](code/README.md)
- **Data** — [Dataset downloads and label preparation](data/README.md) · [Prepared validation data](data/README.md#prepared-validation-data)

## Getting started

```bash
git clone https://github.com/skywalker11111/DRA.git
cd DRA/code
```

1. [Install the dependencies](code/README.md#installation) with Python 3.10.
2. [Download the checkpoints, tokenizer and frost textures](code/README.md#model-downloads). The two checkpoints are [CLIP ViT-L/14](https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt) and [SAM ViT-B](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth). Place them in `code/weights/`.
3. Prepare [PASCAL VOC 2012](data/README.md#pascal-voc-2012) for the example below, or select another [dataset](data/README.md). Images and annotations live under `code/data/`.

Run VOC21 from `DRA/code/`. By default, the launcher evaluates clean images and all 15 corruptions at severity 5, with one trial per condition.

```bash
GPU_ID=0 SAVE_DIR=.save/v21 bash bash/v21/mlmp_new.sh
```

The run writes mIoU, mDice and mAcc to `.save/v21/results.txt`. For clean images only, append `--corruptions_list original`. See the [seven evaluation settings](code/README.md#evaluation) for the other datasets and corruption options.

## Repository structure

| Directory | Contents |
| --- | --- |
| [code/](code/) | Adaptation method, model implementations, launchers and label converters |
| [data/](data/) | Dataset download and preparation guide |
| [paper/](paper/) | Paper versions and release status |
| [assets/](assets/) | Figures, videos and demos |

Checkpoints, datasets and generated results are excluded from Git. See the [license and acknowledgements](code/README.md#license-and-acknowledgements) for the code and its dependencies.
