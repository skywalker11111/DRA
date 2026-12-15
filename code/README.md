# DRA implementation

DRA uses NACLIP ViT-L/14 for dense features and SAM ViT-B for candidate masks. Reliable regions update a local online Gaussian mixture model. A learned text residual adapts the class prototypes. The implementation retains the `mlmp_new` launcher names and `--method mlmp` identifier from the MLMP codebase.

## Installation

Run the following commands in `DRA/code/`. This example targets Linux x86-64, Python 3.10 and CUDA 11.8.

```bash
conda create -n dra python=3.10 -y
conda activate dra
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt \
  -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1.0/index.html
```

For another CUDA version, choose matching [PyTorch](https://pytorch.org/get-started/previous-versions/) and [MMCV](https://mmcv.readthedocs.io/en/latest/get_started/installation.html) builds with compiled operators. The SAM implementation is included in [segment-anything-main/](segment-anything-main/).

## Model downloads

Download [OpenAI CLIP ViT-L/14](https://github.com/openai/CLIP), its tokenizer vocabulary and [SAM ViT-B](https://github.com/facebookresearch/segment-anything#model-checkpoints). The tokenizer file is required at import time. Use the following commands in `DRA/code/`.

```bash
mkdir -p weights
curl -fL --retry 3 -o weights/ViT-L-14.pt \
  https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt
curl -fL --retry 3 -o weights/sam_vit_b_01ec64.pth \
  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
curl -fL --retry 3 -o ovss/clip/bpe_simple_vocab_16e6.txt.gz \
  https://raw.githubusercontent.com/openai/CLIP/main/clip/bpe_simple_vocab_16e6.txt.gz
sha256sum -c <<'SHA256'
b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836  weights/ViT-L-14.pt
ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912  weights/sam_vit_b_01ec64.pth
924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a  ovss/clip/bpe_simple_vocab_16e6.txt.gz
SHA256
```

For runs that include `frost`, also fetch the six [imagecorruptions textures](https://github.com/bethgelab/imagecorruptions/tree/master/imagecorruptions/frost).

```bash
mkdir -p utils/imagecorruptions/frost
for file in frost1.png frost2.png frost3.png frost4.jpg frost5.jpg frost6.jpg; do
  curl -fL --retry 3 -o "utils/imagecorruptions/frost/$file" \
    "https://raw.githubusercontent.com/bethgelab/imagecorruptions/master/imagecorruptions/frost/$file"
done
```

## Evaluation

[Prepare the validation data](../data/README.md) for the desired setting. Each launcher runs one trial at seed 0. The table lists the conditions enabled by default.

| Setting | Launcher relative to `bash/` | Conditions |
| --- | --- | --- |
| VOC20 | [v20/mlmp_new.sh](bash/v20/mlmp_new.sh) | Clean + 15 corruptions |
| VOC21 | [v21/mlmp_new.sh](bash/v21/mlmp_new.sh) | Clean + 4 corruptions |
| Context59 | [p59/mlmp_new.sh](bash/p59/mlmp_new.sh) | Clean + 15 corruptions |
| Context60 | [p60/mlmp_new.sh](bash/p60/mlmp_new.sh) | Clean + 15 corruptions |
| Cityscapes | [cityspcapes/mlmp_new.bash](bash/cityspcapes/mlmp_new.bash) | Clean |
| COCO-Object | [coco_obj/mlmp_new.sh](bash/coco_obj/mlmp_new.sh) | Clean |
| COCO-Stuff | [coco_stuff/mlmp_new.sh](bash/coco_stuff/mlmp_new.sh) | Clean |

Run one command at a time on an available GPU. The Cityscapes launcher keeps the original directory spelling `cityspcapes`.

```bash
GPU_ID=0 bash bash/cityspcapes/mlmp_new.bash
GPU_ID=0 bash bash/v20/mlmp_new.sh --corruptions_list original
GPU_ID=0 SAVE_DIR=.save/v21-default bash bash/v21/mlmp_new.sh
```

`GPU_ID` defaults to 0 and `PYTHON_BIN` defaults to `python`. Each launcher forwards extra options to [main.py](main.py). Results, arguments and the command line appear under `.save/<dataset>/<configuration>/` in `results.txt`, `configurations.txt` and `cmd.sh`. Choose a distinct `SAVE_DIR` for runs that should be kept separately.

The four default VOC21 corruptions are Gaussian noise, defocus blur, snow and contrast. To run all 15 corruptions at severity 5 on VOC21 or Cityscapes, append the list below to the corresponding launch command. Add `original` to the list to include clean images.

```bash
GPU_ID=0 SAVE_DIR=.save/v21-c15 bash bash/v21/mlmp_new.sh \
  --corruptions_list gaussian_noise shot_noise impulse_noise defocus_blur \
  glass_blur motion_blur zoom_blur snow frost fog brightness contrast \
  elastic_transform pixelate jpeg_compression
```

## Adaptation settings

[The shared launcher](bash/_run_mlmp.sh) scales both area thresholds and the token cap by the input area relative to 224 × 224. [The adaptation module](adapt/mlmp.py) combines cache and coarse predictions when the cache is populated. Otherwise, it uses the coarse prediction alone.

| Parameter | Cityscapes | Other settings |
| --- | ---: | ---: |
| Input size | 1120 × 560 | 224 × 224 |
| Minimum prompt mask area | 625 | 50 |
| Minimum cache mask area | 4375 | 350 |
| Token cap per mask | 3200 | 256 |
| Sampling stride | 3 | 5 |
| Cache / coarse weights | 0.99 / 0.01 | 0.6 / 0.4 |

The cap applies after sampling. A mask covering the entire 80 × 40 Cityscapes feature grid yields 1,067 tokens at stride 3. The launchers use GRPO for the text residual. VOC21 enables FP32 residuals by default and accepts `TEXT_RESIDUE_FP32=0` or `TEXT_RESIDUE_OBJECTIVE=reliability_ce`.

## License and acknowledgements

- [MLMP](https://github.com/dosowiechi/MLMP) provides the adaptation baseline and evaluation framework. See the [MIT license](LICENCE).
- [NACLIP](https://github.com/sinahmr/NACLIP) provides the segmentation backbone, based on [OpenAI CLIP](https://github.com/openai/CLIP). See the [NACLIP license](ovss/LICENSE) and [CLIP license](ovss/clip/LICENSE).
- [Segment Anything](https://github.com/facebookresearch/segment-anything) provides the mask generator. See its [Apache 2.0 license](segment-anything-main/LICENSE).
- [imagecorruptions](https://github.com/bethgelab/imagecorruptions) provides the corruption functions. See its [Apache 2.0 license](utils/imagecorruptions/LICENSE).

[Prepare datasets](../data/README.md) · [Back to DRA](../README.md)
