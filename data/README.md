# Dataset preparation

Run the commands from `DRA/code/` after [installing the dependencies](../code/README.md#installation). Prepare only the validation data for the setting you want to evaluate. The launchers look under `DRA/code/data/`. You can use symlinks to existing folders. Follow each provider’s access and usage terms.

| Setting | Validation images | Directory under `code/data/` |
| --- | ---: | --- |
| [VOC20 / VOC21](#pascal-voc-2012) | 1,449 | `VOC2012/` |
| [Context59 / Context60](#pascal-context) | 5,104 | `VOC2010/` |
| [Cityscapes](#cityscapes) | 500 | `cityscapes/` |
| [COCO-Object](#coco-object-and-coco-stuff) | 5,000 | `coco_object/` |
| [COCO-Stuff](#coco-object-and-coco-stuff) | 5,000 | `coco_stuff164k/` |

## Prepared validation data

| Evaluation setting | Prepared resources |
| --- | --- |
| PASCAL-Context (P59 / P60) | Google Drive link pending |
| Cityscapes | Google Drive link pending |

The original Stanford PASCAL-Context `trainval.tar.gz` annotations differ from the masks used for these experiments. The [PASCAL-Context converter](#pascal-context) reproduces the evaluation masks from a separate source. For [Cityscapes](#cityscapes), use the prepared labels for an exact match.

## PASCAL VOC 2012

Download [VOCtrainval_11-May-2012.tar](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar) from [PASCAL VOC](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/) or use the [archive mirror](https://pjreddie.com/media/files/VOCtrainval_11-May-2012.tar). Extract the `VOC2012` directory from the archive.

```bash
mkdir -p data
tar -xf VOCtrainval_11-May-2012.tar -C data --strip-components=1 VOCdevkit/VOC2012
```

Both settings read `JPEGImages/`, `SegmentationClass/` and `ImageSets/Segmentation/val.txt`. VOC20 excludes background and VOC21 includes it.

## PASCAL-Context

Get the [VOC 2010 images](http://host.robots.ox.ac.uk/pascal/VOC/voc2010/VOCtrainval_03-May-2010.tar) and the [validation masks](https://hangzh.s3.amazonaws.com/encoding/data/pcontext/val.pth) distributed by [PyTorch-Encoding](https://github.com/zhanghang1989/PyTorch-Encoding/blob/master/scripts/prepare_pcontext.py) for [PASCAL-Context](https://cs.stanford.edu/~roozbeh/pascal-context/). If you already have the prepared masks and split, skip the conversion.

```bash
mkdir -p data
tar -xf VOCtrainval_03-May-2010.tar -C data --strip-components=1 VOCdevkit/VOC2010
curl -fL --retry 3 -o data/val.pth https://hangzh.s3.amazonaws.com/encoding/data/pcontext/val.pth
python tools/prepare_context.py data/val.pth
```

[The converter](../code/tools/prepare_context.py) verifies the SHA-256 checksum before loading `val.pth`, which contains segmentation masks. It writes 5,104 PNGs and a sorted validation split. The split and every mask were checked against the evaluation data. Context59 excludes background and Context60 includes it.

```text
data/VOC2010/
├── JPEGImages/
├── SegmentationClassContext/
└── ImageSets/SegmentationContext/val.txt
```

## Cityscapes

Sign in to the [Cityscapes download portal](https://www.cityscapes-dataset.com/downloads/) for the validation images in `leftImg8bit_trainvaltest.zip`.

The masks regenerated from the official polygons using `cityscapesscripts` 2.3.0 differed at some pixels from the validation masks used in our experiments. The [prepared data entry](#prepared-validation-data) is reserved for the matching version. Keep the city subdirectories in both paths.

```text
data/cityscapes/
├── leftImg8bit/val/<city>/*_leftImg8bit.png
└── gtFine/val/<city>/*_gtFine_labelTrainIds.png
```

## COCO-Object and COCO-Stuff

Both settings use the same [COCO 2017 validation images](http://images.cocodataset.org/zips/val2017.zip) and [COCO-Stuff pixel maps](https://calvin.inf.ed.ac.uk/wp-content/uploads/data/cocostuffdataset/stuffthingmaps_trainval2017.zip). Choose the **stuff+thing PNG** archive on the [COCO-Stuff download page](https://github.com/nightrome/cocostuff#downloads). The converter reads pixel maps directly. No instance JSON is needed.

```bash
mkdir -p data/coco_stuff164k/{images,annotations} data/coco_object/images
unzip val2017.zip -d data/coco_stuff164k/images
unzip stuffthingmaps_trainval2017.zip 'val2017/*.png' -d data/coco_stuff164k/annotations
ln -s ../../coco_stuff164k/images/val2017 data/coco_object/images/val2017
python tools/prepare_coco.py
```

[The converter](../code/tools/prepare_coco.py) preserves the raw masks and generates two sets of validation labels. Each set was checked pixel by pixel against all 5,000 evaluation masks.

| Setting | Generated suffix | Label IDs |
| --- | --- | --- |
| COCO-Stuff | `_labelTrainIds.png` | 0–170, ignore 255 |
| COCO-Object | `_instanceTrainIds.png` | 1–80, background 0 |

Each dataset directory contains `images/val2017/` and `annotations/val2017/`. The symlink shares the images between both settings.

## Evaluation protocol

All seven settings support clean evaluation. For the corruption benchmark on VOC20, VOC21, Context59, Context60 and Cityscapes, the loader applies [ImageNet-C](https://arxiv.org/abs/1903.12261) corruptions at severity 5 on the fly and keeps the labels unchanged. See the [launcher defaults and full corruption list](../code/README.md#evaluation).

[Model downloads](../code/README.md#model-downloads) · [Back to DRA](../README.md)
