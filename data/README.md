# Dataset preparation

DRA uses seven evaluation settings across five datasets. Download the validation images and annotations from the providers below. Keep the dataset files outside this repository and follow each provider’s terms of use.

| Dataset | Setting | Files to obtain |
| --- | --- | --- |
| [PASCAL VOC](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/) | V20, V21 | VOC 2012 images, segmentation masks, and the segmentation validation split. |
| [PASCAL-Context](https://cs.stanford.edu/~roozbeh/pascal-context/) | P59, P60 | PASCAL VOC 2010 images and the corresponding PASCAL-Context annotations. |
| [Cityscapes](https://www.cityscapes-dataset.com/downloads/) | City | Sign in to download the left images and fine annotations for the validation split. |
| [COCO-Object](https://cocodataset.org/#download) | Object | COCO validation images and object instance annotations. |
| [COCO-Stuff](https://github.com/nightrome/cocostuff) | Stuff | COCO 2017 validation images and the matching COCO-Stuff pixel annotations. |

## Evaluation settings

- **V20 and P59** exclude the background class. **V21 and P60** include it.
- **Clean evaluation** uses the original validation images for all seven settings.
- **Corruption evaluation** covers V20, V21, P59, P60, and Cityscapes. Following [MLMP](https://github.com/dosowiechi/MLMP), each setting uses 15 [ImageNet-C](https://arxiv.org/abs/1903.12261) corruption types at severity 5. Apply corruptions to the images while keeping their segmentation labels unchanged.

See the [MMSegmentation dataset guide](https://github.com/open-mmlab/mmsegmentation/blob/main/docs/en/user_guides/2_dataset_prepare.md) for the expected directory layouts and annotation conversion steps.

[Back to DRA](../README.md)
