import numpy as np

import torch

import mmcv
import mmengine.fileio as fileio
from mmseg.datasets import BaseSegDataset
from mmseg.registry import DATASETS

from mmcv.transforms import BaseTransform, TRANSFORMS
from mmcv.transforms import to_tensor


from utils.imagecorruptions import corrupt
from utils.imagecorruptions import get_corruption_names


@TRANSFORMS.register_module()
class SaveOriginalImage(BaseTransform):
    """
    Save the full image for SAM after any requested corruption.
    Run this transform before resizing or extracting patches.
    Convert three-channel images from BGR to RGB.
    """
    def __init__(self, key='img'):
        super().__init__()
        self.key = key

    def transform(self, results: dict) -> dict:
        if self.key in results:
            img = results[self.key]
            # Keep the array contiguous after reversing the channel order.
            if img.ndim == 3:
                img = np.ascontiguousarray(img[:, :, ::-1])
            else:
                img = np.ascontiguousarray(img)
            results['original_img'] = img
        return results


@TRANSFORMS.register_module()
class CorruptTransform(BaseTransform):
    """
    Apply one image corruption for robustness evaluation.
    Segmentation labels remain unchanged.
    """
    def __init__(self, corruption_name: str, corruption_severity: int = 5):
        super().__init__()
        self.corruption_name = corruption_name
        self.corruption_severity = corruption_severity

        if self.corruption_name not in get_corruption_names():
            raise ValueError(f"Unknown corruption {self.corruption_name}. Choose from {get_corruption_names()}.")

    def transform(self, results: dict) -> dict:
        """
        Args:
            results (dict): Sample containing an image and its index.
        Returns:
            dict: Sample with the corrupted image.

        The input image must be a NumPy array in BGR or RGB order.
        """
        img = results['img']
        img_index = results['sample_idx']

        # Preserve the caller's NumPy random state.
        rng_state = np.random.get_state()

        # Use the sample index to reproduce the corruption independently of loading order.
        np.random.seed(img_index)

        results['img'] = corrupt(img, severity=self.corruption_severity, corruption_name=self.corruption_name)

        np.random.set_state(rng_state)

        return results


@TRANSFORMS.register_module()
class ResizeAndPatchify(BaseTransform):
    """
    Resize the image and segmentation mask together,
    then extract aligned patches.

    Args:
        resize (tuple): Target image size.
        patch_size (tuple): Patch width and height.
        patch_stride (int): Pixel offset between adjacent patches.
        backend (str): Resizing backend. Defaults to OpenCV.
    """
    def __init__(self, resize: tuple = (560, 448), patch_size: tuple = (224, 224), patch_stride: int = 112, backend='cv2'):
        super().__init__()
        self.resize = resize
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.backend = backend

        if resize:
            num_patches = ((resize[0] - patch_size[0]) // patch_stride + 1) * ((resize[1] - patch_size[1]) // patch_stride + 1)
            print(f"Number of patches per image: {num_patches}")
        else:
            print("Using the original image as a single patch.")

    def transform(self, results: dict) -> dict:
        """
        Args:
            results (dict): Sample containing 'img' and 'gt_seg_map'.

        Returns:
            dict: Resized sample with image patches, label patches and grid metadata.

        Both the image and segmentation mask must be NumPy arrays.
        """
        img = results['img']
        gt_seg_map = results['gt_seg_map']  # Ground-truth mask
        h, w = img.shape[:2]

        if self.resize:
            # Match the target orientation to the source image.
            target_size = self.resize if w > h else self.resize[::-1]

            resized_img, w_scale, h_scale = mmcv.imresize(img,
                                                        target_size,
                                                        return_scale=True,
                                                        backend=self.backend)

            resized_seg_map = mmcv.imresize(gt_seg_map,
                                            target_size,
                                            interpolation='nearest',  # Preserve discrete class IDs.
                                            backend=self.backend)

            results['img'] = resized_img
            results['img_shape'] = resized_img.shape[:2]
            results['scale_factor'] = (w_scale, h_scale)
            results['gt_seg_map'] = resized_seg_map

            # Compute the number of complete patches along each axis.
            target_h, target_w = resized_img.shape[:2]
            num_patches_y = (target_h - self.patch_size[1]) // self.patch_stride + 1
            num_patches_x = (target_w - self.patch_size[0]) // self.patch_stride + 1

            # The image and mask share a patch grid but have different channel layouts.
            img_shape = (num_patches_y, num_patches_x, self.patch_size[1], self.patch_size[0], resized_img.shape[2])
            seg_map_shape = (num_patches_y, num_patches_x, self.patch_size[1], self.patch_size[0])

            img_strides = (
                resized_img.strides[0] * self.patch_stride,
                resized_img.strides[1] * self.patch_stride,
                resized_img.strides[0],
                resized_img.strides[1],
                resized_img.strides[2],
            )

            seg_map_strides = (
                resized_seg_map.strides[0] * self.patch_stride,
                resized_seg_map.strides[1] * self.patch_stride,
                resized_seg_map.strides[0],
                resized_seg_map.strides[1],
            )

            # Extract aligned image and label patches with strided views.
            img_patches = np.lib.stride_tricks.as_strided(resized_img, shape=img_shape, strides=img_strides)
            img_patches = img_patches.reshape(-1, self.patch_size[1], self.patch_size[0], resized_img.shape[2])

            gt_seg_map_patches = np.lib.stride_tricks.as_strided(resized_seg_map, shape=seg_map_shape, strides=seg_map_strides)
            gt_seg_map_patches = gt_seg_map_patches.reshape(-1, self.patch_size[1], self.patch_size[0])

            results['patches'] = img_patches.copy()  # Materialize contiguous patches.
            results['gt_seg_map_patches'] = gt_seg_map_patches.copy()
            results['num_patches'] = img_patches.shape[0]
            results['patch_shape'] = img_patches.shape[1:3]
            results['patch_grid_shape'] = (num_patches_y, num_patches_x)

        else:
            results['scale_factor'] = (1.0, 1.0)
            results['patches'] = img[None, ...]
            results['gt_seg_map_patches'] = gt_seg_map[None, ...]
            results['num_patches'] = 1
            results['patch_shape'] = img.shape[:2]
            results['patch_grid_shape'] = (1, 1)

        return results



@TRANSFORMS.register_module()
class ToTensorAndNormalize(BaseTransform):
    """
    Convert images, patches and segmentation labels to tensors.

    Use the same preprocessing for full images and patches.
    1. Move the channel dimension before the spatial dimensions.
    2. Convert BGR to RGB.
    3. Keep intensities on the 0-255 scale used by the CLIP statistics.
    4. Normalize each channel with the supplied mean and standard deviation.
    """

    def __init__(self, mean, std,
                 meta_keys=('img_path', 'seg_map_path', 'ori_shape',
                            'img_shape', 'patch_shape', 'scale_factor',
                            'patch_grid_shape')
                            ):

        self.mean = torch.tensor(mean).view(-1, 1, 1)
        self.std = torch.tensor(std).view(-1, 1, 1)
        self.meta_keys = meta_keys

    def transform(self, results: dict) -> dict:
        packed_results = dict()

        if 'img' in results:
            img = results['img']
            img = img.transpose(2, 0, 1)
            img = to_tensor(img).contiguous()
            # Convert BGR to RGB.
            if img.shape[0] == 3:
                img = img[[2, 1, 0], ...]

            # The CLIP mean and standard deviation use the 0-255 scale.
            img = (img - self.mean) / self.std
            packed_results['img'] = img

        if 'patches' in results:
            patches = results['patches']
            patches = patches.transpose(0, 3, 1, 2)
            patches = to_tensor(patches).contiguous()
            # Convert BGR to RGB for all patches.
            if patches.shape[1] == 3:
                patches = patches[:, [2, 1, 0], ...]

            # Broadcast channel statistics over the patch batch.
            patches = (patches - self.mean[None]) / self.std[None]
            packed_results['patches'] = patches

        if 'gt_seg_map' in results:
            gt_seg_map = results['gt_seg_map']
            if len(gt_seg_map.shape) == 2:
                gt_seg_map = to_tensor(gt_seg_map[None, ...].astype(np.int64)).contiguous()
                packed_results['gt_seg_map'] = gt_seg_map
            else:
                raise ValueError('Expected a 2D segmentation mask, got shape '
                                f'{gt_seg_map.shape}')

        if 'gt_seg_map_patches' in results:
            gt_seg_map_patches = results['gt_seg_map_patches']
            gt_seg_map_patches = to_tensor(gt_seg_map_patches[:, None].astype(np.int64)).contiguous()
            packed_results['gt_seg_map_patches'] = gt_seg_map_patches

        # Keep the full-resolution RGB image available to SAM.
        if 'original_img' in results:
            packed_results['original_img'] = results['original_img']

        img_meta = {}
        for key in self.meta_keys:
            if key in results:
                img_meta[key] = results[key]
        packed_results['meta'] = img_meta

        return packed_results
