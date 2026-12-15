import os
import yaml
import torch
import random
import subprocess
import shlex
import sys

import numpy as np
from datetime import datetime


def set_global_seeds(seed_value=42):
    """Seed Python, NumPy and PyTorch for reproducible evaluation."""
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def get_git_commit_hash():
    """Return the current Git commit hash when available."""
    try:
        commit_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).strip().decode('utf-8')
        return commit_hash
    except (OSError, subprocess.CalledProcessError):
        return "Unknown"

def save_configuration(args, config_file="configurations.txt", cmd_file="cmd.sh"):
    """
    Save the experiment arguments, commit hash and timestamp.
    Record the invocation in a separate shell script.
    """
    os.makedirs(args.save_dir, exist_ok=True)

    commit_hash = get_git_commit_hash()

    current_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Save a readable configuration alongside the metrics.
    config_filepath = os.path.join(args.save_dir, config_file)
    print("\nRun configuration +++++++++++++++++++++++++")
    print("----------------------------------------")

    with open(config_filepath, 'w') as config_f:
        config_f.write(f"date: {current_date}\n")
        print(f"       date: {current_date}")

        config_f.write(f"git_commit_hash: {commit_hash}\n")
        print(f"       git_commit_hash: {commit_hash}")

        for arg in vars(args):
            value = getattr(args, arg)
            config_f.write(f"{arg}: {value}\n")
            print(f"       {arg}: {value}")

    # Quote each argument so flags and paths containing spaces survive a rerun.
    cmd_filepath = os.path.join(args.save_dir, cmd_file)
    cmd = shlex.join(["python", "main.py", *sys.argv[1:]])
    with open(cmd_filepath, "w") as cmd_f:
        cmd_f.write(cmd + "\n")
    print("Saved the configuration and command.")
    print("----------------------------------------")


def load_prompts_from_yaml(file_path='prompts.yaml'):
    """Read the ordered prompt templates from YAML."""
    with open(file_path, 'r') as file:
        data = yaml.safe_load(file)
    return data['prompt_templates']


def print_clip_parameters(model):
    """
    Report the total and trainable parameter counts for each CLIP module
    and for the model as a whole.

    Args:
        model (torch.nn.Module): CLIP model to inspect.
    """
    modules = {
        "model.visual": model.visual,
        "model.transformer": model.transformer,
        "model.ln_final": model.ln_final,
        "model.token_embedding": model.token_embedding
    }

    print("\nModel parameters +++++++++++++++++++++++++")

    total_params = 0
    learnable_params = 0

    for name, module in modules.items():
        module_total = sum(p.numel() for p in module.parameters())
        module_learnable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        total_params += module_total
        learnable_params += module_learnable
        print(f"{name:25}: total = {module_total:,}, trainable = {module_learnable:,}")

    print("----------------------------------------")
    print(f"Total parameters     : {total_params:,}")
    print(f"Trainable parameters : {learnable_params:,}")
    print("----------------------------------------")


def print_optimizer_parameters(optimizer, model):
    """
    Count the parameters tracked by the optimizer
    and group them by CLIP module.

    Args:
        optimizer (torch.optim.Optimizer): Optimizer to inspect.
        model (torch.nn.Module): CLIP model that owns the parameters.
    """
    modules = {
        "model.visual": model.visual,
        "model.transformer": model.transformer,
        "model.ln_final": model.ln_final,
        "model.token_embedding": model.token_embedding
    }

    # Match parameter objects by identity across optimizer groups.
    optimizer_params = {id(p): p for group in optimizer.param_groups for p in group['params']}

    print("\nOptimizer parameters by module ++++++++++++++++++++++")
    total_optimizer_params = 0

    for name, module in modules.items():
        module_params = sum(
            p.numel() for p in module.parameters() if id(p) in optimizer_params
        )
        total_optimizer_params += module_params
        print(f"{name:25}: optimizer parameters = {module_params:,}")

    print("---------------------------------------------")
    print(f"Total optimizer parameters: {total_optimizer_params:,}")


def get_cls_idx(path):
    """
    Map each class name variant to its original class index.

    Args:
        path: Class extension file with one class per line.

    Returns:
        class_names: Flattened list of class name variants.
        class_indices: Original class index of each variant.
    """
    with open(path, 'r') as f:
        name_sets = f.readlines()
    num_cls = len(name_sets)

    class_names, class_indices = list(), list()
    for idx in range(num_cls):
        names_i = name_sets[idx].split(', ')
        class_names += names_i
        class_indices += [idx for _ in range(len(names_i))]
    class_names = [item.replace('\n', '') for item in class_names]
    return class_names, class_indices


def custom_collate(data):
    """
    Collate variable-size images and their fixed-size patches.

    Args:
        data: Samples from the dataset.

    Returns:
        A batch containing images, patches, labels and spatial metadata.
    """
    # Full images and labels can have different sizes, so keep them in lists.
    imgs_list = [item['img'] for item in data]
    gt_list = [item['gt_seg_map'] for item in data]

    # Concatenate fixed-size patches along the batch dimension.
    img_patches_list = [item['patches'] for item in data]
    gt_patches_list = [item['gt_seg_map_patches'] for item in data]

    img_patches_batch = torch.cat(img_patches_list, axis=0)
    gt_patches_batch = torch.cat(gt_patches_list, axis=0)

    # Keep the original images for SAM.
    original_imgs_list = [item.get('original_img', None) for item in data]

    # Preserve the layout needed to reconstruct each image.
    meta = {
        'img_path': [item['meta']['img_path'] for item in data],
        'seg_map_path': [item['meta']['seg_map_path'] for item in data],
        'ori_shape': [item['meta']['ori_shape'] for item in data],
        'img_shape': [item['meta']['img_shape'] for item in data],
        'patch_shape': [item['meta']['patch_shape'] for item in data],
        'scale_factor': [item['meta']['scale_factor'] for item in data],
        'patch_grid_shape': [item['meta']['patch_grid_shape'] for item in data],
    }

    return {
        'img': imgs_list,
        'gt': gt_list,
        'img_patches': img_patches_batch,
        'gt_patches': gt_patches_batch,
        'original_imgs': original_imgs_list,
        'meta': meta
    }


def aggregate_pred_patches(pred, patch_grid_shapes, img_shapes, patch_size=(224, 224), patch_stride=112):
    """
    Average overlapping class scores to reconstruct the prediction for each image.

    Args:
        pred (torch.Tensor): Patch scores of shape [N, C, patch_h, patch_w].
        patch_grid_shapes (list of tuple): Patch rows and columns for each image.
        img_shapes (list of tuple): Target height and width of each image.
        patch_size (tuple): Spatial dimensions of each patch.
        patch_stride (int): Pixel offset between neighboring patches.

    Returns:
        list of torch.Tensor: One score tensor of shape [C, H, W] per image.
    """
    batch_size = len(patch_grid_shapes)
    num_classes = pred.shape[1]
    reconstructed_preds = []

    patch_idx = 0  # Index into the concatenated patches for the entire batch

    for b in range(batch_size):
        num_patches_y, num_patches_x = patch_grid_shapes[b]
        img_height, img_width = img_shapes[b]

        # Accumulate class scores and count how often each pixel is covered.
        reconstructed_pred = torch.zeros((num_classes, img_height, img_width), device=pred.device)
        overlap_count = torch.zeros((1, img_height, img_width), device=pred.device)

        for i in range(num_patches_y):
            for j in range(num_patches_x):
                start_y = i * patch_stride
                start_x = j * patch_stride
                end_y = start_y + patch_size[0]
                end_x = start_x + patch_size[1]

                # Add overlapping predictions before averaging.
                reconstructed_pred[:, start_y:end_y, start_x:end_x] += pred[patch_idx]
                overlap_count[:, start_y:end_y, start_x:end_x] += 1
                patch_idx += 1

        # Divide each pixel by its overlap count.
        reconstructed_pred /= overlap_count
        reconstructed_preds.append(reconstructed_pred)

    return reconstructed_preds
