"""把 COCO-Stuff 的原始验证集标注转换成两个评估入口使用的像素标签。"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


def convert(root: Path):
    # 原始掩码使用从零开始的类别编号，跳过未使用的编号后共有 171 类。
    unused = {11, 25, 28, 29, 44, 65, 67, 68, 70, 82, 90}
    labels = [i for i in range(182) if i not in unused]
    stuff = np.full(256, 255, dtype=np.uint8)
    stuff[labels] = np.arange(len(labels))
    # 物体类别从 1 开始，非物体和未标注区域在物体评估中均为背景。
    objects = np.zeros(256, dtype=np.uint8)
    objects[labels[:80]] = np.arange(1, 81)

    source = root / 'coco_stuff164k' / 'annotations' / 'val2017'
    target = root / 'coco_object' / 'annotations' / 'val2017'
    # 只读取以图像编号命名的原始文件，重复运行时跳过已转换的掩码。
    masks = sorted(p for p in source.glob('*.png') if p.stem.isdecimal())
    if not masks:
        raise FileNotFoundError(f'未找到原始 COCO-Stuff 标注，请检查 {source}')
    target.mkdir(parents=True, exist_ok=True)
    for path in tqdm(masks):
        with Image.open(path) as image:
            mask = np.array(image)
        if mask.ndim != 2 or mask.dtype != np.uint8:
            raise ValueError(f'需要单通道的 8 位类别索引图，请检查 {path}')
        Image.fromarray(stuff[mask]).save(source / f'{path.stem}_labelTrainIds.png')
        Image.fromarray(objects[mask]).save(target / f'{path.stem}_instanceTrainIds.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, nargs='?', default=Path('data'))
    convert(parser.parse_args().root)
