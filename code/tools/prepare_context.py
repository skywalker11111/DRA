"""从 PyTorch-Encoding 的 PASCAL-Context 验证集标注生成 P59 和 P60 共用的掩码与索引。"""

import argparse
import hashlib
from pathlib import Path

import torch
from tqdm import tqdm


def convert(source: Path, root: Path):
    # 标注包含序列化的 PIL 图像，只允许读取与指定发布版本完全一致的文件。
    digest = hashlib.sha256()
    with source.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
        if digest.hexdigest() != '69fca914a66f8261c0d051f571f9be1e32a43bf2762d59923047db7de7f81781':
            raise ValueError('标注校验失败，请重新下载 PyTorch-Encoding 的 val.pth')
        stream.seek(0)
        masks = torch.load(stream, map_location='cpu', weights_only=False)

    output = root / 'SegmentationClassContext'
    split = root / 'ImageSets' / 'SegmentationContext'
    output.mkdir(parents=True, exist_ok=True)
    split.mkdir(parents=True, exist_ok=True)
    names = []
    for image_id in tqdm(sorted(masks)):
        # 图片文件名在四位年份和六位序号之间带有下划线。
        year, number = divmod(image_id, 1_000_000)
        name = f'{year}_{number:06d}'
        masks[image_id].save(output / f'{name}.png')
        names.append(name)
    (split / 'val.txt').write_text('\n'.join(names) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('root', type=Path, nargs='?', default=Path('data/VOC2010'))
    convert(**vars(parser.parse_args()))
