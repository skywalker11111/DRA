"""Prepare shared masks and validation IDs for Context59 and Context60 from PyTorch-Encoding."""

import argparse
import hashlib
from pathlib import Path

import torch
from tqdm import tqdm


def convert(source: Path, root: Path):
    # Verify the exact release before deserializing the PIL images.
    digest = hashlib.sha256()
    with source.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
        if digest.hexdigest() != '69fca914a66f8261c0d051f571f9be1e32a43bf2762d59923047db7de7f81781':
            raise ValueError('Checksum mismatch. Download val.pth from PyTorch-Encoding again.')
        stream.seek(0)
        masks = torch.load(stream, map_location='cpu', weights_only=False)

    output = root / 'SegmentationClassContext'
    split = root / 'ImageSets' / 'SegmentationContext'
    output.mkdir(parents=True, exist_ok=True)
    split.mkdir(parents=True, exist_ok=True)
    names = []
    for image_id in tqdm(sorted(masks)):
        # Separate the four-digit year and the six-digit image number with an underscore.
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
