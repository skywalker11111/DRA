"""Convert COCO-Stuff validation masks for the Stuff and Object evaluations."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


def convert(root: Path):
    # Skip unused pixel IDs to obtain 171 consecutive labels starting at zero.
    unused = {11, 25, 28, 29, 44, 65, 67, 68, 70, 82, 90}
    labels = [i for i in range(182) if i not in unused]
    stuff = np.full(256, 255, dtype=np.uint8)
    stuff[labels] = np.arange(len(labels))
    # Object IDs start at one. Treat stuff and unlabeled pixels as background.
    objects = np.zeros(256, dtype=np.uint8)
    objects[labels[:80]] = np.arange(1, 81)

    source = root / 'coco_stuff164k' / 'annotations' / 'val2017'
    target = root / 'coco_object' / 'annotations' / 'val2017'
    # Only raw masks have numeric stems. Skip generated labels on subsequent runs.
    masks = sorted(p for p in source.glob('*.png') if p.stem.isdecimal())
    if not masks:
        raise FileNotFoundError(f'No raw COCO-Stuff masks found in {source}')
    target.mkdir(parents=True, exist_ok=True)
    for path in tqdm(masks):
        with Image.open(path) as image:
            mask = np.array(image)
        if mask.ndim != 2 or mask.dtype != np.uint8:
            raise ValueError(f'Expected a single-channel 8-bit label map: {path}')
        Image.fromarray(stuff[mask]).save(source / f'{path.stem}_labelTrainIds.png')
        Image.fromarray(objects[mask]).save(target / f'{path.stem}_instanceTrainIds.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, nargs='?', default=Path('data'))
    convert(parser.parse_args().root)
