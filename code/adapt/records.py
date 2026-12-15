"""Write mask decisions and text-update diagnostics in the original CSV format."""

import csv
from pathlib import Path


MASK_FIELDS = ('img_idx', 'class_idx', 'class_name', 'score', 'entropy', 'area', 'ratio', 'action')
GRPO_FIELDS = (
    'img_idx', 'epoch', 'num_items', 'reward_mean', 'reward_std',
    'advantage_std', 'pg_loss', 'kl_loss', 'total_loss', 'ratio_mean',
    'ratio_std', 'clip_frac', 'grad_norm', 'residual_norm', 'chosen_prob_delta',
    'core_purity_mean', 'core_entropy_quality_mean', 'core_cover_mean', 'core_token_mean',
)


def _append(path, rows):
    with path.open('a', newline='') as stream:
        csv.writer(stream).writerows(rows)


class ExperimentLog:
    def __init__(self, save_dir, mask_file, grpo_file):
        directory = Path(save_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self.mask_path = directory / mask_file
        self.grpo_path = directory / grpo_file if grpo_file else None
        for path, fields in ((self.mask_path, MASK_FIELDS), (self.grpo_path, GRPO_FIELDS)):
            if path and not path.exists():
                _append(path, [fields])

    def mask(self, index, cls_idx, name, score, entropy, area, pixels, action):
        ratio = area / (pixels + 1e-6)
        _append(self.mask_path, [[index, cls_idx, name, f'{score:.4f}', f'{entropy:.4f}',
                                  area, f'{ratio:.6f}', action]])

    def grpo(self, rows):
        if self.grpo_path and rows:
            _append(self.grpo_path, [
                [row[key] for key in GRPO_FIELDS[:3]] + [f'{row[key]:.6f}' for key in GRPO_FIELDS[3:]]
                for row in rows
            ])
