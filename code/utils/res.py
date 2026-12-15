"""Learn class-specific text residuals and normalize the centered prototypes."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextResidue(nn.Module):
    def __init__(self, clip_weights):
        super().__init__()
        # Initialize in FP16. The VOC21 launcher converts the module to FP32.
        self.residual = nn.Parameter(torch.zeros_like(clip_weights, dtype=torch.float16))

    def forward(self, x):
        weights = x.clone() + self.residual
        mean_proto = weights.mean(dim=0, keepdim=True)
        return F.normalize(weights - mean_proto, dim=1)
