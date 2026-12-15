"""学习每个类别的文本残差，并对更新后的类别原型做中心化和归一化。"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextResidue(nn.Module):
    def __init__(self, clip_weights):
        super().__init__()
        # 保留原始半精度初始化。启用 FP32 的入口在构造后统一转换精度。
        self.residual = nn.Parameter(torch.zeros_like(clip_weights, dtype=torch.float16))

    def forward(self, x):
        weights = x.clone() + self.residual
        mean_proto = weights.mean(dim=0, keepdim=True)
        return F.normalize(weights - mean_proto, dim=1)
