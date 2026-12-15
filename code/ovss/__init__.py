"""加载 MLMP 使用的 NACLIP 视觉编码器和文本分词器。"""

from . import clip


def load_ovss(ovss_type, ovss_backbone, device='cpu'):
    if ovss_type != 'naclip':
        raise ValueError(f'不支持的分割模型：{ovss_type}')
    model, _ = clip.load(ovss_backbone, device)
    model.visual.set_params('reduced', 'naclip', 5.0)
    return model, clip.tokenize
