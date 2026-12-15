"""Load the NACLIP vision encoder and CLIP tokenizer."""

from . import clip


def load_ovss(ovss_type, ovss_backbone, device='cpu'):
    if ovss_type != 'naclip':
        raise ValueError(f'Unsupported segmentation model: {ovss_type}')
    model, _ = clip.load(ovss_backbone, device)
    model.visual.set_params('reduced', 'naclip', 5.0)
    return model, clip.tokenize
