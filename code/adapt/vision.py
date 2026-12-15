"""CLIP text prompts, visual LayerNorm adaptation and spatial tokens."""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from ovss import load_ovss
from utils.misc import load_prompts_from_yaml, print_clip_parameters, print_optimizer_parameters


def softmax_entropy(logits, dim=-3):
    return -(logits.softmax(dim) * logits.log_softmax(dim)).sum(dim)


@torch.no_grad()
def encode_prompts(model, tokenize, classes, prompt_dir, device):
    templates = load_prompts_from_yaml(prompt_dir) if prompt_dir else ['a photo of a {}']
    features = []
    for name in classes:
        texts = tokenize([template.format(name) for template in templates]).to(device)
        embeddings = model.encode_text(texts)
        embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        # Keep individual prompts for adaptation and the normalized mean for inference.
        average = embeddings.mean(dim=0)
        average = average / average.norm()
        features.append(torch.cat([embeddings, average[None]], dim=0))
    return torch.stack(features, dim=1).to(device).squeeze()


class VisionAdapter:
    """Reset visual parameters between batches while the online cache persists."""

    def __init__(self, ovss_type, backbone, device, lr, outputs, steps, alpha_cls, classes, prompt_dir):
        self.model, tokenize = load_ovss(ovss_type, backbone, device=device)
        self.outputs = outputs
        self.steps = steps
        self.alpha_cls = alpha_cls
        self.model.transformer.requires_grad_(False)
        self.model.ln_final.requires_grad_(False)
        self.model.token_embedding.requires_grad_(False)
        self.model.visual.requires_grad_(False)
        params = []
        for module in self.model.visual.modules():
            if isinstance(module, nn.LayerNorm):
                module.requires_grad_(True)
                params.extend(module.parameters())
        self.optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
        print_clip_parameters(self.model)
        print_optimizer_parameters(self.optimizer, self.model)
        self.model_state = copy.deepcopy(self.model.state_dict())
        self.optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        self.text = encode_prompts(self.model, tokenize, classes, prompt_dir, device)

    def reset(self):
        self.model.load_state_dict(self.model_state, strict=True)
        self.optimizer.load_state_dict(self.optimizer_state)

    def adapt(self, inputs):
        losses = []
        for _ in range(self.steps):
            logits, _, _, cls_logits = self.model(
                inputs, self.text[:-1], True, interpolate=False, vision_outputs=self.outputs,
                return_vanilla_cls=True, vision_out_type='mean'
            )
            loss = softmax_entropy(logits).mean() + self.alpha_cls * softmax_entropy(cls_logits, dim=2).mean()
            losses.append(loss.item())
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()
        return losses

    def predict(self, inputs, save_weights=False):
        logits, _, _ = self.model(
            inputs, self.text[-1], True, vision_outputs=self.outputs, interpolate=True,
            vision_out_type='adaptive_weighted_mean', save_weights=save_weights
        )
        return logits[0]

    def spatial_features(self, image, shape):
        """Recover the ViT patch grid at the resized input resolution."""
        device = self.text.device
        mean = torch.tensor([122.7709, 116.7460, 104.0937], device=device).view(1, 3, 1, 1)
        std = torch.tensor([68.5005, 66.6322, 70.3232], device=device).view(1, 3, 1, 1)
        rgb = torch.from_numpy(image).permute(2, 0, 1)[None].float().to(device)
        rgb = F.interpolate(rgb, size=shape, mode='bilinear', align_corners=False)
        features = self.model.encode_image((rgb - mean) / std, output_layers=(-1,), out_type='mean')
        tokens = features[:, 1:, :]
        projection = getattr(self.model.visual, 'proj', None)
        if projection is not None and projection.shape[0] == tokens.shape[-1]:
            tokens = tokens @ projection

        patch_size = self.model.visual.patch_size
        height, width = shape[0] // patch_size, shape[1] // patch_size
        if height * width != tokens.shape[1]:
            height = width = int(tokens.shape[1] ** 0.5)
        return tokens.reshape(height, width, -1)
