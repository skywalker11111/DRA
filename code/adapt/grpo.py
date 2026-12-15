"""Compute mask rewards and adapt a per-image text residual with GRPO."""

import numpy as np
import torch
import torch.nn.functional as F


TEMPERATURE = 10.0
CLIP_RATIO = 0.2
EPOCHS = 3
KL_WEIGHT = 0.01


def _rewards(regions, confirmed, prior, num_classes):
    device = regions[0].feature.device

    def values(field):
        return torch.tensor([getattr(r, field) for r in regions], device=device, dtype=torch.float32)

    actions = torch.tensor([r.cls_idx for r in regions], dtype=torch.long, device=device)
    scores = values('score').clamp(0.0, 1.0)
    purity = values('purity').clamp(0.0, 1.0)
    cover = values('cover').clamp(0.0, 1.0)
    scale = float(np.log(max(num_classes, 2)))
    quality = 1.0 - (values('entropy') / scale).clamp(0.0, 1.0)

    # After warm-up, include the prior even when this image has a single class.
    co_scores = torch.zeros_like(scores)
    co_weight = 0.2 if prior is not None else 0.0
    if prior is not None and len(confirmed) > 1:
        indices = torch.tensor(confirmed, dtype=torch.long, device=device)
        for i, region in enumerate(regions):
            others = indices[indices != region.cls_idx]
            co_scores[i] = prior[others, region.cls_idx].mean()

    judge = (0.7 * scores + 0.2 * purity + co_weight * co_scores
             + 0.1 * quality + 0.2 * cover) / (0.7 + 0.2 + co_weight + 0.1 + 0.2)

    # Cap the target at level four, then break ties using the continuous score.
    levels = torch.zeros_like(judge, dtype=torch.long)
    for threshold in (0.20, 0.35, 0.50, 0.65, 0.80):
        levels += judge >= threshold
    target = min(4, max(1, int(levels.max().item())))
    span = judge.max() - judge.min()
    if span.item() > 1e-6:
        normalized = (judge - judge.min()) / (span + 1e-6)
    else:
        normalized = judge.clamp(0.0, 1.0)
    rewards = (levels >= target).float() + 0.05 * normalized
    return rewards, actions, quality


def _chosen(values, actions):
    return values.gather(1, actions[:, None]).squeeze(1)


@torch.enable_grad()
def update_text(residue, base_text, old_text, regions, confirmed, prior, image_idx):
    """Return calibrated prototypes and per-epoch statistics for a valid group."""
    if len(regions) < 2:
        return None, []
    rewards, actions, quality = _rewards(regions, confirmed, prior, len(base_text))
    mean_reward = rewards.mean()
    reward_std = rewards.std(unbiased=False)
    if reward_std.item() < 1e-4:
        return None, []
    advantages = (rewards - mean_reward) / (reward_std + 1e-6)

    base_text = base_text.float()
    features = F.normalize(torch.stack([r.feature for r in regions]).float(), dim=-1)
    old_text = F.normalize(old_text.detach().float(), dim=-1)
    old_logits = (features @ old_text.t()) * TEMPERATURE
    old_log_probs = _chosen(F.log_softmax(old_logits, dim=-1), actions)
    old_probs = F.softmax(old_logits, dim=-1)
    old_chosen = _chosen(old_probs, actions)
    log_reference = torch.log(old_probs.clamp(min=1e-8))

    # Only the residual is optimized. Each image starts with fresh AdamW state.
    optimizer = torch.optim.AdamW(residue.parameters(), lr=1e-4, eps=1e-8, weight_decay=0.0)
    rows = []
    for epoch in range(EPOCHS):
        text = F.normalize(residue(base_text).float(), dim=-1)
        logits = (features @ text.t()) * TEMPERATURE
        log_probs = F.log_softmax(logits, dim=-1)
        ratio = torch.exp(_chosen(log_probs, actions) - old_log_probs)
        clipped = ratio.clamp(1.0 - CLIP_RATIO, 1.0 + CLIP_RATIO)
        pg_loss = -torch.min(ratio * advantages, clipped * advantages).mean()
        kl_loss = (F.softmax(logits, dim=-1) * (log_probs - log_reference)).sum(dim=-1).mean()
        loss = pg_loss + KL_WEIGHT * kl_loss
        if not torch.isfinite(loss) or not loss.requires_grad:
            return None, []

        optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(residue.parameters(), max_norm=1.0)
        optimizer.step()

        with torch.no_grad():
            updated = F.normalize(residue(base_text).float(), dim=-1)
            probs = F.softmax((features @ updated.t()) * TEMPERATURE, dim=-1)
            delta = (_chosen(probs, actions) - old_chosen).mean()
            outside = (ratio < 1.0 - CLIP_RATIO) | (ratio > 1.0 + CLIP_RATIO)
            rows.append({
                'img_idx': image_idx,
                'epoch': epoch,
                'num_items': len(regions),
                'reward_mean': mean_reward.item(),
                'reward_std': reward_std.item(),
                'advantage_std': advantages.std(unbiased=False).item(),
                'pg_loss': pg_loss.item(),
                'kl_loss': kl_loss.item(),
                'total_loss': loss.item(),
                'ratio_mean': ratio.mean().item(),
                'ratio_std': ratio.std(unbiased=False).item(),
                'clip_frac': outside.float().mean().item(),
                'grad_norm': float(grad_norm),
                'residual_norm': residue.residual.float().norm().item(),
                'chosen_prob_delta': delta.item(),
                'core_purity_mean': float(np.mean([r.purity for r in regions])),
                'core_entropy_quality_mean': float(np.mean(quality.tolist())),
                'core_cover_mean': float(np.mean([r.cover for r in regions])),
                'core_token_mean': float(np.mean([r.tokens for r in regions])),
            })
    return updated, rows
