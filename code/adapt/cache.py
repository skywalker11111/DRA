"""Online Gaussian mixture and cross-image class co-occurrence statistics."""

import torch
import torch.nn.functional as F


EPS = 1e-6


class CoOccurrence:
    """Only images with at least two confirmed classes contribute to the prior."""

    def __init__(self, num_classes, device):
        self.counts = torch.zeros(num_classes, num_classes, device=device)
        self.presence = torch.zeros(num_classes, device=device)
        self.matrix = torch.ones_like(self.counts) / max(num_classes, 1)
        self.matrix.fill_diagonal_(1.0)

    @property
    def prior(self):
        # Both the E-step and GRPO read the history before the current image.
        return self.matrix if self.presence.sum().item() > 50 else None

    def update(self, scores):
        if len(scores) < 2:
            return
        for j, weight in scores.items():
            self.presence[j] += weight
            for k, other in scores.items():
                if j != k:
                    self.counts[j, k] += (weight * other) ** 0.5
        self.matrix = self.counts / self.presence.clamp(min=EPS)[:, None]
        self.matrix.fill_diagonal_(1.0)


class LocalGMM:
    """Track class means, mixture weights and one shared variance per channel."""

    def __init__(self, stride, max_tokens, alpha):
        if stride < 1:
            raise ValueError('local_cache_sample_stride must be a positive integer')
        if max_tokens < 1:
            raise ValueError('freetta_max_tokens_per_mask must be a positive integer')
        self.stride = stride
        self.max_tokens = max_tokens
        self.alpha = alpha
        self.mu = None

    @torch.no_grad()
    def calibrate(self, text):
        prototypes = F.normalize(text, dim=-1).float()
        if self.mu is None:
            classes, channels = prototypes.shape
            self.mu = prototypes.clone()
            self.variance = prototypes.new_ones(channels)
            self.counts = prototypes.new_ones(classes)
            self.pi = self.counts / float(classes)
            self.n_eff = prototypes.new_tensor(float(classes))
        else:
            # Keep counts and variance when updating the means from text.
            self.mu = F.normalize(0.2 * self.mu + 0.8 * prototypes, dim=-1)

    @torch.no_grad()
    def logits(self, features, image_shape):
        if self.mu is None:
            return None
        height, width, channels = features.shape
        tokens = F.normalize(features, dim=-1).reshape(-1, channels).float()
        # The common diagonal covariance gives a linear discriminant.
        weights = self.mu / (self.variance[None, :] + EPS)
        bias = torch.log(self.pi + EPS) - 0.5 * (self.mu * weights).sum(dim=-1)
        scores = tokens @ weights.t() + bias[None, :]
        scores = scores.t().reshape(self.mu.shape[0], height, width)
        scores = (self.alpha * scores).to(features.dtype)
        return F.interpolate(scores[None], size=image_shape, mode='bilinear', align_corners=False)[0]

    def _responsibilities(self, tokens, confirmed, prior):
        distances = ((tokens[:, None, :] - self.mu[None, :, :]) ** 2
                     / (self.variance[None, None, :] + EPS)).sum(dim=-1)
        log_prior = torch.log(self.pi.clamp(min=EPS))
        if prior is not None and confirmed:
            indices = torch.tensor(confirmed, dtype=torch.long, device=tokens.device)
            conditional = prior[indices].mean(dim=0).clamp(min=EPS)
            log_prior = 0.8 * log_prior + 0.2 * torch.log(conditional)
        return torch.softmax(log_prior[None, :] - 0.5 * distances, dim=1)

    @torch.no_grad()
    def update(self, features, mask, entropy, text, confirmed, prior):
        """Sample low-entropy core tokens and perform one online EM update."""
        self.calibrate(text)
        order = torch.argsort(entropy[mask])
        order = order[::self.stride][:self.max_tokens]
        if not order.numel():
            return
        tokens = F.normalize(features[mask][order], dim=-1).float()
        responsibilities = self._responsibilities(tokens, confirmed, prior)
        added = responsibilities.sum(dim=0)
        total = added.sum()
        if total.item() < 1e-8:
            return

        counts = self.counts + added
        sums = self.counts[:, None] * self.mu + responsibilities.t() @ tokens
        self.mu = F.normalize(sums / counts.clamp(min=EPS)[:, None], dim=-1)
        self.counts = counts
        self.pi = (counts / (counts.sum() + EPS)).clamp(min=EPS)

        # All tokens have unit weight. Preserve the original two-moment estimator.
        size = tokens.new_tensor(tokens.shape[0])
        mean = tokens.sum(dim=0) / size
        second = (tokens * tokens).sum(dim=0) / size
        variance = (second - mean * mean).clamp(1e-4, 10.0)
        self.n_eff = self.n_eff + total
        mix = (total / (self.n_eff + EPS)).clamp(0.0, 1.0).item()
        self.variance = ((1.0 - mix) * self.variance + mix * variance).clamp(1e-4, 10.0)
