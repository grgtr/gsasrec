"""Negative samplers (stage 2). All samplers are CUDA-graph safe: no host synchronisation, no data-dependent shapes.

Items are 1..num_items. `sample(shape)` returns (item ids, importance weights or None).
The importance weight of a negative j is 1 / (|I| * q_j): the weighted sum over samples is an unbiased estimate of the
sum over the catalogue that uniform sampling estimates, so the weighted loss targets the same optimum as the uniform one.
"""
import torch


class UniformSampler:
    """Uniform with replacement over 1..num_items (the sampler of the reference implementation)."""

    def __init__(self, num_items: int, device):
        self.num_items = num_items
        self.device = device

    def sample(self, shape):
        return torch.randint(1, self.num_items + 1, shape, device=self.device), None


class MixtureSampler:
    """q = (1 - mix) * uniform + mix * (count ** gamma / sum count ** gamma): a popularity-biased sampler that still
    puts mass on every item (so the importance weights are bounded by 1 / (1 - mix))."""

    def __init__(self, counts: torch.Tensor, mix: float, gamma: float, importance_weights: bool, device):
        n = counts.numel()
        pop = counts.double().clamp_min(1.0) ** gamma
        q = (1 - mix) / n + mix * pop / pop.sum()
        self.q = q.float().to(device)                                       # [num_items], index i <-> item i + 1
        self.cdf = torch.cumsum(q, 0).float().to(device)
        self.cdf[-1] = 1.0
        self.num_items = n
        self.weight_table = (1.0 / (n * self.q)) if importance_weights else None
        self.device = device

    def sample(self, shape):
        u = torch.rand(shape, device=self.device)
        idx = torch.searchsorted(self.cdf, u).clamp_(max=self.num_items - 1)   # inverse-CDF sampling
        weights = self.weight_table[idx] if self.weight_table is not None else None
        return idx + 1, weights


def item_counts(train: torch.Tensor, num_items: int) -> torch.Tensor:
    """Number of occurrences of every item (index i <-> item i + 1) in the training sequences."""
    flat = train.reshape(-1)
    flat = flat[(flat >= 1) & (flat <= num_items)]
    return torch.bincount(flat - 1, minlength=num_items)


def make_sampler(config, train: torch.Tensor, num_items: int, device):
    if config.sampler == 'uniform':
        return UniformSampler(num_items, device)
    if config.sampler == 'pop':
        return MixtureSampler(item_counts(train, num_items), config.pop_mix, config.pop_gamma, config.iw, device)
    raise ValueError(config.sampler)


def hard_negatives(all_logits: torch.Tensor, labels: torch.Tensor, m: int, pool: int, num_items: int) -> torch.Tensor:
    """m negatives per position drawn uniformly from the `pool` highest-scoring items of the CURRENT model
    (the positive excluded). all_logits: [B, S, num_items + 2] (index = item id); returns item ids [B, S, m]."""
    with torch.no_grad():
        scores = all_logits[..., 1:num_items + 1].detach().clone()
        scores.scatter_(-1, (labels - 1).clamp(0, num_items - 1).unsqueeze(-1), float('-inf'))
        top = scores.topk(pool, dim=-1).indices + 1                          # [B, S, pool] item ids
        pick = torch.randint(0, pool, labels.shape + (m,), device=labels.device)
        return top.gather(-1, pick)
