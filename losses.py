"""Training losses for SASRec-style models.

Sampled losses take `logits` of shape [B, S, 1 + k]: index 0 is the positive item, 1..k are uniformly sampled negatives.
`mask` has shape [B, S]: 1 for real (non-padding) positions.
All functions return a scalar: the mean loss over real positions.
"""
import torch
import torch.nn.functional as F


def gbce_beta(num_negatives: int, num_items: int, t: float) -> float:
    """beta = alpha * (t * (1 - 1/alpha) + 1/alpha), alpha = k / (|I| - 1)   (Eq. 27 of the paper)."""
    alpha = num_negatives / (num_items - 1)
    return alpha * (t * (1 - 1 / alpha) + 1 / alpha)


def transform_positive_logits(positive_logits: torch.Tensor, beta: float, eps: float = 1e-10) -> torch.Tensor:
    """gamma(s+) = log(1 / (sigma(s+)^-beta - 1))  (Eq. 25): gBCE(s+, s-) == BCE(gamma(s+), s-)  (Theorem 5.2).

    Same numerics as the reference implementation: float64 and clamping.
    """
    p = positive_logits.to(torch.float64)
    probs = torch.clamp(torch.sigmoid(p), eps, 1 - eps)
    probs_adjusted = torch.clamp(probs.pow(-beta), 1 + eps, torch.finfo(torch.float64).max)
    to_log = torch.clamp(torch.div(1.0, probs_adjusted - 1), eps, torch.finfo(torch.float64).max)
    return to_log.log()


def bce_loss(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Plain binary cross entropy: the positive is labelled 1, negatives 0; averaged over the 1 + k logits."""
    gt = torch.zeros_like(logits)
    gt[..., 0] = 1
    per_position = F.binary_cross_entropy_with_logits(logits, gt, reduction="none").mean(-1) * mask
    return per_position.sum() / mask.sum()


def gbce_loss(logits: torch.Tensor, mask: torch.Tensor, beta: float) -> torch.Tensor:
    """Generalised BCE. beta == 1 gives the regular BCE (up to the clamping eps)."""
    positive = transform_positive_logits(logits[..., :1], beta)
    negative = logits[..., 1:].to(torch.float64)
    transformed = torch.cat([positive, negative], dim=-1)
    gt = torch.zeros_like(transformed)
    gt[..., 0] = 1
    per_position = F.binary_cross_entropy_with_logits(transformed, gt, reduction="none").mean(-1) * mask
    return per_position.sum() / mask.sum()


def ssm_loss(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Sampled softmax with uniform negatives: softmax cross entropy over [positive, negatives] (Eq. 5-6)."""
    flat = logits.reshape(-1, logits.size(-1))
    target = torch.zeros(flat.size(0), dtype=torch.long, device=logits.device)
    per_position = F.cross_entropy(flat, target, reduction="none").view_as(mask) * mask
    return per_position.sum() / mask.sum()


def full_softmax_loss(hidden: torch.Tensor, output_embeddings: torch.Tensor, labels: torch.Tensor,
                      mask: torch.Tensor, num_items: int) -> torch.Tensor:
    """Softmax over the whole catalogue (no negative sampling): the SASRec-Softmax baseline.

    output_embeddings: weight of the output embedding table, row i is item i (row 0 and num_items+1 are special).
    labels: item ids in 1..num_items (values at masked positions are ignored).
    """
    logits = hidden @ output_embeddings[1:num_items + 1].T  # [B, S, num_items]
    target = (labels - 1).clamp(0, num_items - 1)
    per_position = F.cross_entropy(logits.reshape(-1, num_items), target.reshape(-1), reduction="none")
    per_position = per_position.view_as(mask) * mask
    return per_position.sum() / mask.sum()
