"""Training losses for SASRec-style models.

Sampled losses take `logits` of shape [B, S, 1 + k]: index 0 is the positive item, 1..k are uniformly sampled negatives.
`mask` has shape [B, S]: 1 for real (non-padding) positions.
All functions return a scalar: the mean loss over real positions.
"""
import math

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


# ----------------------------------------------------------------------------------------------------------------------
# Stage 2 (protocol v2). The functions above are the stage-1 reference implementations and are kept unchanged.
# ----------------------------------------------------------------------------------------------------------------------
def gbce_loss_pw(logits: torch.Tensor, mask: torch.Tensor, beta, neg_valid=None, neg_weight=None) -> torch.Tensor:
    """gBCE written directly as a BCE with the positive term multiplied by beta (the `pos_weight` form).

    -log sigma(gamma(s+)) = -beta * log sigma(s+)   (Theorem 5.2), so no logit transformation / float64 / clamping is needed:
        per position = [beta * softplus(-s+) + sum_j w_j * valid_j * softplus(s-_j)] / (1 + k).
    beta == 1 is the plain BCE of SASRec. `beta` may be a python float or a 0-dim tensor (needed for CUDA graphs and schedules).
    neg_valid: [B, S, k] 0/1, zeroes the negatives that coincide with the positive (accidental hits).
    neg_weight: [B, S, k] importance weights of the negatives (non-uniform samplers).
    """
    pos = logits[..., 0]
    neg = logits[..., 1:]
    neg_term = F.softplus(neg)
    if neg_valid is not None:
        neg_term = neg_term * neg_valid
    if neg_weight is not None:
        neg_term = neg_term * neg_weight
    per_position = (beta * F.softplus(-pos) + neg_term.sum(-1)) / (1 + neg.size(-1))
    return (per_position * mask).sum() / mask.sum()


def ssm_loss_v2(logits: torch.Tensor, mask: torch.Tensor, shift=0.0, neg_valid=None) -> torch.Tensor:
    """Sampled softmax with an optional logQ correction and accidental-hit masking.

    shift: added to the logits of the negatives. For uniform sampling the logQ correction of the negatives is
           +log(|I| / k) when k negatives are drawn uniformly with replacement from ALL |I| items and the accidental hits
           are masked (expected number of draws of an item: k / |I|; Rawat et al. 2019, Yi et al. 2019);
           shift = t * log(|I| / k) interpolates between the plain sampled softmax (t = 0, the baseline of the paper) and
           the corrected one (t = 1).
    neg_valid: [B, S, k] 0/1; negatives equal to the positive get -inf (exp = 0), i.e. leave the softmax.
    shift == 0 and neg_valid is None reproduces `ssm_loss`.
    """
    neg = logits[..., 1:] + shift
    if neg_valid is not None:
        neg = neg.masked_fill(neg_valid == 0, float('-inf'))
    z = torch.cat([logits[..., :1], neg], dim=-1)
    loss = torch.logsumexp(z, dim=-1) - logits[..., 0]
    return (loss * mask).sum() / mask.sum()


def logq_shift(num_items: int, num_negatives: int) -> float:
    """log(|I| / k): logQ correction for k uniform draws with replacement from the whole catalogue (hits are masked)."""
    return math.log(num_items / num_negatives)
