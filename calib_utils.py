"""Calibration diagnostics (stage 2): how far are the predicted "probabilities" of a model from the real hit rates?

For every test user the held-out item is predicted from the history; the already seen items are filtered from the
recommendation list (as in the evaluation protocol). Reported (means over users):
  sum_p        - sum of the predicted probabilities over the whole catalogue (1 for a calibrated next-item distribution)
  prec@K       - Precision@K = [target in top-K] / K
  mean_p@K     - mean predicted probability of the top-K items
  P_paper@K    - mean of the implied true probability  P = alpha*s / (beta*(1-s) + alpha*s)   (inverse of Theorem 5.1)
  P_corr@K     - mean of the implied true probability  P = alpha'*s / (beta*(1-s))             (optimum when negatives are
                 sampled uniformly WITH replacement and accidental hits are not masked, alpha' = k/|I|)
  nll_norm     - -log of the target probability after normalising the probabilities to sum 1 (comparable across models)
  nll_softmax  - -log softmax(scores)[target]
The ratio mean_p@K / prec@K (or P_*@K / prec@K) equals 1 for a calibrated model.
"""
from collections import defaultdict

import torch


@torch.no_grad()
def calibration_metrics(model, data, device, kind, num_items, num_negatives=None, beta=None, ks=(1, 10, 100), batch=512):
    """kind: 'sigmoid' (BCE-type models) or 'softmax'. beta: beta of the gBCE loss (1.0 for BCE), enables P_paper / P_corr."""
    assert kind in ('sigmoid', 'softmax')
    model.eval()
    sums = defaultdict(float)
    alpha = alpha_prime = None
    if num_negatives is not None:
        alpha, alpha_prime = num_negatives / (num_items - 1), num_negatives / num_items
    for start in range(0, len(data), batch):
        inputs = data.inputs[start:start + batch].to(device)
        rated = data.rated[start:start + batch].to(device)
        targets = data.targets[start:start + batch].to(device)
        scores = model.get_scores(inputs).float()                       # [B, num_items + 2], specials are -inf
        p = torch.softmax(scores, -1) if kind == 'softmax' else torch.sigmoid(scores)
        sums['sum_p'] += p.sum(-1).sum().item()
        target_p = p.gather(1, targets[:, None]).squeeze(1)
        sums['nll_norm'] += (-torch.log((target_p / p.sum(-1)).clamp_min(1e-30))).sum().item()
        sums['nll_softmax'] += (-torch.log_softmax(scores, -1).gather(1, targets[:, None]).squeeze(1)).sum().item()
        filtered = scores.clone()
        filtered.scatter_(1, rated, float('-inf'))
        rank = (filtered > filtered.gather(1, targets[:, None])).sum(1)
        top = filtered.topk(max(ks), dim=-1).indices
        p_top = p.gather(1, top)
        for k in ks:
            sums[f'prec@{k}'] += ((rank < k).float() / k).sum().item()
            sums[f'mean_p@{k}'] += p_top[:, :k].mean(-1).sum().item()
            if kind == 'sigmoid' and beta is not None and alpha is not None:
                s = p_top[:, :k].double().clamp(1e-12, 1 - 1e-9)
                sums[f'P_paper@{k}'] += (alpha * s / (beta * (1 - s) + alpha * s)).mean(-1).sum().item()
                sums[f'P_corr@{k}'] += (alpha_prime * s / (beta * (1 - s))).clamp(max=1.0).mean(-1).sum().item()
    n = len(data)
    return {key: value / n for key, value in sums.items()}
