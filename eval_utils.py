"""Evaluation: leave-one-out, ranking over the whole catalogue, already seen items are filtered.

The rank of the held-out item is computed for every user (0 = best), all metrics are derived from the ranks.
Recall@k = [rank < k], NDCG@k = [rank < k] / log2(rank + 2): identical to ir_measures with a single relevant item.
"""
import numpy as np
import torch

from dataset_utils import EvalData
from gsasrec import GSASRec


@torch.no_grad()
def compute_ranks(model: GSASRec, data: EvalData, batch_size: int, device, filter_rated: bool = True) -> np.ndarray:
    model.eval()
    ranks = []
    for start in range(0, len(data), batch_size):
        inputs = data.inputs[start:start + batch_size].to(device)
        rated = data.rated[start:start + batch_size].to(device)
        targets = data.targets[start:start + batch_size].to(device)
        scores = model.get_scores(inputs)
        if filter_rated:
            scores.scatter_(1, rated, float("-inf"))
        ranks.append(ranks_of_targets(scores, targets).cpu())
    return torch.cat(ranks).numpy()


def ranks_of_targets(scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """scores: [B, N] (-inf for items that cannot be recommended), targets: [B]. A filtered target is a miss."""
    target_scores = scores.gather(1, targets[:, None])
    ranks = (scores > target_scores).sum(1)
    ranks[torch.isinf(target_scores).squeeze(1)] = scores.size(1)
    return ranks


def metrics_from_ranks(ranks: np.ndarray, metrics=('ndcg@10', 'recall@1', 'recall@10')) -> dict:
    result = {}
    for name in metrics:
        kind, k = name.split('@')
        k = int(k)
        hit = ranks < k
        if kind == 'recall':
            result[name] = float(hit.mean())
        elif kind == 'ndcg':
            result[name] = float((hit / np.log2(ranks + 2)).mean())
        else:
            raise ValueError(f"unknown metric {name}")
    return result


def evaluate(model: GSASRec, data: EvalData, config, device) -> dict:
    ranks = compute_ranks(model, data, config.eval_batch_size, device, config.filter_rated)
    return metrics_from_ranks(ranks, config.metrics)
