import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from losses import (bce_loss, full_softmax_loss, gbce_beta, gbce_loss, ssm_loss, transform_positive_logits)  # noqa: E402


def make_logits(b=4, s=7, k=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(b, s, 1 + k, generator=g) * 2
    mask = (torch.rand(b, s, generator=g) > 0.3).float()
    mask[0, 0] = 1
    return logits, mask


def test_beta_matches_paper_special_cases():
    num_items, k = 3416, 256
    alpha = k / (num_items - 1)
    assert gbce_beta(k, num_items, 0.0) == pytest.approx(1.0)      # t=0 -> regular BCE
    assert gbce_beta(k, num_items, 1.0) == pytest.approx(alpha)    # t=1 -> fully calibrated


def test_gbce_with_beta_one_equals_bce():
    logits, mask = make_logits()
    assert gbce_loss(logits, mask, 1.0).float() == pytest.approx(bce_loss(logits, mask).item(), abs=1e-5)


def test_gbce_transform_equals_direct_formula():
    """Theorem 5.2: gBCE with sigma^beta(s+) == BCE on gamma(s+)."""
    logits, mask = make_logits(seed=1)
    beta = 0.3
    pos = logits[..., 0].double()
    neg = logits[..., 1:].double()
    direct = -(beta * F.logsigmoid(pos) + F.logsigmoid(-neg).sum(-1)) / (1 + neg.size(-1))
    expected = (direct * mask).sum() / mask.sum()
    assert gbce_loss(logits, mask, beta).item() == pytest.approx(expected.item(), rel=1e-6)


def test_transform_is_identity_for_beta_one():
    x = torch.linspace(-8, 8, 33)
    assert torch.allclose(transform_positive_logits(x, 1.0).float(), x, atol=1e-5)


def test_ssm_equals_cross_entropy_over_concatenation():
    logits, mask = make_logits(seed=2)
    expected = -(torch.log_softmax(logits, -1)[..., 0] * mask).sum() / mask.sum()
    assert ssm_loss(logits, mask).item() == pytest.approx(expected.item(), rel=1e-6)


def test_full_softmax_matches_manual():
    torch.manual_seed(0)
    b, s, e, n = 3, 5, 8, 11
    hidden = torch.randn(b, s, e)
    weight = torch.randn(n + 2, e)            # rows 0 and n+1 are special items
    labels = torch.randint(1, n + 1, (b, s))
    mask = torch.ones(b, s)
    mask[0, :2] = 0
    scores = hidden @ weight[1:n + 1].T
    expected = (-(torch.log_softmax(scores, -1).gather(-1, (labels - 1)[..., None]).squeeze(-1)) * mask).sum() / mask.sum()
    assert full_softmax_loss(hidden, weight, labels, mask, n).item() == pytest.approx(expected.item(), rel=1e-5)


def test_ranks_and_metrics():
    from eval_utils import metrics_from_ranks, ranks_of_targets
    import numpy as np
    scores = torch.tensor([[0.1, 0.9, 0.5, 0.3], [0.1, 0.9, 0.5, float('-inf')]])
    targets = torch.tensor([2, 3])    # second target is filtered out -> miss
    ranks = ranks_of_targets(scores, targets).numpy()
    assert ranks[0] == 1 and ranks[1] == 4
    m = metrics_from_ranks(np.array([0, 1, 9, 10, 100]))
    assert m['recall@1'] == pytest.approx(1 / 5)
    assert m['recall@10'] == pytest.approx(3 / 5)
    assert m['ndcg@10'] == pytest.approx((1 + 1 / math.log2(3) + 1 / math.log2(11)) / 5)


def test_sampled_logits_equal_per_item_dot_products():
    from training import sampled_logits
    torch.manual_seed(0)
    b, s, e, n, k = 3, 6, 16, 20, 7
    hidden = torch.randn(b, s, e, requires_grad=True)
    weight = torch.randn(n + 2, e, requires_grad=True)
    ids = torch.randint(1, n + 1, (b, s, 1 + k))
    fast = sampled_logits(hidden, weight, ids)
    slow = torch.einsum('bse,bsne->bsn', hidden, F.embedding(ids, weight))
    assert torch.allclose(fast, slow, atol=1e-5)
    g_fast = torch.autograd.grad(fast.pow(2).sum(), [hidden, weight])
    g_slow = torch.autograd.grad(slow.pow(2).sum(), [hidden, weight])
    for a, c in zip(g_fast, g_slow):
        assert torch.allclose(a, c, atol=1e-4)
