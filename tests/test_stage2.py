"""Tests of the stage-2 code: losses (A0), logQ-corrected sampled softmax, samplers, val_all, CUDA-graph step."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from losses import (bce_loss, gbce_beta, gbce_loss, gbce_loss_pw, logq_shift, ssm_loss, ssm_loss_v2)  # noqa: E402

HAS_CUDA = torch.cuda.is_available()


def make_logits(b=4, s=7, k=5, seed=0, scale=2.0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(b, s, 1 + k, generator=g) * scale
    mask = (torch.rand(b, s, generator=g) > 0.3).float()
    mask[0, 0] = 1
    return logits, mask


# ----------------------------------------------------------------------------------------------- A0: gBCE == pos-weighted BCE
@pytest.mark.parametrize("beta", [1.0, 0.75, 0.25, 0.1, 0.01, 0.0012])
def test_A0_pos_weight_form_equals_stage1_gbce(beta):
    logits, mask = make_logits(seed=3, scale=4.0)
    a = logits.clone().requires_grad_(True)
    b = logits.clone().requires_grad_(True)
    la = gbce_loss(a, mask, beta)                  # stage 1: gamma-transform, float64, clamping
    lb = gbce_loss_pw(b, mask, beta)               # stage 2: positive term weighted by beta
    assert lb.item() == pytest.approx(la.item(), rel=1e-6)
    la.backward()
    lb.backward()
    assert torch.allclose(a.grad, b.grad, rtol=1e-4, atol=1e-7)


def test_pos_weight_beta_one_is_bce():
    logits, mask = make_logits(seed=4)
    assert gbce_loss_pw(logits, mask, 1.0).item() == pytest.approx(bce_loss(logits, mask).item(), rel=1e-6)


def test_pos_weight_accepts_tensor_beta_and_masks():
    logits, mask = make_logits(seed=5)
    beta = torch.tensor(0.3)
    assert gbce_loss_pw(logits, mask, beta).item() == pytest.approx(gbce_loss_pw(logits, mask, 0.3).item(), rel=1e-6)
    valid = torch.ones(logits.shape[:-1] + (logits.size(-1) - 1,))
    valid[:, :, 1] = 0
    dropped = torch.cat([logits[..., :2], logits[..., 3:]], dim=-1)       # negative #2 removed, but k stays in the denominator
    full = gbce_loss_pw(logits, mask, 0.3, neg_valid=valid)
    manual = ((0.3 * F.softplus(-dropped[..., 0]) + F.softplus(dropped[..., 1:]).sum(-1)) / logits.size(-1) * mask).sum() / mask.sum()
    assert full.item() == pytest.approx(manual.item(), rel=1e-6)


def test_importance_weights_of_ones_change_nothing():
    logits, mask = make_logits(seed=6)
    w = torch.ones(logits.shape[:-1] + (logits.size(-1) - 1,))
    assert gbce_loss_pw(logits, mask, 0.5, neg_weight=w).item() == pytest.approx(gbce_loss_pw(logits, mask, 0.5).item(), rel=1e-6)


# ----------------------------------------------------------------------------------------------- sampled softmax variants
def test_ssm_v2_defaults_equal_stage1():
    logits, mask = make_logits(seed=7)
    assert ssm_loss_v2(logits, mask).item() == pytest.approx(ssm_loss(logits, mask).item(), rel=1e-6)


def test_ssm_v2_shift_is_added_to_negatives_only():
    logits, mask = make_logits(seed=8)
    shifted = logits.clone()
    shifted[..., 1:] += 2.5
    assert ssm_loss_v2(logits, mask, shift=2.5).item() == pytest.approx(ssm_loss(shifted, mask).item(), rel=1e-6)


def test_ssm_v2_mask_removes_negative_from_softmax():
    logits, mask = make_logits(seed=9)
    valid = torch.ones(logits.shape[:-1] + (logits.size(-1) - 1,))
    valid[..., 2] = 0
    reduced = torch.cat([logits[..., :3], logits[..., 4:]], dim=-1)
    assert ssm_loss_v2(logits, mask, neg_valid=valid).item() == pytest.approx(ssm_loss(reduced, mask).item(), rel=1e-6)
    assert torch.isfinite(ssm_loss_v2(logits, mask, neg_valid=torch.zeros_like(valid))).item()   # every negative masked


def test_logq_corrected_ssm_with_all_negatives_is_full_softmax():
    """k = |I| - 1 distinct negatives -> logQ shift is 0 and the sampled softmax is the full softmax."""
    n = 12
    scores = torch.randn(3, 5, n)
    labels = torch.randint(0, n, (3, 5))
    mask = torch.ones(3, 5)
    others = torch.stack([torch.cat([torch.arange(0, l), torch.arange(l + 1, n)]) for l in labels.reshape(-1)]).view(3, 5, n - 1)
    logits = torch.cat([scores.gather(-1, labels[..., None]), scores.gather(-1, others)], dim=-1)
    full = -(torch.log_softmax(scores, -1).gather(-1, labels[..., None]).squeeze(-1) * mask).sum() / mask.sum()
    assert ssm_loss_v2(logits, mask, shift=0.0).item() == pytest.approx(full.item(), rel=1e-5)


def test_logq_corrected_ssm_partition_function_is_unbiased():
    """exp(loss) of the corrected sampled softmax is an unbiased estimate of exp(full-softmax loss) = Z / exp(s+) when the k negatives
    are uniform draws with replacement from ALL items and the hits are masked: this pins down the shift log(|I|/k)."""
    torch.manual_seed(0)
    n, k, trials = 30, 6, 200000
    scores = torch.randn(n) * 1.5
    pos = 0
    neg = torch.randint(0, n, (trials, k))
    logits = torch.cat([scores[pos].expand(trials, 1), scores[neg]], dim=-1)[None]          # [1, trials, 1 + k]
    valid = (neg != pos).float()[None]
    per_row = [ssm_loss_v2(logits[:, i:i + 1], torch.ones(1, 1), shift=logq_shift(n, k), neg_valid=valid[:, i:i + 1])
               for i in range(2000)]
    # vectorised version over all trials (mean of exp(loss) needs the per-row losses, so call with a [1, trials] mask and sum)
    z_hat = (torch.exp(scores[neg] + logq_shift(n, k)) * valid[0]).sum(-1)                   # estimate of sum_{j != pos} exp(s_j)
    assert z_hat.mean().item() == pytest.approx(torch.exp(scores[1:]).sum().item(), rel=0.02)
    per_row_loss = torch.stack([x for x in per_row])
    assert torch.isfinite(per_row_loss).all()
    # the loss function itself: exp(loss) = (exp(s+) + z_hat) / exp(s+)
    row = ssm_loss_v2(logits[:, :1], torch.ones(1, 1), shift=logq_shift(n, k), neg_valid=valid[:, :1])
    expected = torch.log((torch.exp(scores[pos]) + z_hat[0]) / torch.exp(scores[pos]))
    assert row.item() == pytest.approx(expected.item(), rel=1e-5)


def test_logq_shift_value():
    assert logq_shift(3416, 4) == pytest.approx(torch.log(torch.tensor(3416 / 4)).item(), rel=1e-6)


# ----------------------------------------------------------------------------------------------- samplers
def test_mixture_sampler_frequencies_and_unbiased_weights():
    from samplers import MixtureSampler
    torch.manual_seed(0)
    counts = torch.tensor([1000, 100, 10, 1, 1, 1, 50, 500], dtype=torch.long)
    s = MixtureSampler(counts, mix=0.5, gamma=0.5, importance_weights=True, device='cpu')
    assert s.q.sum().item() == pytest.approx(1.0, abs=1e-5)
    ids, w = s.sample((400000,))
    freq = torch.bincount(ids - 1, minlength=8).float() / ids.numel()
    assert torch.allclose(freq, s.q, atol=3e-3)
    f = torch.arange(8).float()[ids - 1]
    assert (w * f).mean().item() == pytest.approx(torch.arange(8).float().mean().item(), rel=0.02)   # unbiased wrt uniform
    assert ids.min() >= 1 and ids.max() <= 8


def test_uniform_sampler_range():
    from samplers import UniformSampler
    ids, w = UniformSampler(10, 'cpu').sample((1000,))
    assert w is None and ids.min() >= 1 and ids.max() <= 10


def test_hard_negatives_exclude_positive_and_come_from_the_top_pool():
    from samplers import hard_negatives
    torch.manual_seed(0)
    n, b, s = 40, 3, 4
    all_logits = torch.randn(b, s, n + 2)
    labels = torch.randint(1, n + 1, (b, s))
    hard = hard_negatives(all_logits, labels, m=3, pool=5, num_items=n)
    assert hard.shape == (b, s, 3)
    assert (hard != labels.unsqueeze(-1)).all()
    scores = all_logits[..., 1:n + 1].clone()
    scores.scatter_(-1, (labels - 1).unsqueeze(-1), float('-inf'))
    top = scores.topk(5, dim=-1).indices + 1
    assert all(hard[i, j, m].item() in top[i, j].tolist() for i in range(b) for j in range(s) for m in range(3))


# ----------------------------------------------------------------------------------------------- data
def test_val_all_contains_official_validation_examples():
    from dataset_utils import load_eval, load_val_all
    val_all = load_val_all('ml1m', 200)
    official = load_eval('ml1m', 'val', 200)
    test = load_eval('ml1m', 'test', 200)
    assert len(val_all) == len(test) == 6040 and len(official) == 512
    # the target of val_all is the last item of the test input, the input is shorter by one item
    assert (val_all.rated.ne(0).sum(1) + 1 == test.rated.ne(0).sum(1)).all()
    keys = {(tuple(x.tolist()), int(t)) for x, t in zip(val_all.inputs, val_all.targets)}
    assert all((tuple(x.tolist()), int(t)) in keys for x, t in zip(official.inputs, official.targets))


# ----------------------------------------------------------------------------------------------- trainer
def _make_trainer(use_graph, loss='gbce', k=4, t=0.75, compile=False, **kw):
    from config import GSASRecExperimentConfig
    from dataset_utils import get_num_items, load_train
    from training2 import Trainer
    from utils import build_model
    import copy
    cfg = GSASRecExperimentConfig('ml1m', embedding_dim=32, num_heads=1, num_blocks=1, dropout_rate=0.0,
                                  negs_per_pos=k, gbce_t=t, loss=loss, use_graph=use_graph, compile=compile, **kw)
    torch.manual_seed(0)
    model = build_model(cfg).cuda()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    train = load_train('ml1m', 200).cuda()
    return Trainer(model, ema, cfg, train, get_num_items('ml1m'), 'cuda'), cfg


class FixedSampler:
    def __init__(self, neg):
        self.neg = neg

    def sample(self, shape):
        return self.neg, None


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("loss", ['gbce', 'bce', 'ssm'])
def test_stage2_loss_equals_stage1_on_the_same_batch(loss):
    """Defaults of protocol v2 reproduce the stage-1 loss and gradients for the same positives and negatives."""
    from training import sampled_logits
    tr, cfg = _make_trainer(False, loss=loss)
    n = tr.num_items
    positives = tr.train_ext[:16]
    labels = positives[:, 1:]
    neg = torch.randint(1, n + 1, labels.shape + (cfg.negs_per_pos,), device='cuda')
    tr.beta.fill_(tr.beta_value(0))
    loss2, _ = tr.forward_loss(positives, negatives=neg)
    g2 = torch.autograd.grad(loss2, tr.params, allow_unused=True)

    hidden, _ = tr.model(positives[:, :-1])
    mask = (positives[:, :-1] != n + 1).float()
    logits = sampled_logits(hidden, tr.model.get_output_embeddings().weight, torch.cat([labels.unsqueeze(-1), neg], -1))
    if loss == 'gbce':
        loss1 = gbce_loss(logits, mask, tr.beta_value(0))
    elif loss == 'bce':
        loss1 = bce_loss(logits, mask)
    else:
        loss1 = ssm_loss(logits, mask)
    g1 = torch.autograd.grad(loss1, tr.params, allow_unused=True)
    assert loss2.item() == pytest.approx(loss1.item(), rel=1e-5)
    for a, b in zip(g1, g2):
        if a is None or b is None:
            continue
        assert torch.allclose(a.float(), b.float(), rtol=1e-3, atol=1e-6)


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("loss", ['gbce', 'ssm'])
def test_cuda_graph_step_matches_eager_step(loss):
    """Acceptance criterion of the CUDA-graph speed-up: loss and gradients of one step equal the eager ones (to 1e-5)."""
    results = {}
    for use_graph in (False, True):
        tr, cfg = _make_trainer(use_graph, loss=loss)
        n = tr.num_items
        neg = torch.randint(1, n + 1, (tr.B, 200, cfg.negs_per_pos), generator=torch.Generator('cuda').manual_seed(1), device='cuda')
        tr.sampler = FixedSampler(neg)
        tr.beta.fill_(tr.beta_value(0))
        idx = torch.arange(tr.B, device='cuda')
        if use_graph:
            tr.capture()
            tr.static_idx.copy_(idx)
            tr.beta.fill_(tr.beta_value(0))
            tr.acc.zero_()
            tr.graph.replay()
        else:
            tr.static_idx.copy_(idx)
            tr.opt.zero_grad(set_to_none=True)
            tr._step()
        torch.cuda.synchronize()
        results[use_graph] = ([p.grad.clone() for p in tr.params], tr.acc.clone(), [p.detach().clone() for p in tr.params],
                              [p.detach().clone() for p in tr.ema_params])
    (g0, a0, w0, e0), (g1, a1, w1, e1) = results[False], results[True]
    assert torch.allclose(a0, a1, rtol=1e-5, atol=1e-6), (a0, a1)
    for x, y in zip(g0, g1):
        assert torch.allclose(x, y, rtol=1e-4, atol=1e-6)
    for x, y in zip(w0, w1):
        assert torch.allclose(x, y, atol=1e-6)          # Adam: first step moves every weight by ~lr
    for x, y in zip(e0, e1):
        assert torch.allclose(x, y, atol=1e-6)


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
def test_fast_attention_equals_reference_attention():
    """FastMultiHeadAttention == MultiHeadAttention on left-padded inputs (outputs and parameter/input gradients, dropout off)."""
    from gsasrec import GSASRec
    torch.manual_seed(0)
    n_items, seq = 50, 12
    ref = GSASRec(n_items, sequence_length=seq, embedding_dim=16, num_heads=2, num_blocks=2, dropout_rate=0.0).cuda()
    fast = GSASRec(n_items, sequence_length=seq, embedding_dim=16, num_heads=2, num_blocks=2, dropout_rate=0.0, fast_attention=True).cuda()
    fast.load_state_dict(ref.state_dict())
    x = torch.randint(1, n_items + 1, (6, seq), device='cuda')
    for i, pad in enumerate([0, 3, 7, 11, 5, 1]):           # left padding of different length (one row fully padded below)
        x[i, :pad] = n_items + 1
    x[5, :] = n_items + 1                                      # a completely empty row (padding of the last batch)
    out_ref, _ = ref(x)
    out_fast, _ = fast(x)
    assert torch.allclose(out_ref, out_fast, atol=1e-5), (out_ref - out_fast).abs().max()
    w = torch.randn_like(out_ref)
    g_ref = torch.autograd.grad((out_ref * w).sum(), list(ref.parameters()), allow_unused=True)
    g_fast = torch.autograd.grad((out_fast * w).sum(), list(fast.parameters()), allow_unused=True)
    for a, b in zip(g_ref, g_fast):
        if a is None:
            assert b is None
            continue
        assert torch.isfinite(b).all()
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-3)


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("loss", ['gbce', 'ssm'])
def test_compiled_graph_step_matches_eager_step(loss):
    """torch.compile + CUDA graph + fused Adam vs plain eager: same loss and gradients (fusion changes the summation order only)."""
    import os
    cc = Path(__file__).resolve().parents[1] / '.venv' / 'bin' / 'zigcc'
    if 'CC' not in os.environ and cc.exists():
        os.environ['CC'] = str(cc)
    results = {}
    for mode in ('eager', 'compiled'):
        tr, cfg = _make_trainer(mode == 'compiled', loss=loss, compile=(mode == 'compiled'), adam_fused=(mode == 'compiled'))
        n = tr.num_items
        neg = torch.randint(1, n + 1, (tr.B, 200, cfg.negs_per_pos), generator=torch.Generator('cuda').manual_seed(1), device='cuda')
        tr.sampler = FixedSampler(neg)
        tr.beta.fill_(tr.beta_value(0))
        tr.static_idx.copy_(torch.arange(tr.B, device='cuda'))
        if mode == 'compiled':
            tr.capture()
            tr.static_idx.copy_(torch.arange(tr.B, device='cuda'))
            tr.beta.fill_(tr.beta_value(0))
            tr.acc.zero_()
            tr.graph.replay()
        else:
            tr.opt.zero_grad(set_to_none=True)
            tr._step()
        torch.cuda.synchronize()
        results[mode] = ([p.grad.clone() for p in tr.params], tr.acc.clone(), [p.detach().clone() for p in tr.params])
    (g0, a0, w0), (g1, a1, w1) = results['eager'], results['compiled']
    assert torch.allclose(a0, a1, rtol=1e-4, atol=1e-5), (a0, a1)
    for x, y in zip(g0, g1):
        assert torch.allclose(x, y, rtol=2e-3, atol=2e-6)
    for x, y in zip(w0, w1):   # Adam's first step is ~lr * sign(g): parameters with ~0 gradient may differ by up to lr, the bulk must not
        assert (x - y).abs().mean() < 2e-5 and (x - y).abs().max() <= 2.5e-3


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
def test_D1_logit_offset_equals_bce_on_shifted_logits():
    tr0, _ = _make_trainer(False, loss='bce')
    tr1, cfg = _make_trainer(False, loss='bce', logit_offset_t=1.0)
    n = tr0.num_items
    positives = tr0.train_ext[:16]
    neg = torch.randint(1, n + 1, positives[:, 1:].shape + (cfg.negs_per_pos,), device='cuda')
    tr0.beta.fill_(1.0); tr1.beta.fill_(1.0)
    l1, _ = tr1.forward_loss(positives, negatives=neg)
    hidden, _ = tr0.model(positives[:, :-1])
    labels = positives[:, 1:]
    from training import sampled_logits
    logits = sampled_logits(hidden, tr0.model.get_output_embeddings().weight, torch.cat([labels.unsqueeze(-1), neg], -1))
    mask = (positives[:, :-1] != n + 1).float()
    assert l1.item() == pytest.approx(bce_loss(logits + logq_shift(n, cfg.negs_per_pos), mask).item(), rel=1e-5)
