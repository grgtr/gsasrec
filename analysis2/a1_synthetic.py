"""A1: which fixed point does gBCE converge to?  Free logits for N items of ONE context with known next-item distribution P.

Three samplers of the negatives (k per positive):
  impl  - uniform with replacement over ALL items, label 0 even if the negative equals the positive (the reference code)
  mask  - same sampler, but negatives equal to the positive are dropped from the loss
  excl  - uniform over I \\ {positive} (the assumption of Theorem 5.1)
Predictions: impl -> sigma = beta P / (alpha' + beta P), alpha' = k/N;  mask, excl -> Eq. (10): beta P / (alpha (1-P) + beta P).
Uses the real loss `gbce_loss_pw`.  Usage: python analysis2/a1_synthetic.py [out_dir]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from losses import gbce_loss_pw  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else 'exp2')
(out / 'analysis').mkdir(parents=True, exist_ok=True)
(out / 'figures').mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
N, K = 200, 16
alpha, alpha_p = K / (N - 1), K / N
# a skewed next-item distribution: a few heavy items, a long tail
w = torch.tensor([0.30, 0.20, 0.12, 0.08, 0.05, 0.03] + [0.0] * (N - 6))
tail = torch.rand(N - 6) ** 4
w[6:] = tail / tail.sum() * 0.22
P = (w / w.sum()).to(dev)


def sample_negatives(pos, mode):
    M = pos.numel()
    if mode == 'excl':
        n = torch.randint(0, N - 1, (M, K), device=dev)
        return n + (n >= pos[:, None]).long()                  # uniform over the other N - 1 items
    return torch.randint(0, N, (M, K), device=dev)


def run(mode, beta, steps=4000, M=16384):
    s = torch.zeros(N, device=dev, requires_grad=True)
    opt = torch.optim.Adam([s], lr=0.03)
    acc, cnt = torch.zeros(N, device=dev), 0
    for step in range(steps):
        pos = torch.multinomial(P, M, replacement=True)
        neg = sample_negatives(pos, mode)
        logits = torch.cat([s[pos][:, None], s[neg]], dim=-1)[None]          # [1, M, 1 + K]
        valid = (neg != pos[:, None]).float()[None] if mode == 'mask' else None
        loss = gbce_loss_pw(logits, torch.ones(1, M, device=dev), beta, neg_valid=valid)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step >= steps - 1000:                                              # Polyak average of the last 1000 iterates
            acc += torch.sigmoid(s.detach())
            cnt += 1
    return (acc / cnt).cpu().numpy()


Pn = P.cpu().numpy()
rows = ['| beta | sampler | item | P | sigma (trained) | formula "impl" | formula Eq.(10) | trained / Eq.(10) | trained / impl |', '|---|---|---|---|---|---|---|---|---|']
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
summary = []
for ax, (beta, label) in zip(axes, [(alpha, 'beta = alpha (t = 1)'), (1.0, 'beta = 1 (BCE)')]):
    for mode, color in [('impl', 'tab:red'), ('mask', 'tab:green'), ('excl', 'tab:blue')]:
        sig = run(mode, beta)
        impl = beta * Pn / (alpha_p + beta * Pn)
        eq10 = beta * Pn / (alpha - alpha * Pn + beta * Pn)
        ax.loglog(Pn, sig, 'o', ms=3, color=color, label=f'trained, sampler "{mode}"')
        rel_impl = np.abs(sig / impl - 1)[:6].max()
        rel_eq10 = np.abs(sig / eq10 - 1)[:6].max()
        summary.append((beta, mode, rel_impl, rel_eq10))
        for i in range(6):
            rows.append(f'| {beta:.4f} | {mode} | {i} | {Pn[i]:.3f} | {sig[i]:.4f} | {impl[i]:.4f} | {eq10[i]:.4f} | {sig[i] / eq10[i]:.3f} | {sig[i] / impl[i]:.3f} |')
    order = np.argsort(Pn)
    ax.loglog(Pn[order], (beta * Pn / (alpha_p + beta * Pn))[order], '-', color='tab:red', lw=0.8, label='formula "impl"')
    ax.loglog(Pn[order], (beta * Pn / (alpha - alpha * Pn + beta * Pn))[order], '--', color='k', lw=0.8, label='Eq. (10)')
    ax.set_title(label); ax.set_xlabel('true P'); ax.set_ylabel('sigma(s)'); ax.legend(fontsize=7)
fig.suptitle(f'A1: fixed point of gBCE, N={N} items, k={K}')
fig.savefig(out / 'figures' / 'a1_synthetic.png', dpi=150, bbox_inches='tight')

text = ['## A1: fixed point of gBCE on synthetic data', '',
        f'N = {N} items, k = {K}, alpha = k/(N-1) = {alpha:.4f}, alpha\' = k/N = {alpha_p:.4f}. P of the 6 heaviest items: ' + ', '.join(f'{p:.2f}' for p in Pn[:6]),
        '', 'Max relative deviation of the trained sigma over the 6 heaviest items from each formula:', '',
        '| beta | sampler | vs formula "impl" | vs Eq. (10) |', '|---|---|---|---|']
text += [f'| {b:.4f} | {m} | {a:.3f} | {c:.3f} |' for b, m, a, c in summary]
text += ['', 'Details:', ''] + rows
(out / 'analysis' / 'a1_synthetic.md').write_text('\n'.join(text))
print('\n'.join(text[:14]))
