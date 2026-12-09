"""A2: does calibration explain NDCG once k is controlled?  Uses the stage-1 checkpoints (runs/models) and results (runs/results).

For every stage-1 model: calibration metrics on the test users (calib_utils) + NDCG@10 from the result file.
Calibration error  e = |log(P_paper@10 / precision@10)|  for sigmoid models (gBCE/BCE), the same with softmax mass for SSM / Softmax.
Reports Spearman correlation of NDCG@10 with e: pooled, and within each k (rank-correlation across t), and the partial
(within-k centred) correlation.  Usage: python analysis2/a2_old_checkpoints.py runs exp2
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calib_utils import calibration_metrics  # noqa: E402
from config import GSASRecExperimentConfig  # noqa: E402
from dataset_utils import get_num_items, load_eval  # noqa: E402
from losses import gbce_beta  # noqa: E402
from utils import build_model  # noqa: E402

runs = Path(sys.argv[1] if len(sys.argv) > 1 else 'runs')
out = Path(sys.argv[2] if len(sys.argv) > 2 else 'exp2')
(out / 'analysis').mkdir(parents=True, exist_ok=True)
(out / 'figures').mkdir(parents=True, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
N = get_num_items('ml1m')
test = load_eval('ml1m', 'test', 200).to(dev)

rows = []
for path in sorted((runs / 'results').glob('*.json')):
    res = json.load(open(path))
    ckpt = runs / 'models' / f"{res['name']}.pt"
    if not ckpt.exists() or 'config' not in res or res['config']['loss'] not in ('gbce', 'bce', 'ssm', 'softmax_full'):
        continue
    cfg = GSASRecExperimentConfig(**res['config'])
    model = build_model(cfg).to(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    k, t = cfg.negs_per_pos, cfg.gbce_t
    if cfg.loss in ('gbce', 'bce'):
        beta = gbce_beta(k, N, t) if cfg.loss == 'gbce' else 1.0
        c = calibration_metrics(model, test, dev, 'sigmoid', N, k, beta)
        err = abs(np.log(c['P_paper@10'] / c['prec@10']))
        err_p = abs(np.log(c['mean_p@10'] / c['prec@10']))
    else:
        beta = None
        c = calibration_metrics(model, test, dev, 'softmax', N)
        err = err_p = abs(np.log(c['mean_p@10'] / c['prec@10']))
    rows.append(dict(name=res['name'], loss=cfg.loss, k=k, t=t if cfg.loss == 'gbce' else (0.0 if cfg.loss == 'bce' else None), seed=cfg.seed,
                     ndcg=res['test']['ndcg@10'], beta=beta, err=err, err_raw=err_p, sum_p=c['sum_p'], nll_norm=c['nll_norm'],
                     prec10=c['prec@10'], p10=c['mean_p@10'], P_paper10=c.get('P_paper@10'), P_corr10=c.get('P_corr@10')))
    print(f"{res['name']:36s} ndcg {rows[-1]['ndcg']:.4f} sum_p {c['sum_p']:9.2f} err {err:.3f}", flush=True)

json.dump(rows, open(out / 'analysis' / 'a2_old_checkpoints.json', 'w'), indent=1)
sig = [r for r in rows if r['loss'] in ('gbce', 'bce') and r['seed'] == 1]
lines = ['## A2: calibration vs NDCG@10 on the stage-1 checkpoints (seed 1, sigmoid models)', '',
         f'{len(sig)} models. err = |log(P_paper@10 / precision@10)| (0 = calibrated in the sense of Theorem 5.1).', '',
         '| scope | n | Spearman(NDCG, -err) | p |', '|---|---|---|---|']
rho, p = spearmanr([r['ndcg'] for r in sig], [-r['err'] for r in sig])
lines.append(f'| pooled over k and t | {len(sig)} | {rho:.2f} | {p:.3f} |')
cent_n, cent_e = [], []
for k in sorted({r['k'] for r in sig}):
    g = [r for r in sig if r['k'] == k]
    if len(g) >= 4:
        rho_k, p_k = spearmanr([r['ndcg'] for r in g], [-r['err'] for r in g])
        lines.append(f'| k = {k} (across t) | {len(g)} | {rho_k:.2f} | {p_k:.3f} |')
    cent_n += [r['ndcg'] - np.mean([x['ndcg'] for x in g]) for r in g]
    cent_e += [-r['err'] + np.mean([x['err'] for x in g]) for r in g]
rho_c, p_c = spearmanr(cent_n, cent_e)
lines.append(f'| within-k centred (partial) | {len(cent_n)} | {rho_c:.2f} | {p_c:.3f} |')
lines += ['', '| name | k | t | NDCG@10 | sum p | err |', '|---|---|---|---|---|---|']
lines += [f"| {r['name']} | {r['k']} | {r['t']} | {r['ndcg']:.4f} | {r['sum_p']:.1f} | {r['err']:.2f} |" for r in sorted(sig, key=lambda r: (r['k'], r['t']))]
(out / 'analysis' / 'a2_old_checkpoints.md').write_text('\n'.join(lines))
print('\n'.join(lines[:12]))

plt.figure(figsize=(6, 4.5))
for k in sorted({r['k'] for r in sig}):
    g = [r for r in sig if r['k'] == k]
    plt.scatter([r['err'] for r in g], [r['ndcg'] for r in g], label=f'k={k}')
plt.xlabel('calibration error |log(P_paper@10 / precision@10)|'); plt.ylabel('test NDCG@10'); plt.legend(fontsize=8)
plt.title('A2 (stage-1 checkpoints, seed 1)')
plt.savefig(out / 'figures' / 'a2_calibration_vs_ndcg.png', dpi=150, bbox_inches='tight')
