"""Run-to-run noise: configurations repeated with seed 2 (run_grid.py --groups extra --seed 2). Usage: python analysis/seeds.py runs"""
import sys
from common import *  # noqa

out_dir = sys.argv[1] if len(sys.argv) > 1 else 'runs'
cfgs = [('SASRec (1 neg, BCE)', 'gbce-k1-t0.0'), ('gSASRec k=1 t=0.25', 'gbce-k1-t0.25'), ('gSASRec k=1 t=0.5', 'gbce-k1-t0.5'),
        ('gSASRec k=1 t=0.75', 'gbce-k1-t0.75'), ('gSASRec k=1 t=1.0', 'gbce-k1-t1.0'), ('SASRec-Softmax', 'softmax_full'),
        ('gSASRec (256 neg, t=0.75)', 'gbce-k256-t0.75')]
print('| config | NDCG@10 seed 1 | NDCG@10 seed 2 | mean | |diff| | R@1 s1 / s2 | R@10 s1 / s2 | best epoch s1 / s2 |')
print('|---|---|---|---|---|---|---|---|')
for label, key in cfgs:
    a, b = load_result(out_dir, f'ml1m-{key}-s1'), load_result(out_dir, f'ml1m-{key}-s2')
    if a is None or b is None:
        continue
    x, y = a['test'], b['test']
    print(f"| {label} | {x['ndcg@10']:.4f} | {y['ndcg@10']:.4f} | {(x['ndcg@10'] + y['ndcg@10']) / 2:.4f} | {abs(x['ndcg@10'] - y['ndcg@10']):.4f} | "
          f"{x['recall@1']:.4f} / {y['recall@1']:.4f} | {x['recall@10']:.4f} / {y['recall@10']:.4f} | {a['best_epoch']} / {b['best_epoch']} |")
