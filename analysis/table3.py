"""Table 3 (MovieLens-1M part) + Table 2 (SASRec row) + Table 4. Usage: python analysis/table3.py [runs]"""
import sys
from common import *  # noqa

out_dir = sys.argv[1] if len(sys.argv) > 1 else 'runs'
rows = [
    ('Popularity', 'popularity', 'Unsampled / baseline'),
    ('MF-BPR', 'mf-bpr', 'Baseline'),
    ('SASRec-Softmax', 'softmax_full', 'Unsampled'),
    ('SASRec', 'gbce-k1-t0.0', 'Sampled (1 neg, BCE)'),
    ('gSASRec', 'gbce-k256-t0.75', 'Sampled (256 neg, gBCE, t=0.75)'),
]
lines = ['| Model | Setting | Recall@1 | Recall@10 | NDCG@10 | NDCG@10 95% CI (bootstrap) | train min (to best / total) | paper R@1 / R@10 / NDCG@10 / min |',
         '|---|---|---|---|---|---|---|---|']
ranks_by_model = {}
for model, key, setting in rows:
    name = f'ml1m-{key}-s1'
    res = load_result(out_dir, name)
    pr = PAPER_TABLE3[model]
    paper = f'{pr[0]:.3f} / {pr[1]:.3f} / {pr[2]:.3f} / {pr[3]}'
    if res is None:
        lines.append(f'| {model} | {setting} | n/a | n/a | n/a | | | {paper} |')
        continue
    t = res['test']
    ranks = load_ranks(out_dir, name)
    ranks_by_model[model] = ranks
    lo, hi = bootstrap_ci(ranks, 'ndcg@10')
    if 'train_s' in res:
        minutes = f"{res['train_s_to_best'] / 60:.1f} / {res['train_s'] / 60:.1f}"
    else:
        minutes = f"{res.get('wall_s', 0) / 60:.1f}"
    lines.append(f"| {model} | {setting} | {t['recall@1']:.4f} | {t['recall@10']:.4f} | {t['ndcg@10']:.4f} | "
                 f"[{lo:.4f}, {hi:.4f}] | {minutes} | {paper} |")
lines.append('| BERT4Rec | not reproduced (decision: SASRec-family only) | | | | | | 0.058 / 0.294 / 0.161 / 86 |')
print('### Table 3 (ML-1M)\n')
print('\n'.join(lines))

print('\n### Significance of differences (paired t-test over the 6040 test users, NDCG@10)\n')
base = ranks_by_model.get('SASRec')
for model in ['SASRec-Softmax', 'gSASRec']:
    if base is not None and model in ranks_by_model:
        print(f'- {model} vs SASRec: p = {paired_pvalue(ranks_by_model[model], base):.2e}')
if 'gSASRec' in ranks_by_model and 'SASRec-Softmax' in ranks_by_model:
    print(f"- gSASRec vs SASRec-Softmax: p = {paired_pvalue(ranks_by_model['gSASRec'], ranks_by_model['SASRec-Softmax']):.2e}")

sas, soft = load_result(out_dir, 'ml1m-gbce-k1-t0.0-s1'), load_result(out_dir, 'ml1m-softmax_full-s1')
if sas and soft:
    a, b = sas['test']['ndcg@10'], soft['test']['ndcg@10']
    print(f'\n### Table 2 (SASRec row, NDCG@10)\n\n1 negative + BCE: {a:.4f} -> no sampling + Softmax: {b:.4f} ({(b / a - 1) * 100:+.1f}%); paper: 0.131 -> 0.169 (+29.0%)')

print('\n### Table 4 (ML-1M, comparison with literature; values of other models are quoted from the paper)\n')
g = load_result(out_dir, 'ml1m-gbce-k256-t0.75-s1')
print('| Model | Recall@10 | NDCG@10 |\n|---|---|---|\n| DuoRec | 0.294 | 0.168 |\n| ALBERT4Rec | 0.300 | 0.165 |\n| CBiT | 0.301 | 0.169 |')
print(f"| gSASRec (paper) | 0.300 | 0.176 |\n| gSASRec (this reproduction) | {g['test']['recall@10']:.3f} | {g['test']['ndcg@10']:.3f} |" if g else '| gSASRec (this reproduction) | n/a | n/a |')
