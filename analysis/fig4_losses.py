"""Fig. 4 (SASRec panels): Recall@1 and NDCG@10 vs #negatives for BCE, gBCE (t=1) and sampled softmax."""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *  # noqa

out_dir = sys.argv[1] if len(sys.argv) > 1 else 'runs'
Path(out_dir, 'figures').mkdir(parents=True, exist_ok=True)
series = {'BCE (gBCE t=0)': lambda k: run_name('gbce', k, 0.0), 'gBCE (t=1)': lambda k: run_name('gbce', k, 1.0),
          'SSM': lambda k: run_name('ssm', k)}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
table = ['| loss | metric | ' + ' | '.join(f'k={k}' for k in NEGS) + ' |', '|---|---|' + '---|' * len(NEGS)]
for ax, metric, label in [(axes[0], 'recall@1', 'Recall@1'), (axes[1], 'ndcg@10', 'NDCG@10')]:
    for lname, fn in series.items():
        vals = []
        for k in NEGS:
            res = load_result(out_dir, fn(k))
            vals.append(res['test'][metric] if res else np.nan)
        ax.plot(range(len(NEGS)), vals, marker='o', label=lname)
        table.append(f'| {lname} | {label} | ' + ' | '.join('n/a' if np.isnan(v) else f'{v:.4f}' for v in vals) + ' |')
    ax.set_xticks(range(len(NEGS)), [str(k) for k in NEGS]); ax.set_xlabel('Number of negatives'); ax.set_ylabel(label)
    ax.grid(alpha=0.3)
axes[0].legend()
fig.suptitle('SASRec on ML-1M: loss function vs number of negatives')
fig.savefig(Path(out_dir, 'figures', 'fig4_losses.png'), dpi=150, bbox_inches='tight')
print('\n'.join(table))
