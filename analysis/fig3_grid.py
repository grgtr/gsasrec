"""Fig. 3: NDCG@10 of gSASRec for #negatives x t, stars = significant improvement over SASRec (Bonferroni)."""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *  # noqa

out_dir = sys.argv[1] if len(sys.argv) > 1 else 'runs'
Path(out_dir, 'figures').mkdir(parents=True, exist_ok=True)
base_ranks = load_ranks(out_dir, run_name('gbce', 1, 0.0))
base_ndcg = per_user(base_ranks, 'ndcg@10').mean() if base_ranks is not None else None
grid = np.full((len(NEGS), len(TS)), np.nan)
star = np.zeros_like(grid, dtype=bool)
n_cmp = len(NEGS) * len(TS) - 1
for i, k in enumerate(NEGS):
    for j, t in enumerate(TS):
        res = load_result(out_dir, run_name('gbce', k, t))
        if res is None:
            continue
        grid[i, j] = res['test']['ndcg@10']
        if (k, t) != (1, 0.0) and base_ranks is not None:
            p = min(1.0, paired_pvalue(load_ranks(out_dir, run_name('gbce', k, t)), base_ranks) * n_cmp)
            star[i, j] = p < 0.05 and grid[i, j] > base_ndcg

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, data, title in [(axes[0], grid, 'This reproduction (seed 1)'), (axes[1], PAPER_FIG3, 'Paper (Fig. 3)')]:
    im = ax.imshow(data, cmap='magma', vmin=0.12, vmax=0.18, aspect='auto')
    ax.set_xticks(range(len(TS)), [str(t) for t in TS])
    ax.set_yticks(range(len(NEGS)), [str(k) for k in NEGS])
    ax.set_xlabel('t'); ax.set_ylabel('Number of negatives'); ax.set_title(title)
    for i in range(len(NEGS)):
        for j in range(len(TS)):
            v = data[i, j]
            if not np.isnan(v):
                s = f'{v:.3f}' + ('*' if (ax is axes[0] and star[i, j]) else '')
                ax.text(j, i, s, ha='center', va='center', color='white' if v < 0.155 else 'black', fontsize=9)
fig.colorbar(im, ax=axes, label='NDCG@10')
fig.savefig(Path(out_dir, 'figures', 'fig3_grid.png'), dpi=150, bbox_inches='tight')
print('saved fig3_grid.png; * = significant improvement over SASRec (paired t-test, Bonferroni, p<0.05)')
print('reproduced grid (rows: negatives, columns: t):\n', np.round(grid, 4))
