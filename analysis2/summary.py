"""Stage 2 summary: tables, paired differences with PREREG decision labels, figures.  Usage: python analysis2/summary.py [exp2_dir]

Writes <dir>/summary.md and figures to <dir>/figures/.  Reads <dir>/results/*.json, never modifies results.
Primary metric: test NDCG@10 of the EMA weights at the epoch chosen by the smoothed EMA validation on all users.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1] if len(sys.argv) > 1 else 'exp2')
(root / 'figures').mkdir(parents=True, exist_ok=True)

# matched baselines (PREREG): key -> baseline key
BASELINE = {
    'gbce_t0.75': 'bce', 'gbce_t1.0': 'bce', 'ssm': 'bce',
    'ssm_mask': 'ssm', 'gssm_t0.5': 'ssm', 'gssm_t1.0': 'ssm',
    'gbce_beta0.1': 'gbce_t0.75', 'gbce_beta0.03': 'gbce_t0.75', 'gbce_beta0.01': 'gbce_t0.75',
    'gbce_hard': 'gbce_t0.75', 'gbce_pop_iw': 'gbce_t0.75', 'gbce_pop': 'gbce_t0.75',
    'gbce_sched': 'gbce_t1.0', 'bce_offset': 'gbce_t1.0', 'gbce_t0.75_mask': 'gbce_t0.75', 'gbce_t1.0_mask': 'gbce_t1.0',
}
# secondary comparisons that PREREG also asks for
SECOND = {'gssm_t0.5': 'gbce_t0.75', 'gssm_t1.0': 'gbce_t0.75', 'ssm_mask': 'gbce_t0.75', 'gbce_beta0.1': 'gbce_t1.0',
          'gbce_beta0.03': 'gbce_t1.0', 'gbce_beta0.01': 'gbce_t1.0', 'gbce_t0.75': 'gbce_t1.0'}
GROUPS = {'baselines': ['bce', 'gbce_t0.75', 'gbce_t1.0', 'ssm'], 'B1 (gSSM)': ['ssm_mask', 'gssm_t0.5', 'gssm_t1.0'],
          'C0 (beta sweep)': ['gbce_beta0.1', 'gbce_beta0.03', 'gbce_beta0.01'], 'C1 (popularity)': ['gbce_pop_iw', 'gbce_pop'],
          'C2 (hard negatives)': ['gbce_hard'], 'C3 (t schedule)': ['gbce_sched'], 'B2 (hit mask)': ['gbce_t0.75_mask', 'gbce_t1.0_mask'], 'D1 (BCE logit offset)': ['bce_offset']}
THRESH_WIN, THRESH_EQ, THRESH_SCREEN = 0.007, 0.003, 0.005


def load():
    runs = {}
    for path in sorted((root / 'results').glob('*.json')):
        m = re.match(r'k(\d+)__(.+)__s(\d+)$', path.stem)
        if not m:
            continue
        r = json.load(open(path))
        k, key, seed = int(m.group(1)), m.group(2), int(m.group(3))
        runs[(k, key, seed)] = r
    return runs


def metric(r, which='primary'):
    return {'primary': r['test'], 'stage1': r['test_stage1_rule'], 'last_ema': r['test_last_ema'], 'last_raw': r['test_last_raw']}[which]['ndcg@10']


def decide(diffs):
    """PREREG decision rule for paired differences (list over seeds)."""
    d = np.array(diffs)
    if len(d) >= 3:
        if d.mean() >= THRESH_WIN and (d > 0).all():
            return 'IMPROVED'
        if d.mean() <= -THRESH_WIN and (d < 0).all():
            return 'WORSE'
        if abs(d.mean()) < THRESH_EQ and (np.abs(d) < THRESH_WIN).all():
            return 'equivalent'
        return 'undetermined'
    if len(d) == 2:
        return 'indicative+' if (d >= THRESH_SCREEN).all() else ('indicative-' if (d <= -THRESH_SCREEN).all() else 'n=2, open')
    return 'screen+' if d[0] >= THRESH_SCREEN else ('screen-' if d[0] <= -THRESH_SCREEN else 'n=1, open')


def main():
    runs = load()
    if not runs:
        print('no results yet')
        return
    ks = sorted({k for k, _, _ in runs})
    lines = ['# Stage 2: summary of results', '', f'{len(runs)} finished runs. Primary metric: test NDCG@10 (EMA weights, epoch chosen by smoothed EMA validation on all users).', '']

    # ---------------- table: config x seed
    for k in ks:
        lines += [f'## k = {k}: test NDCG@10 per seed', '',
                  '| config | seeds | s1 | s2 | s3 | mean | sd | Recall@1 (mean) | Recall@10 (mean) | stage-1 rule (mean) | last EMA (mean) | best epoch (mean) | epochs run (mean) | train min (mean) |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for gname, keys in GROUPS.items():
            for key in keys:
                rs = {s: runs[(k, key, s)] for s in (1, 2, 3, 4, 5) if (k, key, s) in runs}
                if not rs:
                    continue
                v = [metric(r) for r in rs.values()]
                cells = [f'{metric(rs[s]):.4f}' if s in rs else '' for s in (1, 2, 3)]
                lines.append(f"| {key} | {len(rs)} | {' | '.join(cells)} | {np.mean(v):.4f} | {np.std(v, ddof=1) if len(v) > 1 else float('nan'):.4f} | "
                             f"{np.mean([r['test']['recall@1'] for r in rs.values()]):.4f} | {np.mean([r['test']['recall@10'] for r in rs.values()]):.4f} | "
                             f"{np.mean([metric(r, 'stage1') for r in rs.values()]):.4f} | {np.mean([metric(r, 'last_ema') for r in rs.values()]):.4f} | "
                             f"{np.mean([r['best_epoch'] for r in rs.values()]):.0f} | {np.mean([r['epochs_run'] for r in rs.values()]):.0f} | {np.mean([r['train_s'] for r in rs.values()]) / 60:.1f} |")
        lines.append('')

    # ---------------- paired differences with decisions
    lines += ['## Paired differences vs the matched baseline (same k, same seed)', '',
              'Rule (PREREG): n>=3: IMPROVED if mean >= +0.007 and every seed > 0; WORSE symmetric; equivalent if |mean| < 0.003 and every |diff| < 0.007; '
              'n=2/n=1 are screening labels only.', '',
              '| k | config | vs | seeds | diffs per seed | mean diff | label |', '|---|---|---|---|---|---|---|']
    paired = []
    for k in ks:
        for key, base in list(BASELINE.items()) + [(a, b) for a, b in SECOND.items()]:
            seeds = [s for s in (1, 2, 3, 4, 5) if (k, key, s) in runs and (k, base, s) in runs]
            if not seeds:
                continue
            diffs = [metric(runs[(k, key, s)]) - metric(runs[(k, base, s)]) for s in seeds]
            label = decide(diffs)
            paired.append((k, key, base, seeds, diffs, label))
            lines.append(f"| {k} | {key} | {base} | {','.join(map(str, seeds))} | {', '.join(f'{d:+.4f}' for d in diffs)} | {np.mean(diffs):+.4f} | {label} |")
    lines.append('')

    # ---------------- noise estimate from replicated configurations
    sds = [np.std([metric(runs[(k, key, s)]) for s in (1, 2, 3, 4, 5) if (k, key, s) in runs], ddof=1)
           for k in ks for key in {kk for (kk_, kk, _) in runs if kk_ == k}
           if sum((k, key, s) in runs for s in (1, 2, 3, 4, 5)) >= 2]
    if sds:
        lines += [f'Seed-to-seed sd of the primary metric, pooled over {len(sds)} replicated configurations: {np.sqrt(np.mean(np.square(sds))):.4f} (RMS), range {min(sds):.4f}-{max(sds):.4f}.', '']

    # ---------------- A3: selection rules (post hoc, test on the diagnostic grid)
    lines += ['## A3: selection rules (test NDCG@10 of the model chosen by each rule), mean over runs', '',
              '| rule | n runs | mean test NDCG@10 | mean regret vs best grid epoch (oracle) |', '|---|---|---|---|']
    rule_rows = defaultdict(list)
    oracle = []
    for r in runs.values():
        h = [e for e in r['history'] if 'test_ema_ndcg@10' in e]
        if not h:
            continue
        best_grid = max(max(e['test_ema_ndcg@10'], e['test_raw_ndcg@10']) for e in h)
        oracle.append(best_grid)
        rule_rows['stage-1 (raw, 512 users, every epoch)'].append(metric(r, 'stage1'))
        rule_rows['primary (EMA, smoothed val on all users)'].append(metric(r))
        rule_rows['last epoch, EMA weights'].append(metric(r, 'last_ema'))
        rule_rows['last epoch, raw weights'].append(metric(r, 'last_raw'))
        rule_rows['raw, val_all (grid of diag epochs)'].append(h[int(np.argmax([e['raw_all_ndcg@10'] for e in h]))]['test_raw_ndcg@10'])
        rule_rows['EMA, val_all (grid of diag epochs)'].append(h[int(np.argmax([e['ema_all_ndcg@10'] for e in h if 'ema_all_ndcg@10' in e] or [0]))]['test_ema_ndcg@10']
                                                                 if all('ema_all_ndcg@10' in e for e in h) else np.nan)
    for name, v in rule_rows.items():
        v = np.array(v, float)
        regret = np.nanmean(np.array(oracle) - v)
        lines.append(f'| {name} | {np.sum(~np.isnan(v))} | {np.nanmean(v):.4f} | {regret:.4f} |')
    lines.append('')

    # ---------------- calibration table
    lines += ['## Calibration of the selected models (mean over seeds)', '',
              '| k | config | sum sigma | sigma@10 / prec@10 | P_paper@10 / prec@10 | P_corr@10 / prec@10 | NLL (normalised) |', '|---|---|---|---|---|---|---|']
    for k in ks:
        for gname, keys in GROUPS.items():
            for key in keys:
                rs = [runs[(k, key, s)] for s in (1, 2, 3, 4, 5) if (k, key, s) in runs]
                if not rs:
                    continue
                c = [r['calib'].get('sigmoid', r['calib']['softmax']) for r in rs]
                ratio = lambda f: np.mean([x[f] / x['prec@10'] if f in x else np.nan for x in c])
                lines.append(f"| {k} | {key} | {np.mean([x['sum_p'] for x in c]):.2f} | {ratio('mean_p@10'):.2f} | {ratio('P_paper@10'):.2f} | {ratio('P_corr@10'):.2f} | {np.mean([x['nll_norm'] for x in c]):.3f} |")
    lines.append('')
    (root / 'summary.md').write_text('\n'.join(lines))
    print('\n'.join(lines[:60]))

    # ---------------- figures
    for k in ks:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        for gname, keys in GROUPS.items():
            for key in keys:
                rs = [runs[(k, key, s)] for s in (1, 2, 3) if (k, key, s) in runs]
                if not rs:
                    continue
                r = rs[0]
                e = [(x['epoch'], x['ema_all_ndcg@10']) for x in r['history'] if 'ema_all_ndcg@10' in x]
                axes[0].plot(*zip(*e), lw=0.9, label=key)
                axes[1].plot([x['epoch'] for x in r['history']], [x['loss'] for x in r['history']], lw=0.9, label=key)
        axes[0].set_xlabel('epoch'); axes[0].set_ylabel('val_all NDCG@10 (EMA)'); axes[0].set_title(f'k={k}, seed 1: validation curves'); axes[0].legend(fontsize=6, ncol=2)
        axes[1].set_xlabel('epoch'); axes[1].set_ylabel('training loss'); axes[1].set_yscale('log'); axes[1].set_title('training loss (not comparable across losses)')
        fig.savefig(root / 'figures' / f'curves_k{k}.png', dpi=140, bbox_inches='tight')
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 4.5))
        keys = [key for g in GROUPS.values() for key in g if any((k, key, s) in runs for s in (1, 2, 3))]
        for i, key in enumerate(keys):
            v = [metric(runs[(k, key, s)]) for s in (1, 2, 3, 4, 5) if (k, key, s) in runs]
            ax.plot([i] * len(v), v, 'o', color='tab:blue', alpha=0.7)
            ax.plot([i], [np.mean(v)], '_', color='k', ms=18)
        ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys, rotation=60, ha='right', fontsize=7)
        ax.set_ylabel('test NDCG@10 (primary)'); ax.set_title(f'k={k}: every seed (dots) and mean (bar)'); ax.grid(axis='y', alpha=0.3)
        fig.savefig(root / 'figures' / f'results_k{k}.png', dpi=140, bbox_inches='tight')
        plt.close(fig)


if __name__ == '__main__':
    main()
