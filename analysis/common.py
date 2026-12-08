"""Helpers shared by the analysis scripts + the numbers reported in the paper (for the side-by-side comparison)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_utils import metrics_from_ranks  # noqa: E402

NEGS = [1, 4, 16, 64, 256]
TS = [0.0, 0.25, 0.5, 0.75, 1.0]

# Table 3 of the paper, MovieLens-1M: Recall@1, Recall@10, NDCG@10, training time (min)
PAPER_TABLE3 = {
    'Popularity': (0.005, 0.036, 0.017, 0.0),
    'MF-BPR': (0.010, 0.075, 0.037, 0.1),
    'BERT4Rec': (0.058, 0.294, 0.161, 86),
    'SASRec-Softmax': (0.073, 0.293, 0.169, 9),
    'SASRec': (0.046, 0.247, 0.131, 13),
    'gSASRec': (0.082, 0.300, 0.176, 23),
}
# Fig. 3 of the paper: NDCG@10, rows = negatives (1,4,16,64,256), columns = t (0,.25,.5,.75,1)
PAPER_FIG3 = np.array([
    [0.126, 0.134, 0.139, 0.142, 0.158],
    [0.148, 0.152, 0.153, 0.157, 0.164],
    [0.162, 0.161, 0.165, 0.169, 0.168],
    [0.167, 0.169, 0.170, 0.171, 0.169],
    [0.173, 0.170, 0.172, 0.176, 0.172],
])


def run_name(kind, k=None, t=None, seed=1):
    if kind == 'gbce':
        return f'ml1m-gbce-k{k}-t{t}-s{seed}'
    if kind == 'ssm':
        return f'ml1m-ssm-k{k}-s{seed}'
    return f'ml1m-{kind}-s{seed}'


def load_result(out_dir, name):
    path = Path(out_dir) / 'results' / f'{name}.json'
    if not path.exists():
        return None
    return json.load(open(path))


def load_ranks(out_dir, name, part='test'):
    path = Path(out_dir) / 'results' / f'{name}.npz'
    if not path.exists():
        return None
    return np.load(path)[f'{part}_ranks']


def per_user(ranks, metric):
    kind, k = metric.split('@')
    hit = ranks < int(k)
    return hit.astype(float) if kind == 'recall' else hit / np.log2(ranks + 2)


def paired_pvalue(ranks_a, ranks_b, metric='ndcg@10'):
    from scipy import stats
    a, b = per_user(ranks_a, metric), per_user(ranks_b, metric)
    if np.allclose(a, b):
        return 1.0
    return float(stats.ttest_rel(a, b).pvalue)


def bootstrap_ci(ranks, metric, n_boot=1000, seed=0):
    values = per_user(ranks, metric)
    rng = np.random.RandomState(seed)
    means = [values[rng.randint(0, len(values), len(values))].mean() for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
