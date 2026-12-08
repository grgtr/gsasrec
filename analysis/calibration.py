"""Fig. 1 (predicted probabilities by rank for one user) and Fig. 2 (Mean Precision@K vs mean predicted probability@K,
with the theoretical relation of Theorem 5.1). Needs the trained checkpoints. Usage: python analysis/calibration.py runs"""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from common import *  # noqa
from config import GSASRecExperimentConfig
from dataset_utils import get_num_items, load_eval
from losses import gbce_beta
from utils import build_model

out_dir = sys.argv[1] if len(sys.argv) > 1 else 'runs'
USER = 962  # the paper uses user 963 of MovieLens-1M (1-based): row 962 of the test split (one row per user, in user order)
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
num_items = get_num_items('ml1m')
Path(out_dir, 'figures').mkdir(parents=True, exist_ok=True)
test = load_eval('ml1m', 'test', 200).to(device)


def raw_scores(name):
    """Scores of all items for every test user, [U, num_items + 2] (-inf for padding), no filtering."""
    res = load_result(out_dir, name)
    if res is None:
        return None, None
    cfg = GSASRecExperimentConfig(**res['config'])
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(Path(out_dir) / 'models' / f'{name}.pt', map_location=device))
    model.eval()
    out = [model.get_scores(test.inputs[i:i + 512]) for i in range(0, len(test), 512)]
    return torch.cat(out), cfg


def filtered(scores):
    s = scores.clone()
    s.scatter_(1, test.rated, float('-inf'))
    return s


# ---------------- Fig. 1 ----------------
fig1 = {'SASRec (BCE, 1 neg)': (run_name('gbce', 1, 0.0), 'sigmoid'),
        'SASRec-SSM (16 neg)': (run_name('ssm', 16), 'ssm'),
        'gSASRec (256 neg, t=0.75)': (run_name('gbce', 256, 0.75), 'sigmoid'),
        'gSASRec (256 neg, t=1.0)': (run_name('gbce', 256, 1.0), 'sigmoid'),
        'SASRec-Softmax (no sampling)': (run_name('softmax_full'), 'softmax')}
plt.figure(figsize=(6.5, 4))
lines = ['| model | probability type | sum of probabilities over all items (user %d) | top-1 probability |' % (USER + 1), '|---|---|---|---|']
gen = torch.Generator(device=device).manual_seed(0)
for label, (name, kind) in fig1.items():
    scores, cfg = raw_scores(name)
    if scores is None:
        continue
    s = scores[USER, 1:num_items + 1].double()
    if kind == 'sigmoid':
        p = torch.sigmoid(s)
    elif kind == 'softmax':
        p = torch.softmax(s, -1)
    else:  # sampled-softmax probability, Eq. (5) of the paper, with 16 uniformly sampled negatives
        neg = torch.randint(0, num_items, (cfg.negs_per_pos,), device=device, generator=gen)
        p = torch.exp(s) / (torch.exp(s) + torch.exp(s[neg]).sum())
    p_sorted = torch.sort(p, descending=True).values.cpu().numpy()
    plt.plot(np.arange(1, len(p_sorted) + 1), p_sorted, label=label)
    lines.append(f'| {label} | {kind} | {p.sum().item():.2f} | {p_sorted[0]:.3f} |')
plt.xscale('log'); plt.xlabel('rank (log scale)'); plt.ylabel('predicted probability'); plt.legend(fontsize=8)
plt.title(f'ML-1M, test user {USER + 1}')
plt.savefig(Path(out_dir, 'figures', 'fig1_probabilities.png'), dpi=150, bbox_inches='tight')
print('### Fig. 1: sums of predicted probabilities (paper: SASRec 338.03, SASRec-SSM 152.3, BERT4Rec 1.0, gSASRec 1.06)\n')
print('\n'.join(lines))

# ---------------- Fig. 2 ----------------
fig2 = {'gSASRec (n=128, t=0.5)': (run_name('gbce', 128, 0.5), 'tab:blue'),
        'gSASRec (n=256, t=1.0)': (run_name('gbce', 256, 1.0), 'tab:green'),
        'SASRec': (run_name('gbce', 1, 0.0), 'tab:orange')}
Ks = np.arange(1, 101)
plt.figure(figsize=(6.5, 4.5))
rows = ['| model | K | mean precision@K | mean predicted prob@K | theoretical prob (Thm 5.1) |', '|---|---|---|---|---|']
for label, (name, color) in fig2.items():
    scores, cfg = raw_scores(name)
    if scores is None:
        continue
    f = filtered(scores)
    top = torch.topk(f, 100, dim=1)
    probs = torch.sigmoid(top.values.double())                         # [U, 100], descending by score
    mean_prob = (probs.cumsum(1) / torch.arange(1, 101, device=device)).mean(0).cpu().numpy()
    rank = (f > f.gather(1, test.targets[:, None])).sum(1)
    precision = np.array([(rank < K).double().mean().item() / K for K in Ks])
    k, t = cfg.negs_per_pos, cfg.gbce_t
    alpha = k / (num_items - 1)
    beta = gbce_beta(k, num_items, t)
    theory = beta * precision / (alpha - alpha * precision + beta * precision)
    plt.plot(precision, mean_prob, '+', color=color, label=label)
    plt.plot(precision, theory, '--', color=color, label=label + ' (theoretical)')
    for K in (1, 10, 100):
        rows.append(f'| {label} | {K} | {precision[K - 1]:.4f} | {mean_prob[K - 1]:.4f} | {theory[K - 1]:.4f} |')
plt.xscale('log'); plt.yscale('log'); plt.xlabel('Mean Precision@K'); plt.ylabel('Mean predicted probability@K')
plt.legend(fontsize=7)
plt.savefig(Path(out_dir, 'figures', 'fig2_calibration.png'), dpi=150, bbox_inches='tight')
print('\n### Fig. 2: precision vs predicted probability (K = 1, 10, 100)\n')
print('\n'.join(rows))
