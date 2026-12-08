"""Non-sequential baselines of Table 3: Popularity and MF-BPR. Same protocol/outputs as the SASRec-style runs.

python baselines.py --model popularity|bpr [--out-dir runs]
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dataset_utils import dataset_dir, get_num_items, load_eval, read_sequences
from eval_utils import metrics_from_ranks, ranks_of_targets

METRICS = ('ndcg@10', 'recall@1', 'recall@10')


def rank_with_scores(score_fn, data, device, batch_size=512):
    """score_fn(user_rows) -> [B, num_items + 2] scores; filters the seen items; returns ranks of the held-out items."""
    ranks = []
    for start in range(0, len(data), batch_size):
        rows = torch.arange(start, min(start + batch_size, len(data)), device=device)
        scores = score_fn(rows).clone()
        scores.scatter_(1, data.rated[rows], float('-inf'))
        scores[:, 0] = float('-inf')
        scores[:, -1] = float('-inf')
        ranks.append(ranks_of_targets(scores, data.targets[rows]).cpu())
    return torch.cat(ranks).numpy()


def train_user_index(dataset_name):
    """Index (row of train/input.txt) of every val/test user. Test rows are in the same order as train rows;
    a val user's train history is its val history without the last item."""
    train = read_sequences(dataset_dir(dataset_name) / 'train' / 'input.txt')
    val = read_sequences(dataset_dir(dataset_name) / 'val' / 'input.txt')
    by_prefix = {tuple(s): i for i, s in enumerate(train)}
    assert len(by_prefix) == len(train)
    return np.arange(len(train)), np.array([by_prefix[tuple(s[:-1])] for s in val])


def popularity(dataset_name, device):
    num_items = get_num_items(dataset_name)
    counts = torch.zeros(num_items + 2)
    for seq in read_sequences(dataset_dir(dataset_name) / 'train' / 'input.txt'):
        counts.index_add_(0, torch.tensor(seq), torch.ones(len(seq)))
    counts = counts.to(device)
    test = load_eval(dataset_name, 'test', 200).to(device)
    return {'test_ranks': rank_with_scores(lambda rows: counts.expand(len(rows), -1), test, device),
            'extra': {}}


def bpr_mf(dataset_name, device, dim=128, lr=1e-3, reg=1e-6, batch_size=4096, patience=20, max_epochs=500, seed=1):
    torch.manual_seed(seed)
    np.random.seed(seed)
    num_items = get_num_items(dataset_name)
    train = read_sequences(dataset_dir(dataset_name) / 'train' / 'input.txt')
    users = torch.tensor([u for u, s in enumerate(train) for _ in s], device=device)
    items = torch.tensor([i for s in train for i in s], device=device)
    num_users = len(train)
    test_users, val_users = [torch.tensor(x, device=device) for x in train_user_index(dataset_name)]
    val = load_eval(dataset_name, 'val', 200).to(device)
    test = load_eval(dataset_name, 'test', 200).to(device)

    user_emb = torch.nn.Embedding(num_users, dim).to(device)
    item_emb = torch.nn.Embedding(num_items + 2, dim).to(device)
    item_bias = torch.nn.Embedding(num_items + 2, 1).to(device)
    torch.nn.init.normal_(user_emb.weight, std=0.1)
    torch.nn.init.normal_(item_emb.weight, std=0.1)
    torch.nn.init.zeros_(item_bias.weight)
    opt = torch.optim.Adam(list(user_emb.parameters()) + list(item_emb.parameters()) + list(item_bias.parameters()), lr=lr)

    def scorer(user_ids):
        return lambda rows: user_emb(user_ids[rows]) @ item_emb.weight.T + item_bias.weight.squeeze(-1)

    best, best_epoch, best_state, bad = -1.0, -1, None, 0
    history = []
    start = time.time()
    for epoch in range(max_epochs):
        perm = torch.randperm(len(users), device=device)
        for b in range(0, len(perm), batch_size):
            idx = perm[b:b + batch_size]
            u, pos = users[idx], items[idx]
            neg = torch.randint(1, num_items + 1, pos.shape, device=device)
            ue = user_emb(u)
            x_pos = (ue * item_emb(pos)).sum(-1) + item_bias(pos).squeeze(-1)
            x_neg = (ue * item_emb(neg)).sum(-1) + item_bias(neg).squeeze(-1)
            loss = -F.logsigmoid(x_pos - x_neg).mean()
            loss = loss + reg * (ue.pow(2).sum(-1) + item_emb(pos).pow(2).sum(-1) + item_emb(neg).pow(2).sum(-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            m = metrics_from_ranks(rank_with_scores(scorer(val_users), val, device), METRICS)
        history.append({'epoch': epoch, 'loss': loss.item(), **m})
        if m['ndcg@10'] > best:
            best, best_epoch, bad = m['ndcg@10'], epoch, 0
            best_state = [p.detach().clone() for p in (user_emb.weight, item_emb.weight, item_bias.weight)]
        else:
            bad += 1
        if epoch % 10 == 0:
            print(f"epoch {epoch} loss {loss.item():.4f} val ndcg@10 {m['ndcg@10']:.4f} best {best:.4f}@{best_epoch}", flush=True)
        if bad >= patience:
            break
    user_emb.weight.data, item_emb.weight.data, item_bias.weight.data = best_state
    with torch.no_grad():
        test_ranks = rank_with_scores(scorer(test_users), test, device)
        val_ranks = rank_with_scores(scorer(val_users), val, device)
    return {'test_ranks': test_ranks, 'val_ranks': val_ranks, 'best_val': best, 'best_epoch': best_epoch,
            'epochs_run': len(history), 'history': history, 'wall_s': time.time() - start,
            'extra': {'dim': dim, 'lr': lr, 'reg': reg, 'batch_size': batch_size}}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['popularity', 'bpr'], required=True)
    ap.add_argument('--dataset', default='ml1m')
    ap.add_argument('--out-dir', default='runs')
    ap.add_argument('--reg', type=float, default=1e-6)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--name', default=None)
    args = ap.parse_args()
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    out = Path(args.out_dir) / 'results'
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    res = popularity(args.dataset, device) if args.model == 'popularity' else bpr_mf(args.dataset, device, reg=args.reg, lr=args.lr)
    name = args.name or f'{args.dataset}-{"popularity" if args.model == "popularity" else "mf-bpr"}-s1'
    test_metrics = metrics_from_ranks(res['test_ranks'], METRICS)
    print(name, 'TEST', test_metrics)
    arrays = {k: res[k] for k in ('test_ranks', 'val_ranks') if k in res}
    np.savez_compressed(out / f'{name}.npz', **arrays)
    summary = {'name': name, 'model': args.model, 'test': test_metrics, 'wall_s': res.get('wall_s', time.time() - start),
               **{k: res[k] for k in ('best_val', 'best_epoch', 'epochs_run', 'history') if k in res}, **res['extra']}
    tmp = out / f'{name}.json.tmp'
    json.dump(summary, open(tmp, 'w'))
    os.replace(tmp, out / f'{name}.json')
