"""Training loop shared by all SASRec-style runs (gSASRec / SASRec / SASRec-SSM / SASRec-Softmax)."""
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch

from config import GSASRecExperimentConfig
from dataset_utils import get_num_items, load_eval, load_train
from eval_utils import compute_ranks, metrics_from_ranks
from losses import bce_loss, full_softmax_loss, gbce_beta, gbce_loss, ssm_loss
from utils import build_model, get_device


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sampled_logits(hidden: torch.Tensor, output_weight: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
    """logits[b, s, n] = <hidden[b, s], output_weight[item_ids[b, s, n]]>.

    The catalogue is small (3.4k items), so it is much cheaper to score all items with one matmul and gather the
    needed columns than to gather B*S*(1+k) embedding vectors (the embedding backward is slow and needs ~3 GB for k=256).
    The values and the gradients are the same as for the per-item dot products.
    """
    all_logits = hidden @ output_weight.T  # [B, S, num_items + 2]
    return torch.gather(all_logits, -1, item_ids)


def compute_loss(model, config: GSASRecExperimentConfig, positives: torch.Tensor, num_items: int):
    model_input = positives[:, :-1]
    labels = positives[:, 1:]
    hidden, _ = model(model_input)
    mask = (model_input != num_items + 1).float()
    output_embeddings = model.get_output_embeddings()
    if config.loss == 'softmax_full':
        return full_softmax_loss(hidden, output_embeddings.weight, labels, mask, num_items)

    batch_size, seq_len = labels.shape
    # uniform negatives with replacement, items 1..num_items (as in the reference implementation)
    negatives = torch.randint(1, num_items + 1, (batch_size, seq_len, config.negs_per_pos), device=positives.device)
    pos_neg = torch.cat([labels.unsqueeze(-1), negatives], dim=-1)
    logits = sampled_logits(hidden, output_embeddings.weight, pos_neg)
    if config.loss == 'gbce':
        return gbce_loss(logits, mask, gbce_beta(config.negs_per_pos, num_items, config.gbce_t))
    if config.loss == 'bce':
        return bce_loss(logits, mask)
    if config.loss == 'ssm':
        return ssm_loss(logits, mask)
    raise ValueError(config.loss)


def _sync(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()


def train(config: GSASRecExperimentConfig, out_dir, name=None, log=print) -> dict:
    """Trains with early stopping on the validation metric, evaluates the best model on the test set.

    Writes <out_dir>/results/<name>.json (summary), <name>.npz (per-user ranks), <out_dir>/models/<name>.pt (best weights).
    """
    name = name or config.run_name()
    out_dir = Path(out_dir)
    (out_dir / 'results').mkdir(parents=True, exist_ok=True)
    (out_dir / 'models').mkdir(parents=True, exist_ok=True)

    set_seed(config.seed)
    torch.set_float32_matmul_precision('high')  # TF32 matmuls, same as the default of the TF reference
    device = get_device()
    num_items = get_num_items(config.dataset_name)
    model = build_model(config).to(device)
    num_params = sum(p.numel() for p in model.parameters())

    train_data = load_train(config.dataset_name, config.sequence_length).to(device)
    val_data = load_eval(config.dataset_name, 'val', config.sequence_length)
    test_data = load_eval(config.dataset_name, 'test', config.sequence_length)
    optimiser = torch.optim.Adam(model.parameters())

    num_users = train_data.size(0)
    batches_per_epoch = min(config.max_batches_per_epoch, (num_users + config.train_batch_size - 1) // config.train_batch_size)
    log(f"[{name}] params={num_params} users={num_users} batches/epoch={batches_per_epoch} device={device}")

    best_metric, best_epoch, best_state = float('-inf'), -1, None
    not_improved = 0
    train_s = eval_s = train_s_at_best = wall_at_best = 0.0
    history = []
    start = time.time()
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(config.max_epochs):
        model.train()
        _sync(device)
        t0 = time.time()
        order = torch.randperm(num_users, device=device)
        loss_sum = torch.zeros((), device=device)
        for b in range(batches_per_epoch):
            positives = train_data[order[b * config.train_batch_size:(b + 1) * config.train_batch_size]]
            loss = compute_loss(model, config, positives, num_items)
            loss.backward()
            optimiser.step()
            optimiser.zero_grad(set_to_none=True)
            loss_sum += loss.detach()
        _sync(device)
        train_s += time.time() - t0

        t1 = time.time()
        val_ranks = compute_ranks(model, val_data, config.eval_batch_size, device, config.filter_rated)
        val_metrics = metrics_from_ranks(val_ranks, config.metrics)
        eval_s += time.time() - t1

        val_value = val_metrics[config.val_metric]
        history.append({'epoch': epoch, 'loss': loss_sum.item() / batches_per_epoch, **val_metrics})
        if val_value > best_metric:
            best_metric, best_epoch = val_value, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            train_s_at_best, wall_at_best = train_s, time.time() - start
            not_improved = 0
        else:
            not_improved += 1
        if epoch % 10 == 0 or not_improved == 0:
            log(f"[{name}] epoch {epoch} loss {history[-1]['loss']:.5f} val {config.val_metric}={val_value:.4f} "
                f"best={best_metric:.4f}@{best_epoch} train_s={train_s:.0f}")
        if not_improved >= config.early_stopping_patience:
            log(f"[{name}] early stopping at epoch {epoch}, best epoch {best_epoch}")
            break

    total_wall = time.time() - start
    peak_mem_mb = torch.cuda.max_memory_reserved() / 2**20 if device.startswith('cuda') else 0
    model.load_state_dict(best_state)
    torch.save(best_state, out_dir / 'models' / f'{name}.pt')

    test_ranks = compute_ranks(model, test_data, config.eval_batch_size, device, config.filter_rated)
    val_ranks = compute_ranks(model, val_data, config.eval_batch_size, device, config.filter_rated)
    test_metrics = metrics_from_ranks(test_ranks, config.metrics)
    log(f"[{name}] TEST {test_metrics}  (best val {config.val_metric}={best_metric:.4f} @ epoch {best_epoch}, "
        f"train {train_s / 60:.1f} min, wall {total_wall / 60:.1f} min)")

    result = {
        'name': name,
        'config': config.as_dict(),
        'test': test_metrics,
        'best_val': best_metric,
        'best_epoch': best_epoch,
        'epochs_run': len(history),
        'train_s': train_s,
        'train_s_to_best': train_s_at_best,
        'wall_s_to_best': wall_at_best,
        'eval_s': eval_s,
        'wall_s': total_wall,
        'num_params': num_params,
        'peak_gpu_mem_mb': peak_mem_mb,
        'env': {'torch': torch.__version__, 'python': platform.python_version(),
                'gpu': torch.cuda.get_device_name(0) if device.startswith('cuda') else 'cpu'},
        'history': history,
    }
    np.savez_compressed(out_dir / 'results' / f'{name}.npz', test_ranks=test_ranks, val_ranks=val_ranks)
    tmp = out_dir / 'results' / f'{name}.json.tmp'
    with open(tmp, 'w') as f:
        json.dump(result, f)
    os.replace(tmp, out_dir / 'results' / f'{name}.json')  # the json appears only when the run is complete
    return result
