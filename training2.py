"""Protocol v2 training loop (stage 2). Stage 1 (`training.py`) is kept unchanged as the reference.

What is different from stage 1:
  * validation on ALL 6040 users (`val_all`, see dataset_utils.load_val_all) of an EMA copy of the weights;
  * selection rule (primary): the epoch with the best moving average (`smooth_window` evaluations) of the EMA model's
    val_all NDCG@10; the checkpoint is the EMA weights of that epoch. Early stopping: no improvement for `patience` epochs;
  * the stage-1 rule (raw weights, best NDCG@10 on the 512 official validation users) is tracked in parallel, so that the
    results stay comparable with stage 1 and the selection rules can be compared post hoc (hypothesis A3);
  * test diagnostics every `diag_every` epochs (raw and EMA model): NEVER used for selection, only to measure how far a rule
    is from the best epoch;
  * per-epoch statistics: loss, gradient norm, mean logits / probabilities of positives and negatives, accidental-hit rate;
  * calibration metrics of the selected model (calib_utils);
  * the whole training step (sampling, forward, backward, Adam, EMA) can be captured in one CUDA graph (`use_graph`).
    The last, incomplete batch of an epoch is padded with all-padding rows, which changes neither the loss nor the gradient
    (the loss is normalised by the number of real positions).
"""
import copy
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from calib_utils import calibration_metrics
from config import GSASRecExperimentConfig
from dataset_utils import get_num_items, load_eval, load_train, load_val_all
from eval_utils import compute_ranks, metrics_from_ranks
import torch.nn.functional as F
from losses import (full_softmax_loss, gbce_beta, gbce_loss_pw, logq_shift, ssm_loss_v2)
from samplers import hard_negatives, make_sampler
from training import set_seed
from utils import build_model, get_device

STAT_NAMES = ['loss', 'gnorm', 's_pos', 's_neg', 'p_pos', 'p_neg', 'hit_rate']


class Trainer:
    def __init__(self, model, ema_model, config: GSASRecExperimentConfig, train_data: torch.Tensor, num_items: int, device):
        self.model, self.ema_model, self.cfg, self.device = model, ema_model, config, device
        self.num_items = num_items
        self.B = config.train_batch_size
        self.num_users = train_data.size(0)
        self.nb = min(config.max_batches_per_epoch, (self.num_users + self.B - 1) // self.B)
        pad = num_items + 1
        # one extra all-padding row at the end: padding of the last batch points to it
        self.train_ext = torch.cat([train_data, torch.full((1, train_data.size(1)), pad, dtype=train_data.dtype, device=device)])
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.ema_params = list(ema_model.parameters())
        self.opt = torch.optim.Adam(self.params, capturable=True, fused=bool(getattr(config, 'adam_fused', False)))
        self.sampler = make_sampler(config, train_data, num_items, device)
        self.beta = torch.zeros((), device=device)
        self.static_idx = torch.full((self.B,), self.num_users, dtype=torch.long, device=device)
        self.acc = torch.zeros(len(STAT_NAMES), device=device)
        self.graph = None
        self._loss_fn = torch.compile(self.forward_loss) if config.compile else self.forward_loss

    # ------------------------------------------------------------------ loss
    def beta_value(self, epoch: int) -> float:
        cfg = self.cfg
        if cfg.loss == 'bce':
            return 1.0
        if cfg.beta is not None:
            return float(cfg.beta)
        t = cfg.gbce_t
        if cfg.t_schedule == 'linear':
            t = cfg.gbce_t * min(1.0, epoch / cfg.t_ramp_epochs)
        return gbce_beta(cfg.negs_per_pos, self.num_items, t)

    def forward_loss(self, positives: torch.Tensor, negatives=None, weights=None):
        """Returns (loss, stats[5]) for a batch of sequences [B, L+1]. `negatives`/`weights` can be given for tests."""
        cfg, N = self.cfg, self.num_items
        model_input, labels = positives[:, :-1], positives[:, 1:]
        hidden, _ = self.model(model_input)
        mask = (model_input != N + 1).float()
        W = self.model.get_output_embeddings().weight
        if cfg.loss == 'softmax_full':
            return full_softmax_loss(hidden, W, labels, mask, N), torch.zeros(5, device=hidden.device)

        B, S = labels.shape
        k = cfg.negs_per_pos
        mode = cfg.logits_mode
        if mode == 'auto':   # small k: the scores of the 1 + k items are far cheaper than the [B, S, |I|] score matrix
            mode = 'matmul' if (cfg.hard_m > 0 or k >= 64) else 'gather'
        all_logits = hidden @ W.T if mode == 'matmul' else None            # [B, S, N + 2]
        if negatives is None:
            negatives, weights = self.sampler.sample((B, S, k - cfg.hard_m))
            if cfg.hard_m:
                assert all_logits is not None, "hard negatives need the full score matrix (logits_mode='matmul')"
                hard = hard_negatives(all_logits, labels, cfg.hard_m, cfg.hard_pool, N)
                negatives = torch.cat([negatives, hard], dim=-1)
                if weights is not None:
                    weights = torch.cat([weights, torch.ones_like(hard, dtype=weights.dtype)], dim=-1)
        ids = torch.cat([labels.unsqueeze(-1), negatives], dim=-1)
        if all_logits is not None:
            logits = torch.gather(all_logits, -1, ids)
        else:
            logits = torch.einsum('bsd,bsnd->bsn', hidden, F.embedding(ids, W))
        hit = negatives == labels.unsqueeze(-1)
        valid = (~hit).float() if cfg.mask_hits else None

        if cfg.loss in ('gbce', 'bce'):
            z = logits + cfg.logit_offset_t * logq_shift(N, k) if cfg.logit_offset_t else logits
            loss = gbce_loss_pw(z, mask, self.beta, neg_valid=valid, neg_weight=weights)
        elif cfg.loss == 'ssm':
            loss = ssm_loss_v2(logits, mask, shift=cfg.ssm_shift_t * logq_shift(N, k), neg_valid=valid)
        else:
            raise ValueError(cfg.loss)

        with torch.no_grad():
            s_pos, s_neg = logits[..., 0].detach(), logits[..., 1:].detach()
            msum = mask.sum()
            stats = torch.stack([(s_pos * mask).sum() / msum, (s_neg.mean(-1) * mask).sum() / msum,
                                 (torch.sigmoid(s_pos) * mask).sum() / msum,
                                 (torch.sigmoid(s_neg).mean(-1) * mask).sum() / msum,
                                 (hit.float().mean(-1) * mask).sum() / msum])
        return loss, stats

    # ------------------------------------------------------------------ one optimisation step
    def _step(self):
        positives = self.train_ext.index_select(0, self.static_idx)
        loss, stats = self._loss_fn(positives)
        loss.backward()
        gnorm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for p in self.params])))
        self.opt.step()
        torch._foreach_lerp_(self.ema_params, [p.detach() for p in self.params], 1.0 - self.cfg.ema_decay)
        self.acc += torch.cat([loss.detach().view(1), gnorm.view(1), stats])

    def capture(self):
        """Warm up and capture the step in a CUDA graph, then restore the initial weights and optimiser state."""
        init = {k: v.clone() for k, v in self.model.state_dict().items()}
        ema_init = {k: v.clone() for k, v in self.ema_model.state_dict().items()}
        self.model.train()
        self.beta.fill_(self.beta_value(0))
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self.opt.zero_grad(set_to_none=True)
                self._step()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        self.opt.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph):
            self._step()
        self.graph = graph
        self.model.load_state_dict(init)
        self.ema_model.load_state_dict(ema_init)
        for state in self.opt.state.values():
            for v in state.values():
                if torch.is_tensor(v):
                    v.zero_()
        self.acc.zero_()
        torch.cuda.synchronize()

    def run_epoch(self, epoch: int):
        self.beta.fill_(self.beta_value(epoch))
        order = torch.randperm(self.num_users, device=self.device)[:self.nb * self.B]
        padded = torch.full((self.nb * self.B,), self.num_users, dtype=torch.long, device=self.device)
        padded[:order.numel()] = order
        self.acc.zero_()
        if self.graph is None:
            self.model.train()
        for b in range(self.nb):
            self.static_idx.copy_(padded[b * self.B:(b + 1) * self.B])
            if self.graph is not None:
                self.graph.replay()
            else:
                self.opt.zero_grad(set_to_none=True)
                self._step()
        return (self.acc / self.nb).tolist()


def _sync(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()


def _flat(prefix, metrics):
    return {f'{prefix}_{k}': v for k, v in metrics.items()}


def train2(config: GSASRecExperimentConfig, out_dir, name=None, log=print) -> dict:
    name = name or config.run_name()
    out_dir = Path(out_dir)
    (out_dir / 'results').mkdir(parents=True, exist_ok=True)
    (out_dir / 'models').mkdir(parents=True, exist_ok=True)

    set_seed(config.seed)
    torch.set_float32_matmul_precision('high')
    device = get_device()
    N = get_num_items(config.dataset_name)
    model = build_model(config).to(device)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    num_params = sum(p.numel() for p in model.parameters())
    train_data = load_train(config.dataset_name, config.sequence_length).to(device)
    val512 = load_eval(config.dataset_name, 'val', config.sequence_length).to(device)
    val_all = load_val_all(config.dataset_name, config.sequence_length).to(device)
    test = load_eval(config.dataset_name, 'test', config.sequence_length).to(device)

    trainer = Trainer(model, ema_model, config, train_data, N, device)
    graph = bool(config.use_graph and device.startswith('cuda'))
    t_cap = time.time()
    if graph:
        trainer.capture()
    set_seed(config.seed)
    log(f"[{name}] params={num_params} batches/epoch={trainer.nb} device={device} graph={graph} "
        f"(capture {time.time() - t_cap:.1f}s)")

    def ranks(m, data):
        r = compute_ranks(m, data, config.eval_batch_size, device, config.filter_rated)
        return r

    metrics = config.metrics
    best512, best512_epoch, best512_state = float('-inf'), -1, None
    s1_stop = None                      # exact replica of the stage-1 protocol: stop when the raw 512-user validation did not improve for `patience` epochs
    eval_model = copy.deepcopy(model).eval().requires_grad_(False)   # scratch model for evaluating a stored state during training
    best_s, best_epoch, best_state = float('-inf'), -1, None
    ema_hist, history = [], []
    train_s = eval_s = train_s_at_best = 0.0
    start = time.time()
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(config.max_epochs):
        _sync(device)
        t0 = time.time()
        stats = trainer.run_epoch(epoch)
        _sync(device)
        train_s += time.time() - t0
        entry = {'epoch': epoch, 'beta': trainer.beta_value(epoch), **dict(zip(STAT_NAMES, stats))}

        t1 = time.time()
        v512 = metrics_from_ranks(ranks(model, val512), metrics)
        entry.update(_flat('v512', v512))
        if v512[config.val_metric] > best512:
            best512, best512_epoch = v512[config.val_metric], epoch
            best512_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if s1_stop is None and epoch - best512_epoch >= config.early_stopping_patience:
            eval_model.load_state_dict(best512_state)
            s1_stop = {'stop_epoch': epoch, 'best_epoch': best512_epoch, 'best_val512': best512,
                       'test': metrics_from_ranks(ranks(eval_model, test), metrics)}
            log(f"[{name}] stage-1 protocol would stop at epoch {epoch} (best {best512_epoch}), test {s1_stop['test']['ndcg@10']:.4f}")
        if epoch % config.ema_eval_every == 0:
            ema_val = metrics_from_ranks(ranks(ema_model, val_all), metrics)
            entry.update(_flat('ema_all', ema_val))
            ema_hist.append(ema_val[config.val_metric])
            smooth = float(np.mean(ema_hist[-config.smooth_window:]))
            entry['smooth'] = smooth
            if smooth > best_s:
                best_s, best_epoch = smooth, epoch
                best_state = {k: v.detach().clone() for k, v in ema_model.state_dict().items()}
                train_s_at_best = train_s
        if epoch % config.diag_every == 0:
            entry.update(_flat('raw_all', metrics_from_ranks(ranks(model, val_all), metrics)))
            entry.update(_flat('test_raw', metrics_from_ranks(ranks(model, test), metrics)))
            entry.update(_flat('test_ema', metrics_from_ranks(ranks(ema_model, test), metrics)))
        eval_s += time.time() - t1
        history.append(entry)

        if epoch % 20 == 0:
            log(f"[{name}] epoch {epoch} loss {entry['loss']:.4f} v512 {v512[config.val_metric]:.4f}(best {best512:.4f}@{best512_epoch}) "
                f"ema_all {entry.get('ema_all_ndcg@10', float('nan')):.4f} smooth-best {best_s:.4f}@{best_epoch} "
                f"train_s={train_s:.0f} eval_s={eval_s:.0f}")
        if epoch - best_epoch >= config.early_stopping_patience:
            log(f"[{name}] early stopping at epoch {epoch}, best epoch {best_epoch} (stage-1 rule: {best512_epoch})")
            break

    total_wall = time.time() - start
    peak_mem_mb = torch.cuda.max_memory_reserved() / 2**20 if device.startswith('cuda') else 0

    # --- final evaluation: last weights, stage-1 rule, primary rule (EMA weights of the best smoothed epoch)
    test_last_raw = metrics_from_ranks(ranks(model, test), metrics)
    test_last_ema = metrics_from_ranks(ranks(ema_model, test), metrics)
    model.load_state_dict(best512_state)
    test_ranks_s1 = ranks(model, test)
    torch.save(best512_state, out_dir / 'models' / f'{name}.s1.pt')
    model.load_state_dict(best_state)
    torch.save(best_state, out_dir / 'models' / f'{name}.pt')
    test_ranks = ranks(model, test)
    val_all_ranks = ranks(model, val_all)
    test_metrics = metrics_from_ranks(test_ranks, metrics)

    beta_final = trainer.beta_value(epoch)
    calib = {}
    if config.loss != 'softmax_full':
        calib['sigmoid'] = calibration_metrics(model, test, device, 'sigmoid', N, config.negs_per_pos,
                                               beta_final if config.loss in ('gbce', 'bce') else None)
    calib['softmax'] = calibration_metrics(model, test, device, 'softmax', N)
    log(f"[{name}] TEST(primary) {test_metrics}  stage-1 rule {metrics_from_ranks(test_ranks_s1, metrics)}  "
        f"(best smooth val_all {best_s:.4f} @ {best_epoch}, train {train_s / 60:.1f} min, wall {total_wall / 60:.1f} min)")

    result = {
        'name': name, 'protocol': 'v2', 'config': config.as_dict(),
        'test': test_metrics,
        'test_stage1_rule': metrics_from_ranks(test_ranks_s1, metrics),
        'stage1_protocol': s1_stop,         # what the stage-1 protocol (raw weights, 512 users, patience 200) would have reported; None if it never stopped
        'test_last_raw': test_last_raw, 'test_last_ema': test_last_ema,
        'best_smooth_val_all': best_s, 'best_epoch': best_epoch,
        'best_val512': best512, 'best_epoch_stage1': best512_epoch,
        'epochs_run': len(history), 'train_s': train_s, 'train_s_to_best': train_s_at_best, 'eval_s': eval_s,
        'wall_s': total_wall, 'num_params': num_params, 'peak_gpu_mem_mb': peak_mem_mb, 'graph': graph,
        'beta_final': beta_final, 'calib': calib,
        'env': {'torch': torch.__version__, 'python': platform.python_version(),
                'gpu': torch.cuda.get_device_name(0) if device.startswith('cuda') else 'cpu'},
        'history': history,
    }
    np.savez_compressed(out_dir / 'results' / f'{name}.npz', test_ranks=test_ranks, test_ranks_stage1=test_ranks_s1,
                        val_all_ranks=val_all_ranks)
    tmp = out_dir / 'results' / f'{name}.json.tmp'
    with open(tmp, 'w') as f:
        json.dump(result, f)
    os.replace(tmp, out_dir / 'results' / f'{name}.json')
    return result
