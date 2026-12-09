"""ms per training step (CUDA graph replay) for combinations of compile / fused Adam. Usage: python bench_step.py k"""
import copy, sys, time, torch
from dataset_utils import get_num_items, load_train
from training2 import Trainer
from utils import build_model, load_config
k = int(sys.argv[1]) if len(sys.argv) > 1 else 4
torch.set_float32_matmul_precision('high')
for compile_, fused in [(False, False), (False, True), (True, False), (True, True)]:
    cfg = load_config('config_ml1m.py'); cfg.negs_per_pos = k; cfg.loss = 'gbce'; cfg.compile = compile_; cfg.adam_fused = fused; cfg.fast_attention = True
    torch.manual_seed(0)
    model = build_model(cfg).cuda(); ema = copy.deepcopy(model).eval().requires_grad_(False)
    tr = Trainer(model, ema, cfg, load_train('ml1m', 200).cuda(), get_num_items('ml1m'), 'cuda')
    t0 = time.time(); tr.capture(); cap = time.time() - t0
    tr.static_idx.copy_(torch.arange(tr.B, device='cuda'))
    for _ in range(20): tr.graph.replay()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(300): tr.graph.replay()
    torch.cuda.synchronize()
    print(f"k={k} compile={compile_!s:5} fused_adam={fused!s:5}: {(time.time()-t)/300*1000:.2f} ms/step  (capture+compile {cap:.1f}s)", flush=True)
