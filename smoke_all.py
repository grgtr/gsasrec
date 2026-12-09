"""Smoke test: every configuration of the registry for a few epochs (graph on). Usage: python smoke_all.py [compile] [k...]"""
import json, subprocess, sys, os, time
from pathlib import Path
from run_exp import registry, spec

comp = 'compile' in sys.argv
ks = [int(a) for a in sys.argv[1:] if a.isdigit()] or [4, 16]
out = Path('/tmp/smoke_all' + ('_c' if comp else ''))
env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'CC': str(Path('.venv/bin/zigcc').resolve())}
bad = []
for k in ks:
    for key in registry(k):
        if k != 256 and key == 'softmax_full':
            continue
        s = spec(k, key, 1)
        name = s['name'] + '_smoke'
        t = time.time()
        cmd = [sys.executable, 'train_exp.py', '--out-dir', str(out), '--name', name, '--set', *s['set'], 'max_epochs=3', f'compile={comp}', 'diag_every=1', 'ema_eval_every=1']
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        f = out / 'results' / f'{name}.json'
        if r.returncode != 0 or not f.exists():
            bad.append(name); print('FAIL', name, r.stderr[-600:]); continue
        res = json.load(open(f)); h = res['history']
        ok = all(map(lambda e: e['loss'] == e['loss'] and abs(e['loss']) < 1e3, h))
        print(f"{'ok  ' if ok else 'BAD '} {name:38s} {time.time()-t:5.1f}s loss {h[0]['loss']:.4f}->{h[-1]['loss']:.4f} gnorm {h[-1]['gnorm']:.3f} hit {h[-1]['hit_rate']:.4f} "
              f"p+ {h[-1]['p_pos']:.3f} p- {h[-1]['p_neg']:.3f} test {res['test']['ndcg@10']:.4f}", flush=True)
        if not ok: bad.append(name)
print('FAILED:', bad)
