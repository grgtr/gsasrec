"""Idempotent experiment queue: runs every configuration as a separate process, skips finished ones.

Finished run == <out-dir>/results/<name>.json exists (it is written atomically at the very end of a run).
Groups (in the order of priority):
  main   - SASRec (1 neg, BCE), SASRec-Softmax, gSASRec (256 neg, t=0.75): Table 2/3, run ALONE for clean timings
  calib  - extra models for the calibration analysis (Fig. 1, 2)
  ssm    - sampled softmax, k in {1,4,16,64,256}          (Fig. 4)
  grid   - gBCE, k in {1,4,16,64,256} x t in {0,.25,.5,.75,1}  (Fig. 3, Fig. 4)
  extra  - Table 3 models + k=1 row, meant for --seed 2 (noise estimate)
Usage: python run_grid.py --out-dir runs --parallel 3 [--groups main,calib,ssm,grid] [--dry-run]
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

from config import GSASRecExperimentConfig

NEGS = [1, 4, 16, 64, 256]
TS = [0.0, 0.25, 0.5, 0.75, 1.0]
BASE_CONFIG = 'config_ml1m.py'


SEED = 1  # set by --seed; seed 1 is the main experiment, other seeds only repeat selected configurations


def spec(**overrides):
    if SEED != 1:
        overrides = {**overrides, 'seed': SEED}
    cfg = GSASRecExperimentConfig('ml1m', **overrides)
    return {'name': cfg.run_name(), 'set': [f'{k}={v!r}' for k, v in overrides.items()]}


def gbce(k, t):
    return spec(loss='gbce', negs_per_pos=k, gbce_t=t)


def ssm(k):
    return spec(loss='ssm', negs_per_pos=k)


def softmax_full():
    return spec(loss='softmax_full')


def groups():
    return {
        'main': [gbce(1, 0.0), softmax_full(), gbce(256, 0.75)],
        'calib': [gbce(128, 0.5), gbce(256, 1.0), ssm(16)],
        'ssm': [ssm(k) for k in NEGS],
        'grid': [gbce(k, t) for k in NEGS for t in TS],
        # repeated with another --seed to estimate the run-to-run noise: Table 3 models + the k=1 row of the grid
        'extra': [gbce(1, 0.0), softmax_full(), gbce(256, 0.75)] + [gbce(1, t) for t in TS[1:]],
    }


def is_done(out_dir: Path, name: str) -> bool:
    return (out_dir / 'results' / f'{name}.json').exists()


def run_queue(specs, out_dir: Path, parallel: int, retries: int = 1):
    (out_dir / 'logs').mkdir(parents=True, exist_ok=True)
    pending = [s for s in specs if not is_done(out_dir, s['name'])]
    seen, queue = set(), []
    for s in pending:  # the same configuration may appear in several groups
        if s['name'] not in seen:
            seen.add(s['name'])
            queue.append(s)
    attempts = {s['name']: 0 for s in queue}
    running = {}
    print(f"queue: {len(queue)} runs to do, parallel={parallel}", flush=True)
    while queue or running:
        while queue and len(running) < parallel:
            s = queue.pop(0)
            attempts[s['name']] += 1
            cmd = [sys.executable, 'train_gsasrec.py', '--config', BASE_CONFIG, '--out-dir', str(out_dir),
                   '--name', s['name'], '--set', *s['set']]
            log = open(out_dir / 'logs' / f"{s['name']}.log", 'a')
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**__import__('os').environ, 'PYTHONUNBUFFERED': '1'})
            running[s['name']] = (proc, s, time.time())
            print(f"{time.strftime('%H:%M:%S')} start {s['name']} (attempt {attempts[s['name']]})", flush=True)
        time.sleep(5)
        for name in list(running):
            proc, s, started = running[name]
            if proc.poll() is None:
                continue
            del running[name]
            ok = proc.returncode == 0 and is_done(out_dir, name)
            print(f"{time.strftime('%H:%M:%S')} {'done ' if ok else 'FAILED'} {name} rc={proc.returncode} "
                  f"in {(time.time() - started) / 60:.1f} min", flush=True)
            if not ok and attempts[name] <= retries:
                queue.insert(0, s)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='runs')
    ap.add_argument('--parallel', type=int, default=3)
    ap.add_argument('--main-parallel', type=int, default=1, help='parallelism for the "main" group (clean timings)')
    ap.add_argument('--groups', default='main,calib,ssm,grid')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()
    SEED = args.seed

    out_dir = Path(args.out_dir)
    all_groups = groups()
    for group in args.groups.split(','):
        specs = all_groups[group]
        todo = [s['name'] for s in specs if not is_done(out_dir, s['name'])]
        print(f"group {group}: {len(specs)} configs, {len(todo)} not finished", flush=True)
        if args.dry_run:
            for s in specs:
                print('   ', s['name'], 'DONE' if is_done(out_dir, s['name']) else '', s['set'])
            continue
        run_queue(specs, out_dir, args.main_parallel if group == 'main' else args.parallel)
    print('all groups finished', flush=True)
