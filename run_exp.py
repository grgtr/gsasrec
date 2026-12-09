"""Stage 2: registry of experiments + idempotent queue (protocol v2).

A run is finished iff <out-dir>/results/<name>.json exists (written atomically at the very end of a run).
Name: k{K}__{config key}__s{seed}.  Groups: P1 (baselines, B1, C0), P2 (C2, C3), P3 (C1), see exp2/PREREG.md.

  python run_exp.py --seeds 1 --groups P1,P2,P3 --parallel 3            # round 1
  python run_exp.py --seeds 2 3 --groups P1 --parallel 3                # rounds 2-3 for the priority-1 configurations
  python run_exp.py --dry-run ...                                       # list what would run
Stop gracefully: `touch exp2/STOP` (running jobs finish, no new job starts) or --no-new-after 'YYYY-MM-DD HH:MM'.
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

KS = [4, 16, 256]
HERE = Path(__file__).resolve().parent


def registry(k: int):
    """{key: (group, overrides)} for the number of negatives k."""
    hard_m = {4: 2, 16: 4, 256: 32}[k]
    reg = {
        # ---- baselines
        'bce': ('P1', dict(loss='bce')),
        'gbce_t0.75': ('P1', dict(loss='gbce', gbce_t=0.75)),
        'gbce_t1.0': ('P1', dict(loss='gbce', gbce_t=1.0)),
        'ssm': ('P1', dict(loss='ssm')),
        # ---- B1: logQ-corrected sampled softmax (gSSM) and the accidental-hit mask
        'ssm_mask': ('P1', dict(loss='ssm', mask_hits=True)),
        'gssm_t0.5': ('P1', dict(loss='ssm', mask_hits=True, ssm_shift_t=0.5)),
        'gssm_t1.0': ('P1', dict(loss='ssm', mask_hits=True, ssm_shift_t=1.0)),
        # ---- C0: beta on a log scale between t=0.75 (beta~0.25) and t=1 (beta=alpha)
        'gbce_beta0.1': ('P1', dict(loss='gbce', beta=0.1)),
        'gbce_beta0.03': ('P1', dict(loss='gbce', beta=0.03)),
        'gbce_beta0.01': ('P1', dict(loss='gbce', beta=0.01)),
        # ---- C2: hard negatives, C3: t schedule
        'gbce_hard': ('P2', dict(loss='gbce', gbce_t=0.75, hard_m=hard_m)),
        'gbce_sched': ('P2', dict(loss='gbce', gbce_t=1.0, t_schedule='linear', t_ramp_epochs=400)),
        # ---- C1: popularity-biased negatives with / without importance weights
        'gbce_pop_iw': ('P3', dict(loss='gbce', gbce_t=0.75, sampler='pop', iw=True)),
        'gbce_pop': ('P3', dict(loss='gbce', gbce_t=0.75, sampler='pop', iw=False)),
        # ---- D1: BCE on logits shifted by log(|I|/k) (NCE form): same optimum as gBCE t=1, different dynamics
        'bce_offset': ('D', dict(loss='bce', logit_offset_t=1.0)),
        # ---- B2 / k=256 verification (never run in round 1)
        'gbce_t0.75_mask': ('V', dict(loss='gbce', gbce_t=0.75, mask_hits=True)),
        'gbce_t1.0_mask': ('V', dict(loss='gbce', gbce_t=1.0, mask_hits=True)),
    }
    if k == 256:
        reg['softmax_full'] = ('V', dict(loss='softmax_full'))
    return {key: (g, {**ov, 'negs_per_pos': k}) for key, (g, ov) in reg.items()}


def run_name(k, key, seed):
    return f'k{k}__{key}__s{seed}'


def spec(k, key, seed):
    group, ov = registry(k)[key]
    ov = {**ov, 'seed': seed, 'compile': True, 'adam_fused': True}      # same function as eager (tests/test_stage2.py), ~1.3x faster
    return {'name': run_name(k, key, seed), 'group': group, 'k': k, 'key': key, 'seed': seed,
            'set': [f'{a}={b!r}' for a, b in ov.items()]}


def all_specs(ks, seeds, groups, only=None):
    out = []
    for seed in seeds:
        for group in groups:                                   # priority order, e.g. P1, P2, P3
            keys = []
            for k in ks:
                keys += [key for key, (g, _) in registry(k).items() if g == group and key not in keys]
            for key in keys:
                for k in ks:
                    reg = registry(k)
                    if key in reg and reg[key][0] == group and (only is None or any(o in run_name(k, key, seed) for o in only)):
                        out.append(spec(k, key, seed))
    return out


def is_done(out_dir: Path, name: str) -> bool:
    return (out_dir / 'results' / f'{name}.json').exists()


def parse_name(name):
    m = re.match(r'k(\d+)__(.+)__s(\d+)$', name)
    return spec(int(m.group(1)), m.group(2), int(m.group(3)))


def read_queue_file(path: Path):
    """Ordered run names, one per line ('#' comments allowed). Re-read before every scheduling decision, so the order can be
    changed while the queue is running (edit the file; nothing needs to be restarted)."""
    specs = []
    for line in path.read_text().splitlines():
        name = line.split('#')[0].strip()
        if not name:
            continue
        try:
            specs.append(parse_name(name))
        except Exception as e:                       # a bad line must never kill the queue
            print(f"{time.strftime('%H:%M:%S')} skipping bad queue line {name!r}: {e!r}", flush=True)
    return specs


def externally_running(name: str) -> bool:
    return subprocess.run(['pgrep', '-f', f'train_exp.py .*--name {name} '], capture_output=True).returncode == 0


def run_queue(get_specs, out_dir: Path, parallel: int, retries: int, no_new_after, compile_env):
    (out_dir / 'logs').mkdir(parents=True, exist_ok=True)
    attempts, running = {}, {}
    env = {**os.environ, 'PYTHONUNBUFFERED': '1', **compile_env}
    stopped, announced = False, False
    while True:
        if not stopped and ((out_dir / 'STOP').exists() or (no_new_after and time.time() > no_new_after)):
            stopped = True
            print(f"{time.strftime('%H:%M:%S')} STOP requested / deadline passed: no new runs will start", flush=True)
        try:
            specs_now = get_specs()
        except Exception as e:
            print(f"{time.strftime('%H:%M:%S')} cannot read the queue: {e!r}", flush=True)
            specs_now = []
        pending = [s for s in specs_now if not is_done(out_dir, s['name']) and s['name'] not in running
                   and attempts.get(s['name'], 0) <= retries]
        if not announced:
            print(f"queue: {len(pending)} runs to do, parallel={parallel}", flush=True)
            announced = True
        while pending and len(running) < parallel and not stopped:
            s = pending.pop(0)
            if externally_running(s['name']):          # e.g. an orphan of a previous queue process
                continue
            attempts[s['name']] = attempts.get(s['name'], 0) + 1
            cmd = [sys.executable, 'train_exp.py', '--out-dir', str(out_dir), '--name', s['name'], '--set', *s['set']]
            log = open(out_dir / 'logs' / f"{s['name']}.log", 'a')
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=HERE, start_new_session=True)   # survives a crash of the queue
            running[s['name']] = (proc, s, time.time())
            print(f"{time.strftime('%H:%M:%S')} start {s['name']} (attempt {attempts[s['name']]})", flush=True)
        if not running and (stopped or not pending):
            break
        time.sleep(5)
        for name in list(running):
            proc, s, started = running[name]
            if proc.poll() is None:
                continue
            del running[name]
            ok = proc.returncode == 0 and is_done(out_dir, name)
            print(f"{time.strftime('%H:%M:%S')} {'done  ' if ok else 'FAILED'} {name} rc={proc.returncode} "
                  f"in {(time.time() - started) / 60:.1f} min", flush=True)
    print('queue finished' + (' (stopped early)' if stopped else ''), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='exp2')
    ap.add_argument('--ks', type=int, nargs='+', default=[4, 16])
    ap.add_argument('--seeds', type=int, nargs='+', default=[1])
    ap.add_argument('--groups', default='P1,P2,P3')
    ap.add_argument('--only', nargs='*', default=None, help='substrings of run names to keep')
    ap.add_argument('--queue-file', default=None, help='ordered list of run names (overrides --ks/--seeds/--groups); re-read while running')
    ap.add_argument('--parallel', type=int, default=3)
    ap.add_argument('--retries', type=int, default=1)
    ap.add_argument('--no-new-after', default=None, help="'YYYY-MM-DD HH:MM' local time")
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    qf = Path(args.queue_file) if args.queue_file else None
    get_specs = (lambda: read_queue_file(qf)) if qf else (lambda spec_list=all_specs(args.ks, args.seeds, args.groups.split(','), args.only): spec_list)
    if args.dry_run:
        specs = get_specs()
        for s in specs:
            print('DONE ' if is_done(out_dir, s['name']) else 'todo ', s['name'], s['set'])
        print(len(specs), 'specs,', sum(not is_done(out_dir, s['name']) for s in specs), 'to do')
        sys.exit(0)
    deadline = time.mktime(time.strptime(args.no_new_after, '%Y-%m-%d %H:%M')) if args.no_new_after else None
    cc = HERE / '.venv' / 'bin' / 'zigcc'
    run_queue(get_specs, out_dir, args.parallel, args.retries, deadline, {'CC': str(cc)} if cc.exists() else {})
