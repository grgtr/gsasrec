"""Writes the ordered master queue exp2/QUEUE.txt (see exp2/PREREG.md section 5). Edit the file to reprioritise."""
import sys
from pathlib import Path
from run_exp import registry, run_name

out = Path(sys.argv[1] if len(sys.argv) > 1 else 'exp2') / 'QUEUE.txt'
P1_BASE = ['bce', 'gbce_t0.75', 'gbce_t1.0', 'ssm']
B1 = ['ssm_mask', 'gssm_t0.5', 'gssm_t1.0']
C0 = ['gbce_beta0.1', 'gbce_beta0.03', 'gbce_beta0.01']
P2, P3 = ['gbce_hard', 'gbce_sched'], ['gbce_pop_iw', 'gbce_pop']
lines = []


def add(comment, seed, items):
    lines.append(f'# {comment}')
    for k, keys in items:
        lines.extend(run_name(k, key, seed) for key in keys)


# ordered by expected value (PREREG section 5); the autopilot re-orders it with results in hand
add('round 1: baselines', 1, [(4, P1_BASE), (16, P1_BASE)])
add('round 1: B1 at k=4, gSSM t=0.5 at k=16', 1, [(4, B1), (16, ['gssm_t0.5'])])
add('round 1: C0, C2, C3 at k=4', 1, [(4, C0 + P2)])
add('round 1: rest of B1/C0/C2/C3 at k=16', 1, [(16, ['ssm_mask', 'gssm_t1.0'] + C0 + P2)])
add('seed 2: baselines (noise estimate)', 2, [(4, P1_BASE), (16, P1_BASE)])
add('seed 2: B1/C0/C2/C3 at k=4', 2, [(4, B1 + C0 + P2)])
add('round 1: C1 popularity', 1, [(4, P3), (16, P3)])
add('round 1: D1 (BCE logit offset)', 1, [(4, ['bce_offset']), (16, ['bce_offset'])])
add('seed 3: baselines', 3, [(4, P1_BASE), (16, P1_BASE)])
add('seed 3: B1/C0/C2/C3 at k=4', 3, [(4, B1 + C0 + P2)])
add('seed 2: B1/C0/C2/C3 at k=16', 2, [(16, B1 + C0 + P2)])
add('seed 3: B1/C0/C2/C3 at k=16', 3, [(16, B1 + C0 + P2)])
add('seed 2: C1 and D1', 2, [(4, P3 + ['bce_offset']), (16, P3 + ['bce_offset'])])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text('\n'.join(lines) + '\n')
print(len(lines), 'lines ->', out)
