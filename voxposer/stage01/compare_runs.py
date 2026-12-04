"""Pairwise comparison of the episodes two run dirs have in common (E0a GIF on/off, E0b workers, E0c replay).

Per episode: outcome, final_success, success_ever, number of trajectory states, max tip and joint
difference over the common prefix of states, max final task-object position difference, and whether
the LLM programs are identical (same request-key sequence and same cached response per key).
"""
import json
import pickle
from pathlib import Path

import click
import numpy as np


def program(episode):
    keys = [r['key_sha1'] for r in json.loads((episode/'llm_requests.json').read_text())]
    responses = {}
    for path in (episode/'llm_cache').glob('*.pkl'):
        key, value = pickle.loads(path.read_bytes())
        responses[path.stem] = value
    return keys, responses


def compare(a, b):
    ra, rb = json.loads((a/'result.json').read_text()), json.loads((b/'result.json').read_text())
    ta, tb = json.loads((a/'trajectory.json').read_text()), json.loads((b/'trajectory.json').read_text())
    n = min(len(ta), len(tb))
    tip = np.linalg.norm(np.array([s['tip'] for s in ta[:n]]) - np.array([s['tip'] for s in tb[:n]]), axis=1) if n else np.zeros(1)
    joints = np.abs(np.array([s['joints'] for s in ta[:n]]) - np.array([s['joints'] for s in tb[:n]])) if n else np.zeros(1)
    first_diff = int(np.argmax(tip > 0)) if (tip > 0).any() else None
    fa, fb = ra['final_object_positions'], rb['final_object_positions']
    obj = max(np.linalg.norm(np.array(fa[k]) - np.array(fb[k])) for k in fa) if fa and fb else None
    ka, pa = program(a)
    kb, pb = program(b)
    return dict(episode=a.name, outcome=(ra['outcome'], rb['outcome']),
                final_success=(ra['final_success'], rb['final_success']),
                success_ever=(ra['success_ever'], rb['success_ever']),
                instruction_same=ra['instruction'] == rb['instruction'],
                same_outcome=ra['outcome'] == rb['outcome'] and ra['final_success'] == rb['final_success']
                and ra['success_ever'] == rb['success_ever'],
                same_program=ka == kb and pa == pb,
                states=(len(ta), len(tb)), max_tip_diff_m=float(tip.max()), max_joint_diff_rad=float(joints.max()),
                first_tip_diff_state=first_diff, max_final_object_diff_m=obj,
                failed_arm_actions=(ra['n_failed_arm_actions'], rb['n_failed_arm_actions']),
                sim_time_s=(round(ra['sim_time_s'], 2), round(rb['sim_time_s'], 2)))


@click.command()
@click.argument('run_a', type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument('run_b', type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option('--out', type=click.Path(path_type=Path), default=None, help='write the rows as JSON')
def main(run_a, run_b, out):
    names = sorted({p.parent.name for p in run_a.glob('*/result.json')} & {p.parent.name for p in run_b.glob('*/result.json')})
    rows = [compare(run_a/name, run_b/name) for name in names]
    for row in rows:
        print(json.dumps(row))
    identical = [r for r in rows if r['same_outcome'] and r['same_program'] and r['states'][0] == r['states'][1] and r['max_tip_diff_m'] == 0]
    print(f'episodes in both: {len(rows)}; same outcome: {sum(r["same_outcome"] for r in rows)}; '
          f'same program: {sum(r["same_program"] for r in rows)}; bitwise-identical trajectory and outcome: {len(identical)}')
    if out:
        out.write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
