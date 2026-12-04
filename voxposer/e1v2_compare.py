"""E1 v2 (no RLBench early break, decisions.md 26) vs E1 (with it): per-task success@first / success@end / undo,
episodes whose outcome changed and why, LLM requests that missed the bank (served live).
Usage: python e1v2_compare.py <e1 run dir> [...] -- <e1v2 run dir> [...]

Change causes (first that applies):
  live_llm        the episode used a live LLM response (bank miss), so its program may differ
  collision_rule  success flags unchanged, only the outcome moved to/from 'collision' (decisions.md 19 rescoring on main)
  early_break     the trajectories (tip, joints) first diverge at or after E1's first success step: the RLBench
                  early break only acts once the success condition holds
  before_success  they diverge earlier: not explained by the early break, read the episode
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def load(dirs):
    episodes = {}
    for root in dirs:
        for f in Path(root).glob('*/result.json'):
            episodes[f.parent.name] = f.parent
    return episodes


def divergence(d1, d2):
    """First simulator step where tip or joints differ between two runs (None if identical), and E1's first
    success step."""
    t1, t2 = json.loads((d1 / 'trajectory.json').read_text()), json.loads((d2 / 'trajectory.json').read_text())
    first_success = next((i for i, x in enumerate(t1) if x['success']), None)
    for i, (a, b) in enumerate(zip(t1, t2)):
        if a['tip'] != b['tip'] or a['joints'] != b['joints']:
            return i, first_success
    return (None if len(t1) == len(t2) else min(len(t1), len(t2))), first_success


def frozen(d):
    r = json.loads((d / 'result.json').read_text())
    if not r['success_ever']:
        return False
    t = json.loads((d / 'trajectory.json').read_text())
    first = next(i for i, x in enumerate(t) if x['success'])
    for s in r['subtasks']:
        seg = t[s['start_step']:s['end_step']]
        if s['start_step'] > first and len(seg) >= 3 and all(x['success'] for x in seg) \
                and math.dist(seg[0]['tip'], seg[-1]['tip']) < 0.02:
            return True
    return False


def main(argv):
    split = argv.index('--')
    old, new = load(argv[:split]), load(argv[split + 1:])
    rows = defaultdict(lambda: defaultdict(int))
    changes = []
    for name, d in sorted(new.items()):
        r2 = json.loads((d / 'result.json').read_text())
        r1 = json.loads((old[name] / 'result.json').read_text())
        task = r2['task']
        for tag, r in [('e1', r1), ('v2', r2)]:
            rows[task][f'{tag}_n'] += 1
            rows[task][f'{tag}_first'] += bool(r['success_ever'])
            rows[task][f'{tag}_end'] += bool(r['final_success'])
            rows[task][f'{tag}_undo'] += bool(r['success_ever'] and not r['final_success'])
        live = r2['llm_requests'] - r2['llm_requests_cached']
        rows[task]['live_episodes'] += live > 0
        rows[task]['live_requests'] += live
        key1 = (r1['success_ever'], r1['final_success'], r1['outcome'])
        key2 = (r2['success_ever'], r2['final_success'], r2['outcome'])
        if key1 != key2:
            step, first = divergence(old[name], d)
            if live > 0:
                cause = 'live_llm'
            elif key1[:2] == key2[:2] and 'collision' in (key1[2], key2[2]):
                cause = 'collision_rule'
            elif step is not None and first is not None and step >= first:
                cause = 'early_break'
            else:
                cause = 'before_success'
            changes.append((name, cause, key1, key2, f'diverge@{step} e1_first_success@{first}',
                            f'frozen_subtask_in_e1={frozen(old[name])}'))
    print(f'{"task":32s} {"n":>3s} | E1 first/end/undo | v2 first/end/undo | live eps/requests')
    for task, v in sorted(rows.items()):
        print(f'{task:32s} {v["v2_n"]:3d} | {v["e1_first"]:5d} {v["e1_end"]:4d} {v["e1_undo"]:4d} | '
              f'{v["v2_first"]:5d} {v["v2_end"]:4d} {v["v2_undo"]:4d} | {v["live_episodes"]:3d} {v["live_requests"]:4d}')
    print(f'\n{len(changes)} episodes changed (success_ever, final_success, outcome):')
    for c in changes:
        print('  ', c)
    counts = defaultdict(int)
    for c in changes:
        counts[c[1]] += 1
    print('causes:', dict(counts))


if __name__ == '__main__':
    main(sys.argv[1:])
