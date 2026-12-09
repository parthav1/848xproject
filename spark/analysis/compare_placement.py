"""Summarize paired LIBERO-PRO placement runs by task and initial state."""
import argparse
import json
from pathlib import Path


def load(root, arm, tasks):
    records = {}
    for task in tasks:
        path = root / arm / f'task{task}' / 'goal.json'
        result = json.loads(path.read_text())
        rows = result['perturbations']['task']['task_details']
        if len(rows) != 1 or rows[0]['task_id'] != task:
            raise ValueError(f'{path}: expected exactly task {task}')
        trials = rows[0].get('trial_meta', [])
        if not trials or len(trials) != result['num_trials']:
            raise ValueError(f'{path}: missing trial records')
        for trial in trials:
            key = (task, result['trial_offset'] + trial['trial'])
            if key in records:
                raise ValueError(f'{path}: duplicate trial {key}')
            if 'error' in trial and 'terminated episode' not in trial['error']:
                raise ValueError(f'{path}: state {key[1]} failed to run: {trial["error"]}')
            records[key] = trial
    return records


def compare(label, base, other):
    if base.keys() != other.keys():
        raise ValueError(f'{label}: state IDs differ')
    first = [bool(t['success']) for t in base.values()]
    second = [bool(other[key]['success']) for key in base]
    gains = sum(not a and b for a, b in zip(first, second))
    losses = sum(a and not b for a, b in zip(first, second))
    print(f'{label}: {sum(first)}/{len(base)} -> {sum(second)}/{len(other)} (+{gains}/-{losses} paired)')


def dynamic_details(rows, moving):
    shifts = [t['bowl_shift'] for t in rows.values()]
    if any(bool(s['requested_shift_cm']) != moving for s in shifts):
        raise ValueError('Unexpected shift in the static/moving result')
    fired = sum(s['triggered'] for s in shifts)
    retargeted = sum(any(e['target_refresh'] == 'retargeted' for e in t.get('bowl_transits', []))
                     for t in rows.values())
    rebuilt = sum(any('agentview_midplace' in m.get('frames', []) for m in t.get('avoidance_maps', []))
                  for t in rows.values())
    print(f'  checkpoint {fired}/{len(rows)}, retargeted {retargeted}, map rebuilt {rebuilt}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('phase', choices=['baseline', 'placement', 'dynamic'])
    args = parser.parse_args()
    root = args.root
    if args.phase == 'baseline':
        compare('Strict SPARK -> ours', load(root, 'baseline/spark', range(10)),
                load(root, 'baseline/ours', range(10)))
    elif args.phase == 'placement':
        baseline = load(root, 'baseline/ours', (2, 6, 9))
        geometry = load(root, 'placement/geometry', (2, 6, 9))
        controlled = load(root, 'placement/controlled', (2, 6, 9))
        for task in (2, 6, 9):
            subsets = [{k: v for k, v in rows.items() if k[0] == task}
                       for rows in (baseline, geometry, controlled)]
            compare(f't{task} ours -> geometry', subsets[0], subsets[1])
            compare(f't{task} geometry -> controlled', subsets[1], subsets[2])
    else:
        moving_arms = {}
        for arm in ('frozen_direct', 'retarget_direct', 'retarget_cached_map', 'retarget_fresh_map'):
            static = load(root, f'dynamic/static/{arm}', (2, 6))
            moving = load(root, f'dynamic/moving/{arm}', (2, 6))
            compare(f'{arm}, static -> moving', static, moving)
            dynamic_details(static, False)
            dynamic_details(moving, True)
            moving_arms[arm] = moving
        compare('Moving: frozen -> retarget', moving_arms['frozen_direct'],
                moving_arms['retarget_direct'])
        compare('Moving: direct -> cached map', moving_arms['retarget_direct'],
                moving_arms['retarget_cached_map'])
        compare('Moving: cached -> refreshed map', moving_arms['retarget_cached_map'],
                moving_arms['retarget_fresh_map'])


if __name__ == '__main__':
    main()
