"""Decisions 46: which re-evaluated map moved the grasp target under B1, and by how much.

Input: --map-log episodes in pairs <prefix>_b0 / <prefix>_b1 (stage03 checks suite). For the grasp sub-task (the
first sub-task whose text starts with 'grasp'), per planner call: affordance-target centroid (world), its shift
from B0's target, its distance to the object's true position, and the first waypoint where the gripper map
commands closing. Grasped = the object left its initial position by > 5 cm (it was lifted / carried).

python stage03/map_shift.py RUN
"""
import json
import sys
from pathlib import Path

import numpy as np

TARGET = {'PutRubbishInBin': 'rubbish', 'TakeUmbrellaOutOfUmbrellaStand': 'umbrella'}


def grasp_records(d):
    r = json.loads((d / 'result.json').read_text())
    k = next((s['index'] for s in r['subtasks'] if s['query'].startswith('grasp')), None)
    if k is None:
        return r, None, None, None
    recs = [x for x in json.loads((d / 'map_log.json').read_text()) if x['subtask'] == k]
    obj = TARGET[r['task']]
    moved = np.linalg.norm(np.array(r['final_object_positions'][obj]) - r['initial_object_positions'][obj])
    return r, recs, obj, bool(moved > 0.05)


def main(run):
    run = Path(run)
    for b0 in sorted(run.glob('*_b0')):
        b1 = run / (b0.name[:-3] + '_b1')
        if not (b0 / 'map_log.json').exists() or not (b1 / 'map_log.json').exists():
            continue
        r0, g0, obj, grasped0 = grasp_records(b0)
        r1, g1, _, grasped1 = grasp_records(b1)
        if g0 is None or g1 is None or not g0 or not g1:
            print(f'{b0.name[:-3]:28s} no grasp sub-task with planner calls: B0 {r0["outcome"]} {r0.get("error")} | B1 {r1["outcome"]} {r1.get("error")}')
            continue
        ref = np.array(g0[0]['target_centroid'])
        rows = []
        for x in g1:
            t = np.array(x['target_centroid'])
            o = np.array(x['objects'][obj])
            rows.append((x['step'], np.linalg.norm(t - ref), np.linalg.norm(t - o), x['n_targets'],
                         None if x.get('first_close_waypoint') is None else np.linalg.norm(np.array(x['first_close_waypoint']) - o)))
        shift = max(r[1] for r in rows)
        print(f'{b0.name[:-3]:28s} B0 {r0["outcome"][:8]:8s} grasped={int(grasped0)} | B1 {r1["outcome"][:8]:8s} grasped={int(grasped1)} '
              f'plans={len(rows):2d} max target shift vs B0 {100 * shift:5.1f} cm; B0 target-object {100 * np.linalg.norm(ref - np.array(g0[0]["objects"][obj])):4.1f} cm; '
              f'B1 last target-object {100 * rows[-1][2]:4.1f} cm, last close-waypoint-object '
              f'{"-" if rows[-1][4] is None else f"{100 * rows[-1][4]:4.1f}"} cm, n_targets {rows[0][3]}->{rows[-1][3]}')


if __name__ == '__main__':
    main(sys.argv[1])
