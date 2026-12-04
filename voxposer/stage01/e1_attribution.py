"""E1 failure attribution (plan.md §3), one primary label per episode whose final state fails.

Rules, first match wins. Sub-task rubrics come from the RLBench success conditions (read in
rlbench/tasks/*.py) and were fixed after reading the generated programs of E1 (results_log.md):
  L-syntax  planner/composer output is not valid Python (SyntaxError)
  L-code    generated code queries a name/part/attribute the scene does not have (llm_error from an
            unknown object name, and every unclassified_error of E1: each was read and is generated-code
            misuse surfacing inside VoxPoser utils, see --list-errors)
  P         perception_error (known object, no visible points)
  M-exc     motion_error (exception ending the episode inside RLBench/PyRep)
  T         sim-time limit
  B-map     MeatOffGrill variation 1 (steak): VoxPoser's task_object_names maps 'meat' only to the chicken
  L-plan    the sub-task sequence contradicts the RLBench goal (task rubric below)
  L-ground  sub-tasks fine, value-map code puts the target in the wrong place or moves the wrong thing:
            MeatOffGrill meat still on the grill (final z > 0.9 m; on the table it rests at ~0.78 m), with
            "side of the grill" computed as grill centroid + 10 cm; SlideBlockToTarget "green target" affordance at
            target + 10 cm along the target normal; PushButton with the button as the movable
  S-spec    TakeOffWeighingScales: pepper placed on the table (final z < 0.85 m) but outside RLBench's
            20 x 20 cm success_detector square (success condition narrower than the instruction)
  C         arm-link contact with a respondable (physical) non-robot shape
  M-fail    plan judged correct and >= 1 failed arm action recorded
  X-exec    plan judged correct, no exception, no failed arm action, effect not achieved
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import click

TASK_GOAL_OBJECT = {'TakeLidOffSaucepan': 'lid', 'TakeUmbrellaOutOfUmbrellaStand': 'umbrella'}


def plan_label(task, subtasks):
    s = [q.lower() for q in subtasks]
    grasp = next((i for i, q in enumerate(s) if q.startswith('grasp')), None)
    released = grasp is not None and any('open gripper' in q for q in s[grasp+1:])
    if task == 'TakeLidOffSaucepan':
        if grasp is None or 'lid' not in s[grasp]:
            return 'L-plan:wrong-object'
        if released:
            return 'L-plan:release-undoes-goal'
        return 'ok'
    if task == 'TakeUmbrellaOutOfUmbrellaStand':
        if released:
            return 'L-plan:release-undoes-goal'
        if grasp is not None and len(s) == grasp + 1:
            return 'L-plan:no-lift'
        return 'ok'
    if task in ('TakeOffWeighingScales', 'MeatOffGrill'):
        if not released:
            return 'L-plan:no-release'
        place = next(q for q in s[grasp+1:] if q.startswith('move'))
        if task == 'TakeOffWeighingScales' and 'table' not in place:
            return 'L-plan:wrong-place'
        return 'ok'
    return 'ok'


def attribute(r, flags):
    out, err = r['outcome'], r.get('error') or ''
    if out == 'llm_error':
        return 'L-syntax' if err.startswith('SyntaxError') else 'L-code'
    if out == 'unclassified_error':
        return 'L-code'
    if out in ('perception_error', 'motion_error', 'timeout', 'infra_error'):
        return dict(perception_error='P', motion_error='M-exc', timeout='T', infra_error='infra')[out]
    task, sub = r['task'], [s['query'] for s in r['subtasks']]
    if task == 'MeatOffGrill' and r['variation'] == 1:
        return 'B-map'
    label = plan_label(task, sub)
    if label != 'ok':
        return label
    if task == 'MeatOffGrill' and r['final_object_positions']['meat'][2] > 0.9:  # table-top objects rest at ~0.78 m
        return 'L-ground'
    if task == 'SlideBlockToTarget' and 'green target' in ' '.join(sub):
        return 'L-ground'
    if task == 'PushButton' and len(sub) == 1 and sub[0].startswith('push'):
        return 'L-ground'
    if task == 'TakeOffWeighingScales':
        pepper = ['green pepper', 'red pepper', 'yellow pepper'][r['variation']]
        if r['final_object_positions'][pepper][2] < 0.85:
            return 'S-spec'
    if any(flags[task].get(o, {}).get('respondable') for _, o in r['arm_link_contacts']):
        return 'C'
    if r['n_failed_arm_actions']:
        return 'M-fail'
    return 'X-exec'


@click.command()
@click.argument('runs', nargs=-1, required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option('--shape-flags', required=True, type=click.Path(exists=True, path_type=Path))
@click.option('--out', required=True, type=click.Path(path_type=Path))
@click.option('--list-errors', is_flag=True)
def main(runs, shape_flags, out, list_errors):
    flags = json.loads(shape_flags.read_text())
    rows = []
    for run in runs:
        for path in sorted(run.glob('*/result.json')):
            r = json.loads(path.read_text())
            fails = not r['final_success']
            phys = sorted({o for _, o in r['arm_link_contacts'] if flags[r['task']].get(o, {}).get('respondable')})
            mesh = sorted({o for _, o in r['arm_link_contacts'] if not flags[r['task']].get(o, {}).get('respondable')})
            rows.append(dict(episode=path.parent.name, run=run.name, task=r['task'], seed=r['seed'], paraphrase=r['paraphrase'],
                             instruction=r['instruction'], outcome=r['outcome'], first=r['success_ever'], end=bool(r['final_success']),
                             undo=r['undo'], plan_label=plan_label(r['task'], [s['query'] for s in r['subtasks']]) if r['subtasks'] else None,
                             attribution=attribute(r, flags) if fails else None,
                             physical_contacts=phys, mesh_only_contacts=mesh, n_failed_arm_actions=r['n_failed_arm_actions'],
                             error=r.get('error')))
            if list_errors and r['outcome'] in ('unclassified_error', 'llm_error'):
                print('ERR', path.parent.name, r['error'][:120])
    by_task = defaultdict(Counter)
    for row in rows:
        if row['attribution']:
            by_task[row['task']][row['attribution']] += 1
    total = Counter(row['attribution'] for row in rows if row['attribution'])
    clean = defaultdict(Counter)  # success@end with no arm-link contact with a respondable (physical) shape
    for row in rows:
        clean[row['task']]['n'] += 1
        clean[row['task']]['success_end_no_physical_contact'] += row['end'] and not row['physical_contacts']
        clean[row['task']]['success_end_mesh_only_contact'] += row['end'] and bool(row['mesh_only_contacts']) and not row['physical_contacts']
    undo = Counter((row['task'], row['plan_label']) for row in rows if row['undo'])
    print('PHYSICAL', {k: dict(v) for k, v in sorted(clean.items())})
    out.write_text(json.dumps(dict(by_task={k: dict(v) for k, v in by_task.items()}, total=dict(total),
                                   physical_collision_free={k: dict(v) for k, v in clean.items()},
                                   undo_by_task_and_plan_label={f'{k[0]}|{k[1]}': v for k, v in undo.items()},
                                   episodes=rows), indent=2))
    for task, c in sorted(by_task.items()):
        print(task, dict(c.most_common()))
    print('TOTAL', dict(total.most_common()))
    print('UNDO', dict(undo))


if __name__ == '__main__':
    main()
