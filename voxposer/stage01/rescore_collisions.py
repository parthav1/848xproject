"""Re-score result.json files with the respondable-only collision rule (decisions.md 19), offline.

Uses the recorded arm_link_contacts / gripper_contacts / evaluator_obstacles of each episode and the shape
flags of the task scenes (sim_checks/all_shapes.py -> all_shapes.json). Prints old vs new outcome counts per
task and writes per-episode rows. success@end is not affected by the rule; only `collision` and the outcome.
Three rules, counted separately (the E1 results were produced with rule 2):
  1 pre_hand_fix  hand 'Panda_gripper' counted as an arm link, every collidable overlap counts (before main c22235d)
  2 recorded      hand counted as gripper, every collidable overlap counts (the outcome stored in result.json)
  3 respondable   hand counted as gripper, only respondable scene shapes count (decisions.md 19)

python stage01/rescore_collisions.py RUN... --shape-flags all_shapes.json --out rescored.json
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import click
from eval_taxonomy import episode_outcome, score_contacts


@click.command()
@click.argument('runs', nargs=-1, required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option('--shape-flags', required=True, type=click.Path(exists=True, path_type=Path))
@click.option('--out', required=True, type=click.Path(path_type=Path))
def main(runs, shape_flags, out):
    flags = json.loads(shape_flags.read_text())
    rows, by_task = [], defaultdict(lambda: dict(pre=Counter(), old=Counter(), new=Counter(), n=0, end=0, cf_old=0, cf_new=0))
    for run in runs:
        for path in sorted(run.glob('*/result.json')):
            r = json.loads(path.read_text())
            if r['outcome'] == 'setup_error':
                continue
            respondable = {name: f['respondable'] for name, f in flags[r['task']].items()}
            gripper_names = {pair[0] for pair in r['gripper_contacts']}
            s = score_contacts([tuple(p) for p in r['arm_link_contacts'] + r['gripper_contacts']],
                               gripper_names, respondable, set(r['evaluator_obstacles']))
            new = episode_outcome(r['reached_language_program'], r.get('error_outcome'), r['final_success'],
                                  s['collision'], r['llm_connection_errors'])
            everything = {name: True for name in respondable}
            hand_as_arm = score_contacts([tuple(p) for p in r['arm_link_contacts'] + r['gripper_contacts']],
                                         gripper_names - {'Panda_gripper'}, everything, set(r['evaluator_obstacles']))
            pre = episode_outcome(r['reached_language_program'], r.get('error_outcome'), r['final_success'],
                                  hand_as_arm['collision'], r['llm_connection_errors'])
            recorded = score_contacts([tuple(p) for p in r['arm_link_contacts'] + r['gripper_contacts']],
                                      gripper_names, everything, set(r['evaluator_obstacles']))
            assert recorded['collision'] == r['collision'], path   # rule 2 reproduces the stored field
            t = by_task[r['task']]
            t['n'] += 1
            t['end'] += bool(r['final_success'])
            t['old'][r['outcome']] += 1
            t['new'][new] += 1
            t['cf_old'] += bool(r['final_success']) and not r['collision']
            t['cf_new'] += bool(r['final_success']) and not s['collision']
            t['pre'][pre] += 1
            rows.append(dict(episode=str(path.parent), task=r['task'], pre_hand_fix_outcome=pre,
                             old_outcome=r['outcome'], new_outcome=new,
                             old_collision=r['collision'], new_collision=s['collision'],
                             physical=s['physical_arm_link_contacts'], nonphysical=s['nonphysical_arm_link_contacts']))
    table = {task: dict(n=t['n'], success_end=t['end'], collision_free_success_old=t['cf_old'],
                        collision_free_success_new=t['cf_new'], outcomes_pre_hand_fix=dict(t['pre']), outcomes_old=dict(t['old']), outcomes_new=dict(t['new']))
             for task, t in sorted(by_task.items())}
    out.write_text(json.dumps(dict(table=table, episodes=rows), indent=1))
    print(f'{"task":32s} {"n":>3s} {"@end":>4s} {"cf_old":>6s} {"cf_new":>6s} {"coll_old":>8s} {"coll_new":>8s}')
    for task, t in table.items():
        print(f'{task:32s} {t["n"]:3d} {t["success_end"]:4d} {t["collision_free_success_old"]:6d} {t["collision_free_success_new"]:6d} '
              f'{t["outcomes_old"].get("collision", 0):8d} {t["outcomes_new"].get("collision", 0):8d}')
    hand = [r for r in rows if r['pre_hand_fix_outcome'] != r['old_outcome']]
    print(f'hand fix (rule 1 -> 2): {len(hand)} episodes change outcome:',
          dict(Counter((r['pre_hand_fix_outcome'], r['old_outcome']) for r in hand)))
    changed = [r for r in rows if r['old_outcome'] != r['new_outcome']]
    print(f'respondable-only (rule 2 -> 3): {len(changed)} episodes change outcome:',
          dict(Counter((r['old_outcome'], r['new_outcome']) for r in changed)))


if __name__ == '__main__':
    main()
