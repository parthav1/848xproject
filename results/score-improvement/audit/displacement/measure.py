"""Match native terminal free-body origins to the same reset and 11 idle controls."""
import argparse
import csv
import hashlib
import json
from math import hypot
from pathlib import Path

OUT = Path('results/score-improvement/audit/displacement')
RUN = OUT.parents[1]
BODY = {
    'akita_black_bowl_1_main': 'bowl',
    'cream_cheese_1_main': 'cream cheese',
    'wine_bottle_1_main': 'wine bottle',
    'plate_1_main': 'plate',
}
# Skip the manipulated object and any intended portable support.
EXCLUDE = {2: {'wine bottle', 'bowl'}, 4: {'plate'}, 6: {'wine bottle', 'bowl'},
           7: set(), 9: {'cream cheese'}}
THRESHOLD_CM = 5.0


def measure_starts(task):
    import numpy as np
    from spark_bench.fair.config import FairConfig
    from spark_bench.fair.env import ProSuite, check_upstream_libero, make_env
    from spark_bench.libero_pro.terminal_state import read_terminal_state

    check_upstream_libero('libero_goal_task')
    suite = ProSuite('libero_goal', 'libero_goal_task')
    cfg = FairConfig(suite='goal', perturbation='task', only_task_id=task, iou_dedupe=True, push_servo=True)
    env = make_env(suite.get_task_bddl_file_path(task), cfg)
    states = suite.get_task_init_states(task)
    starts = {}
    try:
        for state in range(25, 50):
            official = json.loads((RUN/'eval-final'/f'task{task}-state{state}.json').read_text())
            digest = hashlib.sha256(np.asarray(states[state]).tobytes()).hexdigest()
            assert digest == official['init_state_sha256']
            env.seed(state)
            env.reset()
            env.set_init_state(states[state])
            # The native runner does ten settle controls, then one observation step before skill dispatch.
            for _ in range(11):
                env.step(np.zeros(7))
            xyz = read_terminal_state(env.sim.model._model, env.sim.data._data)['bodies']
            assert set(xyz) == set(BODY)
            starts[state] = dict(init_state_sha256=digest, xyz_m=xyz)
    finally:
        env.close()
    dest = OUT/f'task{task}-starts.json'
    dest.with_suffix('.tmp').write_text(json.dumps(starts, indent=2)+'\n')
    dest.with_suffix('.tmp').replace(dest)


def write_rows(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize():
    rows = []
    episodes = []
    counts = []
    for task, skip in EXCLUDE.items():
        starts_path = OUT/f'task{task}-starts.json'
        results_path = RUN/'native-skills'/f'task{task}'/'goal.json'
        starts = json.loads(starts_path.read_text())
        cfg = json.loads(results_path.read_text())
        detail = cfg['perturbations']['task']['task_details'][0]
        assert cfg['trial_offset'] == 25 and cfg['num_trials'] == 25
        assert detail['task_id'] == task and len(detail['trial_meta']) == 25
        task_rows = []
        for index, trial in enumerate(detail['trial_meta']):
            state = cfg['trial_offset'] + index
            assert trial['trial'] == index and trial['success'] is detail['trials'][index]
            start = starts[str(state)]
            final = trial['terminal_state']['bodies']
            assert set(start['xyz_m']) == set(final) == set(BODY)
            collateral = {}
            for name, body in BODY.items():
                before = start['xyz_m'][name]
                after = final[name]
                delta = 100*hypot(after[0]-before[0], after[1]-before[1])
                included = body not in skip
                if included:
                    collateral[body] = delta
                rows.append(dict(task=task,state=state,success=trial['success'],body=body,
                                 counted=included,start_x_m=before[0],start_y_m=before[1],
                                 end_x_m=after[0],end_y_m=after[1],delta_xy_cm=round(delta,3),
                                 start_source=str(starts_path),end_source=str(results_path)))
            moved = sorted(body for body, delta in collateral.items() if delta > THRESHOLD_CM)
            row = dict(task=task,state=state,success=trial['success'],moved_count=len(moved),
                       moved_objects='|'.join(moved),max_non_target_displacement_cm=round(max(collateral.values()),3))
            episodes.append(row)
            task_rows.append(row)
        counts.append(dict(task=task,instruction=detail['instruction'], excluded=sorted(skip),
                           successes=sum(r['success'] for r in task_rows),episodes=len(task_rows),
                           episodes_with_displacement=sum(r['moved_count']>0 for r in task_rows),
                           successful_with_displacement=sum(r['moved_count']>0 and r['success'] for r in task_rows),
                           object_counts={body:sum(body in r['moved_objects'].split('|') for r in task_rows)
                                          for body in sorted(set(BODY.values())-skip)},
                           max_non_target_displacement_cm=max(r['max_non_target_displacement_cm'] for r in task_rows)))
    summary = dict(source='Official native LIBERO-PRO Goal/task camera skill runs on states 25–49.',
                   method='For each state reproduce the native reset and 11 idle controls. For each of the four portable tabletop bodies compare the XY coordinates of its MuJoCo free-joint frame at skill start and after terminal scoring. The same read_terminal_state helper quantizes both endpoints to 0.0001 m.',
                   threshold_cm=THRESHOLD_CM,threshold_rule='Strictly greater than 5 cm net XY displacement.',
                   total_episodes=len(episodes),successes=sum(r['success'] for r in episodes),
                   start_replay_slurm_job=8814084,
                   metrology='With each XY component rounded to 0.0001 m at each endpoint, the worst-case displacement-length rounding error is about 0.0142 cm.',
                   max_non_target_displacement_cm=max(row['max_non_target_displacement_cm'] for row in episodes),
                   object_episode_pairs_counted=sum(r['counted'] for r in rows),
                   object_episode_pairs_displaced=sum(r['moved_count'] for r in episodes),
                   episodes_with_displacement=sum(r['moved_count']>0 for r in episodes),
                   successful_with_displacement=sum(r['moved_count']>0 and r['success'] for r in episodes),
                   tasks=counts,
                   interpretation='This endpoint metric misses temporary contact, tipping or rotation in place, vertical changes, displacement followed by recovery, and collisions with fixed furniture. There is no paired measurement of the historical system in these files. The fixed threshold is descriptive. These data alone cannot establish a safety improvement.')
    write_rows(OUT/'objects.csv', rows)
    write_rows(OUT/'episodes.csv', episodes)
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=int, choices=list(EXCLUDE))
    args = parser.parse_args()
    if args.task is None:
        summarize()
    else:
        measure_starts(args.task)
