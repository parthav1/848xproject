"""Audit actual intervention activation and map updates, not just final reward."""
import hashlib
import json
import math
import re
from pathlib import Path

import click


@click.command()
@click.argument('root', type=click.Path(exists=True, path_type=Path))
def main(root):
    rows, not_evaluated = [], []
    for path in sorted(root.glob('ReachTarget*/result.json')):
        result = json.loads(path.read_text())
        directory = path.parent
        # Records that failed before the language program (e.g. invalid occlusion setup) have no
        # instruction (old runner) or reached_language_program=False (new runner). They are a
        # separate category: not a task failure and not part of paired comparisons.
        if not result.get('reached_language_program', 'instruction' in result):
            not_evaluated.append(dict(trial=directory.name, seed=result['seed'], category='setup_error',
                                      status=result['status'], error=result.get('error'),
                                      view_case_valid=result.get('view_case_valid')))
            continue
        log = (directory/'program.log').read_text()
        calls_path = directory/'language_calls.json'
        calls = json.loads(calls_path.read_text()) if calls_path.exists() else []
        map_hashes = re.findall(r'TARGET_MAP plan_iter=\d+ sha256=([a-f0-9]+)', log)
        planning_times = [float(value) for value in re.findall(r'planner time: ([0-9.]+)s', log)]
        map_times = [float(value) for value in re.findall(r'TARGET_MAP_COST elapsed_s=([0-9.]+)', log)]
        event_times = re.findall(r'EVENT_MAP_CHECK check=\d+ rebuilt=\d+ observer_s=([0-9.]+) generator_s=([0-9.]+)', log)
        events_file = directory/'interventions.json'
        events = json.loads(events_file.read_text()) if events_file.exists() else ([json.loads((directory/'intervention.json').read_text())] if (directory/'intervention.json').exists() else [])
        code = '\n'.join(call['generated_code'] for call in calls)
        trajectory_path = directory/'trajectory.json'
        trajectory = json.loads(trajectory_path.read_text()) if trajectory_path.exists() else []
        obstacle = result.get('evaluator_occluder_name')
        obstacle_contacts = [dict(record_index=i, contacts=[pair for pair in state['contacts'] if pair[1]==obstacle])
                             for i,state in enumerate(trajectory) if obstacle is not None and any(pair[1]==obstacle for pair in state['contacts'])]
        target = events[-1]['after'] if events else result.get('evaluator_initial_target')
        error = [a-b for a, b in zip(trajectory[-1]['tip'], target)] if trajectory and target is not None else None
        rows.append(dict(trial=directory.name, seed=result['seed'], final_success=result['final_success'], status=result['status'],
                         instruction=result['instruction'], outcome=result.get('outcome'), map_refresh_waypoints=result['map_refresh_waypoints'],
                         stale_target_map=result.get('stale_target_map', False),
                         event_target_map=result.get('event_target_map', False),
                         view_pilot=result.get('view_pilot'),
                         view_target_shift_m=result.get('view_target_shift_m', 0.0),
                         view_occluder_size_m=result.get('view_occluder_size_m'),
                         view_case_valid=result.get('view_case_valid'),
                         evaluator_front_target_pixels=result.get('evaluator_front_target_pixels'),
                         evaluator_hidden_shift=result.get('evaluator_hidden_shift'),
                         evaluator_occluder_position=result.get('evaluator_occluder_position'),
                         active_view_switches=result.get('active_view_switches', 0),
                         occluder_contact_records=obstacle_contacts if obstacle is not None else None,
                         task_success_without_occluder_contact=bool(result['final_success'] and not obstacle_contacts) if obstacle is not None else None,
                         observed_event_rebuilds=len(re.findall(r'EVENT_MAP rebuild=\d+', log)),
                         event_observer_checks=len(event_times),
                         measured_map_call_wall_s=sum(map_times) if map_times else None,
                         measured_event_observer_wall_s=sum(float(pair[0]) for pair in event_times) if event_times else None,
                         measured_event_generator_wall_s=sum(float(pair[1]) for pair in event_times) if event_times else None,
                         requested_drift=result['target_drift'], actual_interventions=len(events),
                         expected_interventions=result.get('target_drift_count', 1 if result['target_drift'] else 0),
                         intervention_activation_complete=len(events)==result.get('target_drift_count', 1 if result['target_drift'] else 0),
                         intervention_activated=bool(events), map_update_records=len(map_hashes),
                         distinct_target_map_hashes=len(set(map_hashes)),
                         actual_planning_calls=len(planning_times),
                         reported_planning_wall_s=sum(planning_times),
                         language_calls=len(calls),
                         language_call_wall_s=sum(call['elapsed_s'] for call in calls),
                         total_language_tokens=sum(call['usage']['total_tokens'] for call in calls),
                         generated_program_hash=hashlib.sha256(code.encode()).hexdigest(),
                         first_generated_program=calls[0]['generated_code'] if calls else None,
                         evaluator_final_error_xyz=error,
                         evaluator_final_horizontal_error_m=math.sqrt(sum(v*v for v in error[:2])) if error is not None else None,
                         initial_joints=result.get('initial_joints'),
                         evaluator_initial_target=result.get('evaluator_initial_target')))
    pair_checks = []
    for seed, drift in sorted({(row['seed'], row['requested_drift']) for row in rows}):
        pair = [row for row in rows if row['seed']==seed and row['requested_drift']==drift and row['map_refresh_waypoints']==5]
        if len(pair)==2 and all(row['initial_joints'] is not None and row['evaluator_initial_target'] is not None for row in pair):
            pair_checks.append(dict(seed=seed, drift=drift,
                generated_program_equal=pair[0]['generated_program_hash']==pair[1]['generated_program_hash'],
                language_call_count_equal=pair[0]['language_calls']==pair[1]['language_calls'],
                view_target_shift_equal=pair[0]['view_target_shift_m']==pair[1]['view_target_shift_m'],
                view_occluder_size_equal=pair[0]['view_occluder_size_m']==pair[1]['view_occluder_size_m'],
                occluder_position_equal=pair[0]['evaluator_occluder_position']==pair[1]['evaluator_occluder_position'],
                max_initial_joint_difference=max(abs(a-b) for a,b in zip(pair[0]['initial_joints'],pair[1]['initial_joints'])),
                initial_target_distance_m=math.sqrt(sum((a-b)**2 for a,b in zip(pair[0]['evaluator_initial_target'],pair[1]['evaluator_initial_target'])))))
    report = dict(scope='Diagnostic pilot; report observed seeds and trials, not a benchmark success-rate or novelty claim',
                  measured_pair_checks=pair_checks,
                  not_evaluated=not_evaluated,
                  caveats=['Compare fixed instruction and equal budgets separately.',
                           'Missing map hashes in older runs are missing evidence, not proof of frozen maps.',
                           'False task reward can originate from a wrong language-specified target, not just control.'],
                  trials=rows)
    (root/'closedloop_audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
