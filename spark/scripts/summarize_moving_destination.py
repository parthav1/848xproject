"""Audit complete and partial matched native episodes by assigned case, condition and recovery arm."""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import mean, median


ARMS = ('stale', 'native', 'track', 'sol', 'astra', 'full')
CONDITIONS = ('pause', 'shift')
SPLITS = {'dev': 'development_states', 'confirm': 'evaluation_states'}


def _distance_cm(vector: list[float], other=(0., 0.)) -> float:
    return 100 * math.hypot(vector[0]-other[0], vector[1]-other[1])


def episode(path: Path, split: str, item: dict, state: int, condition: str, arm: str, plan: dict) -> dict:
    pair = f'{item["data_suite"]}-t{item["task_id"]}'
    case = f'{split}/{pair}/s{state}'
    data = json.loads(path.read_text())
    identity = (data['case'], data['state'], data['condition'], data['arm'], data['init_sha256'])
    if identity != (case, state, condition, arm, plan['init_sha256']):
        raise ValueError(f'Episode metadata disagrees with its assigned case or common reset at {path}')
    if type(data['success']) is not bool or not 11 <= data['steps'] <= 2000:
        raise ValueError(f'Invalid terminal result at {path}')
    scene, policy, native = data['scene'], data['policy'], data['native']
    if scene['shifted'] != (condition == 'shift') or scene['seed'] != state:
        raise ValueError(f'Unexpected disturbance condition at {path}')
    reached, applied = scene['triggered'], scene['applied']
    shift = scene.get('actual_delta_xy_m')
    if reached != (shift is not None) or applied and (not scene['eligible'] or condition == 'pause'):
        raise ValueError(f'Inconsistent intervention audit at {path}')
    if reached and (not native.get('prefix_actions_sha256') or not native.get('prefix_qpos_sha256_6dp')):
        raise ValueError(f'Missing intervention prefix hashes at {path}')
    numeric = policy.get('estimated_delta_m')
    # Tracking and local replan use the original waypoint if they abstain.
    effective = None
    if arm in ('stale','track','sol','astra') and reached:
        effective = [0., 0.] if numeric is None else numeric[:2]
    source_rise = scene.get('source_rise_m')
    bilateral = scene.get('bilateral_finger_contact')
    raised = None if source_rise is None else source_rise >= .02
    supported = bool(raised and bilateral) if reached else None
    endpoint = (_distance_cm(scene['final_source_xyz'], scene['final_recipient_xyz'])
                if applied and supported else None)
    dxy = scene.get('planned_delta_xy_m')
    after_pause = data['steps']-scene['control_after'] if reached else None
    if after_pause is not None and after_pause < 0:
        raise ValueError(f'Interruption fell outside the episode in {path}')
    return dict(
        split=split, pair=pair, state=state, case=case, condition=condition, arm=arm,
        instruction=data['instruction'], success=data['success'], controls=data['steps'],
        controls_after_pause=after_pause,
        terminal_error=data.get('terminal_error'), eligible=scene['eligible'], reached=reached,
        applied=applied, bilateral_contact=bilateral, source_rose_2cm=raised,
        supported_grasp=supported, posthoc_supported_shifted_endpoint_xy_cm=endpoint,
        source_rise_m=source_rise, delta_x_m=None if shift is None else shift[0],
        delta_y_m=None if shift is None else shift[1], displacement_cm=None if shift is None else _distance_cm(shift),
        estimate_x_m=None if numeric is None else numeric[0], estimate_y_m=None if numeric is None else numeric[1],
        estimate_error_cm=None if numeric is None or shift is None else _distance_cm(numeric,shift),
        effective_correction_error_cm=None if effective is None or shift is None else _distance_cm(effective,shift),
        abstained=policy.get('abstained'), skip_reason=scene.get('skip_reason'),
        plan_sha256=sha256(json.dumps(plan['plan'],sort_keys=True).encode()).hexdigest(),
        reset_sha256=data['init_sha256'], prefix_control=native.get('prefix_step'),
        prefix_actions_sha256=native.get('prefix_actions_sha256'),
        prefix_qpos_sha256_6dp=native.get('prefix_qpos_sha256_6dp'),
        planned_x_m=None if dxy is None else dxy[0], planned_y_m=None if dxy is None else dxy[1],
        path=str(path),
    )


def group_stats(rows: list[dict], assigned: int) -> dict:
    out = dict(assigned=assigned, completed=len(rows), successes=sum(r['success'] for r in rows))
    out['episode_controls_median'] = median(r['controls'] for r in rows) if rows else None
    for k in ('eligible','reached','applied','bilateral_contact','source_rose_2cm','supported_grasp'):
        out[k] = sum(r[k] is True for r in rows)
    for k in ('estimate_error_cm','effective_correction_error_cm','displacement_cm'):
        samples = [r[k] for r in rows if r[k] is not None]
        out[k+'_n'] = len(samples)
        out[k+'_mean'] = mean(samples) if samples else None
        out[k+'_median'] = median(samples) if samples else None
    out['successful_among_supported_grasps'] = sum(r['success'] and r['supported_grasp'] is True for r in rows)
    return out


def paired(rows: list[dict], baseline_rows: list[dict]) -> dict:
    others = {r['case']:r for r in baseline_rows}
    matched = [(row,others[row['case']]) for row in rows if row['case'] in others]
    wins = sum(a['success'] and not b['success'] for a,b in matched)
    losses = sum(not a['success'] and b['success'] for a,b in matched)
    return dict(paired=len(matched), gained=wins, lost=losses, tied=len(matched)-wins-losses)


def matched_after_pause(rows: list[dict], baseline_rows: list[dict]) -> dict:
    """Compare simulator controls to the terminal score within jointly successful shifted pairs."""
    others = {r['case']: r for r in baseline_rows}
    successes = [(r,others[r['case']]) for r in rows
                 if r['case'] in others and r['success'] and others[r['case']]['success']]
    shifted = [(r,b) for r,b in successes if r['applied'] and b['applied']]
    arm = [r['controls_after_pause'] for r,b in shifted]
    baseline = [b['controls_after_pause'] for r,b in shifted]
    differences = [t-s for t,s in zip(arm, baseline)]
    return dict(both_successful_n=len(successes), both_successful_shift_applied_n=len(shifted),
                arm_after_pause_controls_median=median(arm) if arm else None,
                baseline_after_pause_controls_median=median(baseline) if baseline else None,
                paired_difference_controls_median=median(differences) if differences else None)


def matched_endpoint(rows: list[dict], baseline_rows: list[dict]) -> dict:
    """Exploratory distance between final body centers after a supported grasp and applied shift."""
    key = 'posthoc_supported_shifted_endpoint_xy_cm'
    baseline = {r['case']:r[key] for r in baseline_rows if r[key] is not None}
    pairs = [(r[key],baseline[r['case']]) for r in rows if r[key] is not None and r['case'] in baseline]
    return dict(matched_n=len(pairs), arm_endpoint_xy_cm_median=median(a for a,b in pairs) if pairs else None,
                stale_endpoint_xy_cm_median=median(b for a,b in pairs) if pairs else None,
                improvement_over_stale_cm_median=median(b-a for a,b in pairs) if pairs else None)


def case_audit(case: str, rows: list[dict], expected: int) -> dict:
    triggered = [r for r in rows if r['reached']]
    def unique(key, group):
        return len({r[key] for r in group})
    return dict(case=case, assigned=expected, completed=len(rows), reached=len(triggered),
                reached_flags=unique('reached',rows), reset_hashes=unique('reset_sha256',rows),
                plan_hashes=unique('plan_sha256',rows), prefix_action_hashes=unique('prefix_actions_sha256',triggered),
                prefix_pose_hashes=unique('prefix_qpos_sha256_6dp',triggered),
                prefix_controls=unique('prefix_control',triggered),
                planned_shifts=len({(r['planned_x_m'],r['planned_y_m']) for r in rows}),
                shift_application_flags=unique('applied',[r for r in rows if r['condition']=='shift']))


def write_csv(path: Path, rows: list[dict], empty_fields: list[str]) -> None:
    staging = path.with_suffix(f'.{os.getpid()}.tmp')
    with staging.open('w', newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]) if rows else empty_fields)
        w.writeheader()
        w.writerows(rows)
    staging.replace(path)


def summarize(root: Path, manifest: Path, split: str, arms: list[str]) -> dict:
    rows, missing, audit = [], [], []
    by_group = defaultdict(list)
    counts = Counter()
    for item in json.loads(manifest.read_text())['cases']:
        pair = f'{item["data_suite"]}-t{item["task_id"]}'
        for state in item[SPLITS[split]]:
            case = f'{split}/{pair}/s{state}'
            case_rows = []
            counts[pair] += 1
            counts['ALL'] += 1
            initial = root/case/'initial-plan.json'
            plan = json.loads(initial.read_text()) if initial.exists() else None
            for condition in CONDITIONS:
                for arm in arms:
                    path = root/case/condition/arm/'episode.json'
                    if not path.exists():
                        missing.append(str(path))
                        continue
                    if plan is None:
                        raise ValueError(f'Missing shared initial plan for {path}')
                    r = episode(path,split,item,state,condition,arm,plan)
                    rows.append(r)
                    case_rows.append(r)
                    for group in (pair,'ALL'):
                        by_group[group,condition,arm].append(r)
            audit.append(case_audit(case,case_rows,len(CONDITIONS)*len(arms)))
    groups, comparisons, durations, endpoints = [], [], [], []
    for pair in counts:
        for condition in CONDITIONS:
            for arm in arms:
                group = by_group[pair,condition,arm]
                groups.append(dict(pair=pair,condition=condition,arm=arm,**group_stats(group,counts[pair])))
                if pair != 'ALL' and condition == 'shift' and 'stale' in arms:
                    endpoints.append(dict(pair=pair,arm=arm,baseline='stale',
                                          **matched_endpoint(group,by_group[pair,condition,'stale'])))
                for baseline in ('stale','native'):
                    if arm == baseline or baseline not in arms:
                        continue
                    comparisons.append(dict(pair=pair,condition=condition,arm=arm,baseline=baseline,
                                            **paired(group,by_group[pair,condition,baseline])))
                    if condition == 'shift':
                        durations.append(dict(pair=pair,arm=arm,baseline=baseline,
                                              **matched_after_pause(group,by_group[pair,condition,baseline])))
    folder = root/split
    folder.mkdir(parents=True,exist_ok=True)
    write_csv(folder/'episodes.csv',rows,['case','condition','arm','success'])
    write_csv(folder/'groups.csv',groups,['pair','condition','arm'])
    write_csv(folder/'paired.csv',comparisons,['pair','condition','arm','baseline'])
    write_csv(folder/'paired-after-pause-controls.csv',durations,['pair','arm','baseline'])
    write_csv(folder/'posthoc-endpoint.csv',endpoints,['pair','arm','baseline'])
    write_csv(folder/'case-audit.csv',audit,['case','assigned','completed'])
    checks = ('reached_flags','reset_hashes','plan_hashes','prefix_action_hashes','prefix_pose_hashes',
              'prefix_controls','planned_shifts','shift_application_flags')
    by_issue = {key:[r['case'] for r in audit if r[key]>1] for key in checks}
    summary = dict(split=split,arms=arms,cases=counts['ALL'],assigned=len(rows)+len(missing),completed=len(rows),
                   missing=missing,groups=groups,comparisons=comparisons,controls_on_successful_shifted_pairs=durations,
                   posthoc_supported_shifted_endpoint_by_pair=endpoints,
                   posthoc_endpoint_definition='Exploratory settled horizontal center distance. Matched comparisons include only starts with a supported grasp and an applied shift in both arms. Positive improvement means closer than stale. This physical proxy omits contact, height and containment.',
                   cases_with_mismatch=by_issue,
                   supported_grasp_definition='Both source-finger contacts present and source body ≥2 cm above reset height at interruption.',
                   error_definition='XY error compares reported displacement with actual settled recipient translation. Effective error uses zero for stale and abstained local corrections. Native/full have no single translation estimate.')
    staging = folder/f'summary.{os.getpid()}.tmp'
    staging.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    staging.replace(folder/'summary.json')
    return summary


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('results/moving-destination'))
    parser.add_argument('--manifest',type=Path,default=Path(__file__).resolve().parents[1]/'configs/moving_destination_tasks.json')
    parser.add_argument('--split',choices=list(SPLITS),default='confirm')
    parser.add_argument('--arms',choices=ARMS,nargs='+',default=list(ARMS))
    parser.add_argument('--require-complete',action='store_true')
    args=parser.parse_args()
    if len(set(args.arms)) != len(args.arms):
        parser.error('Supply each arm once')
    summary = summarize(args.root,args.manifest,args.split,args.arms)
    print(f"{summary['split']}: {summary['completed']}/{summary['assigned']} assigned episodes complete")
    if args.require_complete and summary['missing']:
        parser.exit(1,f"Missing {len(summary['missing'])} episodes; see {args.root/args.split/'summary.json'}\n")


if __name__ == '__main__':
    main()
