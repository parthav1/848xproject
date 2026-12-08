"""Independently pair the supplemental full Qwen replan with each frozen recovery policy."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


FROZEN_ARMS = ('stale', 'native', 'track', 'sol', 'astra', 'full')


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def compare(q: dict, baseline: dict, case: str, state: int, condition: str) -> dict:
    for episode in (q,baseline):
        if episode['state'] != state or episode['condition'] != condition or type(episode['success']) is not bool:
            raise ValueError(f'Wrong case metadata or terminal result for {case}/{condition}')
    q_scene, b_scene = q['scene'], baseline['scene']
    qn, bn = q['native'], baseline['native']
    q_trigger, b_trigger = q_scene['triggered'], b_scene['triggered']
    key_match = (sorted(q['perception_keys']) == sorted(q['shared_perception_keys'])
                 if 'perception_keys' in q and 'shared_perception_keys' in q else None)
    both = q_trigger and b_trigger
    same_support = (bool(q_scene.get('bilateral_finger_contact',False) and q_scene.get('source_rise_m',0)>=.02)
                    == bool(b_scene.get('bilateral_finger_contact',False) and b_scene.get('source_rise_m',0)>=.02))
    def prefix_hash(key):
        if not q_trigger and not b_trigger:
            return None
        if not q_trigger or not b_trigger:
            return False
        return bool(qn.get(key)) and qn[key] == bn.get(key)
    return dict(case=case,state=state,condition=condition,baseline=baseline['arm'],
                qwen_success=q['success'], baseline_success=baseline['success'],
                qwen_reached=q_trigger, baseline_reached=b_trigger, reach_match=q_trigger == b_trigger,
                reached_neither=not q_trigger and not b_trigger,
                reset_match=q['init_sha256']==baseline['init_sha256'],
                initial_perception_keys_match=key_match,
                bound_destination_match=(q['policy'].get('destination_label')==baseline['policy'].get('destination_label'))
                                        if q_trigger and b_trigger else None,
                planned_shift_match=q_scene['planned_delta_xy_m']==b_scene['planned_delta_xy_m'],
                applied_match=q_scene['applied']==b_scene['applied'],
                prefix_control_match=(qn.get('prefix_step')==bn.get('prefix_step')) if q_trigger and b_trigger else None,
                prefix_actions_match=prefix_hash('prefix_actions_sha256'),
                prefix_pose_6dp_match=prefix_hash('prefix_qpos_sha256_6dp'),
                supported_grasp_match=same_support, source_rise_difference_mm=(
                    1000*abs(q_scene['source_rise_m']-b_scene['source_rise_m']) if both else None),
                recipient_pre_xyz_difference_mm=(1000*math.dist(q_scene['recipient_before_xyz'],b_scene['recipient_before_xyz'])
                                                 if both else None),
                qwen_supported_grasp=(q_scene.get('bilateral_finger_contact', False)
                                      and q_scene.get('source_rise_m',0)>=.02),
                baseline_supported_grasp=(b_scene.get('bilateral_finger_contact', False)
                                          and b_scene.get('source_rise_m',0)>=.02),
                qwen_controls=q['steps'],baseline_controls=baseline['steps'])


def summarize(root: Path, manifest: Path) -> dict:
    qroot = root/'qwen-full'
    missing, rows, trials = [], [], []
    for item in read(manifest)['cases']:
        pair = f'{item["data_suite"]}-t{item["task_id"]}'
        for state in item['evaluation_states']:
            case = f'confirm/{pair}/s{state}'
            for condition in ('shift','pause'):
                path = qroot/case/condition/'full/episode.json'
                if not path.exists():
                    missing.append(str(path))
                    continue
                q = read(path)
                if q['arm'] != 'qwen_full' or q['preregistered'] or q['condition'] != condition or q['state'] != state:
                    raise ValueError(f'Unexpected arm, protocol or case at {path}')
                anchor = root/case/'initial-plan.json'
                if q['init_sha256'] != read(anchor)['init_sha256']:
                    raise ValueError(f'Official state hash differs from the frozen run at {path}')
                if q['shared_plan_sha256'] != hashlib.sha256(anchor.read_bytes()).hexdigest():
                    raise ValueError(f'Original shared plan artifact differs from the supplemental input at {path}')
                trials.append(dict(pair=pair,state=state,condition=condition,success=q['success'],reached=q['scene']['triggered'],
                                   applied=q['scene']['applied'],controls=q['steps'],path=str(path)))
                for arm in FROZEN_ARMS:
                    original = root/case/condition/arm/'episode.json'
                    if not original.exists():
                        missing.append(str(original))
                        continue
                    b = read(original)
                    r = compare(q,b,case,state,condition)
                    rows.append(dict(pair=pair,**r))
    pairs = sorted({r['pair'] for r in rows})
    groups = []
    for pair in ['ALL',*pairs]:
        for cond in ('shift','pause'):
            for arm in FROZEN_ARMS:
                rr = [r for r in rows if (pair=='ALL' or r['pair']==pair) and r['condition']==cond and r['baseline']==arm]
                exact = [r for r in rr if (r['qwen_reached'] and r['baseline_reached'] and
                         r['prefix_actions_match'] and r['prefix_pose_6dp_match'] and r['prefix_control_match'])]
                rise = [r['source_rise_difference_mm'] for r in rr if r['source_rise_difference_mm'] is not None]
                origin = [r['recipient_pre_xyz_difference_mm'] for r in rr if r['recipient_pre_xyz_difference_mm'] is not None]
                groups.append(dict(pair=pair,condition=cond,baseline=arm,paired=len(rr),
                                   qwen_successes=sum(r['qwen_success'] for r in rr),
                                   baseline_successes=sum(r['baseline_success'] for r in rr),
                                   qwen_only=sum(r['qwen_success'] and not r['baseline_success'] for r in rr),
                                   baseline_only=sum(r['baseline_success'] and not r['qwen_success'] for r in rr),
                                   both_reached=sum(r['qwen_reached'] and r['baseline_reached'] for r in rr),
                                   neither_reached=sum(r['reached_neither'] for r in rr),
                                   reach_mismatches=sum(not r['reach_match'] for r in rr),
                                   reset_mismatches=sum(not r['reset_match'] for r in rr),
                                   initial_perception_label_mismatches=sum(r['initial_perception_keys_match'] is False for r in rr),
                                   interrupted_destination_label_mismatches=sum(r['bound_destination_match'] is False for r in rr),
                                   imposed_shift_mismatches=sum(not r['planned_shift_match'] for r in rr),
                                   application_mismatches=sum(not r['applied_match'] for r in rr),
                                   supported_grasp_mismatches=sum(not r['supported_grasp_match'] for r in rr),
                                   max_source_rise_difference_mm=max(rise,default=None),
                                   max_recipient_pre_xyz_difference_mm=max(origin,default=None),
                                   reached_exact_prefix_n=len(exact),
                                   reached_exact_prefix_qwen_successes=sum(r['qwen_success'] for r in exact),
                                   reached_exact_prefix_baseline_successes=sum(r['baseline_success'] for r in exact),
                                   prefix_control_mismatches=sum(r['prefix_control_match'] is False for r in rr),
                                   prefix_action_mismatches=sum(r['prefix_actions_match'] is False for r in rr),
                                   prefix_pose_mismatches=sum(r['prefix_pose_6dp_match'] is False for r in rr)))
    result = dict(completed=len(trials),missing=missing,trials=trials,groups=groups)
    qroot.mkdir(parents=True,exist_ok=True)
    for name,records in [('episodes',trials),('paired',rows),('groups',groups)]:
        with (qroot/(name+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]) if records else ['case'])
            writer.writeheader()
            writer.writerows(records)
    (qroot/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('results/moving-destination'))
    p.add_argument('--manifest',type=Path,default=Path(__file__).resolve().parents[1]/'configs/moving_destination_tasks.json')
    p.add_argument('--require-complete',action='store_true')
    args=p.parse_args()
    out=summarize(args.root,args.manifest)
    print(f"Supplemental Qwen: {out['completed']} complete, {len(out['missing'])} missing input files")
    if args.require_complete and out['missing']:
        p.exit(1,'Incomplete comparison; see qwen-full/comparison.json.\n')


if __name__ == '__main__':
    main()
