"""End-to-end score aggregation across two equally weighted conditions."""
import json
from pathlib import Path
import sys


def test_primary_combines_matched_conditions_and_checks_selected_control(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]/'scripts'))
    from summarize_stationary_gate import audit

    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'cases':[dict(data_suite='suite',task_id=0,evaluation_states=[31])]}))
    case = 'confirm/suite-t0/s31'
    folder = tmp_path/case
    folder.mkdir(parents=True)
    (folder/'initial-plan.json').write_text(json.dumps({'init_sha256':'state','plan':'place'}))
    for condition in ('pause','shift'):
        for arm in ('stale','native','gated'):
            dest = folder/condition/arm
            dest.mkdir(parents=True)
            policy = {}
            if arm == 'gated':
                policy = {'selected_behavior':'stale' if condition=='pause' else 'native','threshold_cm':1.5}
            data=dict(case=case,state=31,condition=condition,arm=arm,init_sha256='state',steps=100,
                      success=(arm=='gated' or arm==('stale' if condition=='pause' else 'native')),
                      instruction='move the object',policy=policy,
                      scene=dict(shifted=condition=='shift',seed=31,applied=condition=='shift',triggered=True,
                           eligible=True,actual_delta_xy_m=[.09,0] if condition=='shift' else [0,0],
                           planned_delta_xy_m=[.09,0],source_rise_m=.07,bilateral_finger_contact=True,
                           final_source_xyz=[0,0,0],final_recipient_xyz=[0,0,0],control_after=50),
                      native=dict(prefix_qpos_sha256_6dp='shared',prefix_actions_sha256='shared',prefix_step=42))
            (dest/'episode.json').write_text(json.dumps(data))
    s=audit(tmp_path,manifest,None)
    assert (s['completed'],s['assigned']) == (6,6)
    assert s['overall_by_arm']['gated']['successes'] == 2
    assert [g['net'] for g in s['paired_vs_gate_controls']] == [1,1]
    assert s['gate_decisions']['shift']['selected_control_outcome_mismatches'] == 0
