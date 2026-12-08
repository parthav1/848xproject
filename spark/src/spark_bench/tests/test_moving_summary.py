"""The primary denominator includes missed interventions and comparisons match the same cases."""
import importlib.util
import json
from pathlib import Path

import pytest


def load_analysis(script='summarize_moving_destination.py'):
    path = Path(__file__).resolve().parents[3] / 'scripts' / script
    spec = importlib.util.spec_from_file_location('moving_analysis', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_paired_counts_match_case_identity():
    paired = load_analysis().paired
    ours = [dict(case='B', success=False), dict(case='A', success=True), dict(case='C', success=True)]
    other = [dict(case='A', success=False), dict(case='B', success=True), dict(case='D', success=True)]
    assert paired(ours, other) == dict(paired=2, gained=1, lost=1, tied=0)


def test_missing_intervention_is_kept_and_incomplete_arm_stays_missing(tmp_path):
    summarize = load_analysis().summarize
    item = dict(data_suite='suite', task_id=3, evaluation_states=[25], development_states=[])
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'cases':[item]}))
    case = 'confirm/suite-t3/s25'
    folder = tmp_path / case
    dest = folder / 'shift/stale'
    dest.mkdir(parents=True)
    initial = dict(init_sha256='abcd', plan=None)
    (folder/'initial-plan.json').write_text(json.dumps(initial))
    data = dict(case=case, state=25, condition='shift', arm='stale', init_sha256='abcd',
                success=False, steps=51, policy={}, native={}, instruction='Put the object on the tray',
                scene=dict(shifted=True, seed=25, eligible=True, triggered=False, applied=False))
    (dest/'episode.json').write_text(json.dumps(data))
    s = summarize(tmp_path, manifest, 'confirm', ['stale','track'])
    assert (s['assigned'],s['completed'],len(s['missing'])) == (4,1,3)
    g = next(g for g in s['groups'] if (g['pair'],g['condition'],g['arm']) == ('ALL','shift','stale'))
    assert (g['assigned'],g['completed'],g['reached'],g['successes']) == (1,1,0,0)
    data['init_sha256'] = 'different'
    (dest/'episode.json').write_text(json.dumps(data))
    with pytest.raises(ValueError, match='shared|common reset'):
        summarize(tmp_path, manifest, 'confirm', ['stale','track'])


def test_after_pause_controls_use_jointly_successful_applied_cases_only():
    def row(key, success, applied, count):
        return dict(case=key, success=success, applied=applied, controls_after_pause=count)

    ours = [row('A', True, True, 50), row('B', False, True, 0), row('C', True, False, None)]
    baseline = [row('C', True, False, None), row('A', True, True, 70), row('B', True, True, 100)]
    out = load_analysis().matched_after_pause(ours, baseline)
    assert out['both_successful_n'] == 2
    assert out['both_successful_shift_applied_n'] == 1
    assert out['paired_difference_controls_median'] == -20


def test_posthoc_endpoint_compares_supported_pairs_without_filtering_on_outcome():
    key = 'posthoc_supported_shifted_endpoint_xy_cm'
    arm = [{'case':'B', key:4.}, {'case':'A', key:1.}, {'case':'C', key:None}]
    stale = [{'case':'A', key:7.}, {'case':'B', key:2.}, {'case':'C', key:95.}]
    result = load_analysis().matched_endpoint(arm,stale)
    assert result == dict(matched_n=2, arm_endpoint_xy_cm_median=2.5,
                          stale_endpoint_xy_cm_median=4.5, improvement_over_stale_cm_median=2.)


def test_supplement_preserves_unreached_cases_and_distinguishes_prefix_divergence():
    compare = load_analysis('compare_moving_full_replan.py').compare
    base = dict(arm='full', state=25, condition='pause', init_sha256='same', native={}, policy={},
                success=False, steps=55, scene=dict(triggered=False, applied=False, planned_delta_xy_m=[.08,0.]))
    qwen = {**base, 'arm':'qwen_full'}
    a = compare(qwen,base,'confirm/suite-t3/s25',25,'pause')
    assert a['reached_neither'] and a['prefix_actions_match'] is None
    qwen = {**qwen,'scene':{**qwen['scene'],'triggered':True},
            'native':{'prefix_actions_sha256':'abc','prefix_qpos_sha256_6dp':'abcd','prefix_step':41}}
    a = compare(qwen,base,'confirm/suite-t3/s25',25,'pause')
    assert not a['reach_match'] and a['prefix_actions_match'] is False
