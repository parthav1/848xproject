"""Advance one prespecified pilot only after its measurement gates pass."""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    record = ROOT/'monitoring/repeated_target_submission.json'
    if record.exists():
        return
    source = ROOT/'qwen_results/8576308'
    names = [f'ReachTarget_map5_{freshness}_{drift}' for freshness in ['fresh', 'stale'] for drift in ['no_drift', 'drift']]
    paths = [source/name/'result.json' for name in names]
    state = dict(source_job=8576308, next_protocol='matched two target shifts', status='waiting_for_results')
    if all(path.exists() for path in paths):
        results = [json.loads(path.read_text()) for path in paths]
        audit_path = source/'closedloop_audit.json'
        state['status'] = 'awaiting_audit'
        if audit_path.exists():
            audit_data = json.loads(audit_path.read_text())
            audit = {row['trial']: row for row in audit_data['trials']}
            pairs = audit_data['measured_pair_checks']
            gates = dict(
                measured_initial_conditions_match=len(pairs)==2 and all(row['max_initial_joint_difference']<.001 and row['initial_target_distance_m']<1e-6 for row in pairs),
                no_execution_errors=all(row['status'] != 'error' for row in results),
                both_no_drift_controls_succeed=results[0]['final_success'] and results[2]['final_success'],
                fresh_single_drift_succeeds=results[1]['final_success'],
                both_drift_events_activated=all(audit[names[i]]['actual_interventions']==1 for i in [1,3]),
                program_matches_on_drift=audit[names[1]]['generated_program_hash']==audit[names[3]]['generated_program_hash'],
                fresh_map_changes=audit[names[1]]['distinct_target_map_hashes']>1,
                stale_map_stays_fixed=audit[names[3]]['distinct_target_map_hashes']==1)
            state.update(status='gated_for_review', gates=gates)
            if all(gates.values()):
                job = subprocess.run(['sbatch', '--parsable', '--dependency=afterany:8576308',
                                      str(ROOT/'qwen_closedloop.sbatch'), 'matched', '2'],
                                     check=True, capture_output=True, text=True, timeout=30)
                state.update(status='submitted', job_id=job.stdout.strip(),
                             note='All outcomes retained; gate establishes valid baseline before adding difficulty.')
                record.write_text(json.dumps(state, indent=2))
    (ROOT/'monitoring/advance_status.json').write_text(json.dumps(state, indent=2))


if __name__ == '__main__':
    main()
