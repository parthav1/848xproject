"""Periodic scheduler/result snapshots; research decisions remain with the agents."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import click

ROOT = Path(__file__).resolve().parent
PYTHON = '/fs/gamma-projects/FFD3D/Junhui/.pixi/envs/default/bin/python'


@click.command()
def main():
    output = ROOT / 'monitoring'
    output.mkdir(exist_ok=True)
    queue = subprocess.run(['squeue', '-u', 'YOUR_USERNAME', '-h', '-o', '%i|%j|%T|%R'],
                           capture_output=True, text=True, timeout=30)
    subprocess.run([PYTHON, str(ROOT/'collect_status.py')], check=True, timeout=60)
    for suite in sorted((ROOT/'qwen_results').glob('*')):
        if any(suite.glob('ReachTarget*/result.json')):
            subprocess.run([PYTHON, str(ROOT/'analyze_closedloop.py'), str(suite)],
                           check=True, stdout=subprocess.DEVNULL, timeout=60)
    for suite in sorted((ROOT/'challenges/suite_results').glob('*')):
        if suite.is_dir():
            subprocess.run([PYTHON, str(ROOT/'challenges/summarize.py'), str(suite)],
                           check=True, stdout=subprocess.DEVNULL, timeout=60)
    for suite in sorted((ROOT/'research/attachment_holdout').glob('*')):
        if suite.is_dir():
            subprocess.run([PYTHON, str(ROOT/'research/evaluate_attachment.py'), str(suite)],
                           check=True, stdout=subprocess.DEVNULL, timeout=60)
    subprocess.run([PYTHON, str(ROOT/'advance_experiments.py')], check=True, timeout=60)
    model_trials = []
    paths = sorted((ROOT/'qwen_results').glob('*/*/result.json'))
    paths += sorted((ROOT/'qwen_reruns').glob('*/*/result.json'))
    for path in paths:
        model_trials.append(dict(path=str(path.relative_to(ROOT)), result=json.loads(path.read_text())))
    snapshot = dict(time_utc=datetime.now(timezone.utc).isoformat(),
                    scheduler_returncode=queue.returncode, scheduler=queue.stdout,
                    scheduler_error=queue.stderr, model_trials=model_trials,
                    moving_obstacle_trial_records=len(list((ROOT/'challenges/v2/results').glob('*/*/result.json'))),
                    moving_repair_trial_records=len(list((ROOT/'challenges/v3/results').glob('*/*/result.json'))),
                    attachment_trial_records=len(list((ROOT/'research/attachment_results').glob('*/*/result.json'))),
                    attachment_holdout_records=len(list((ROOT/'research/attachment_holdout').glob('*/*/*/result.json'))),
                    timing_bank_records=len(list((ROOT/'challenges/timing_results').glob('*/*/result.json'))),
                    retreat_bank_records=len(list((ROOT/'challenges/retreat_results').glob('*/*/result.json'))),
                    hold_margin_records=len(list((ROOT/'challenges/hold_results').glob('*/result.json'))),
                    native_path_records=len(list((ROOT/'challenges/native_path_results').glob('*/*/result.json'))),
                    feasible_case_reports=len(list((ROOT/'challenges/feasible_results').glob('*/frozen_cases.json'))),
                    lid_visibility_records=len(list((ROOT/'research/lid_visibility_results').glob('*/*/*/result.json'))),
                    lid_alignment_records=len(list((ROOT/'research/lid_alignment_results').glob('*/report.json'))),
                    camera_fiducial_records=len(list((ROOT/'research/camera_fiducial_results').glob('*/report.json'))),
                    hidden_shift_visibility_records=len(list((ROOT/'research/hidden_shift_visibility_results').glob('*/*/*/result.json'))),
                    paired_trial_records=len(list((ROOT/'challenges/suite_results').glob('*/*/result.json'))))
    (output/'latest.json').write_text(json.dumps(snapshot, indent=2))
    with (output/'history.jsonl').open('a') as stream:
        stream.write(json.dumps(snapshot)+'\n')
    print(snapshot['time_utc'], 'model_records', len(model_trials), 'paired_records', snapshot['paired_trial_records'], flush=True)


if __name__ == '__main__':
    main()
