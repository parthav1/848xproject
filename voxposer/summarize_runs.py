"""Summarize per-episode result.json files of one run directory with the EVAL_PROTOCOL taxonomy.

Every episode directory with an exit_code.txt is listed. An episode without result.json is
reported as `no_result` (process killed / crashed); it is never folded into another outcome.
"""
import json
from collections import Counter
from pathlib import Path

import click

from eval_taxonomy import OUTCOMES


@click.command()
@click.argument('run', type=click.Path(exists=True, file_okay=False, path_type=Path))
def main(run):
    rows = []
    for episode in sorted(path.parent for path in run.glob('*/exit_code.txt')):
        path = episode/'result.json'
        if not path.exists():
            rows.append(dict(episode=episode.name, outcome='no_result', exit_code=int((episode/'exit_code.txt').read_text())))
            continue
        result = json.loads(path.read_text())
        timing = result['timing_s']
        rows.append(dict(episode=episode.name, task=result['task'], seed=result['seed'], outcome=result['outcome'],
                         final_success=result['final_success'], success_ever=result['success_ever'],
                         undo=result['undo'], collision=result['collision'], error=result.get('error'),
                         sim_time_s=round(result['sim_time_s'], 2), failed_arm_actions=result['n_failed_arm_actions'],
                         replayed=result['replayed_from'] is not None,
                         instruction=result['instruction'], llm_calls=timing['llm_calls'],
                         llm_s=round(timing['llm'], 1), planner_s=round(timing['voxposer_planner'], 1),
                         execution_s=round(timing['execution_incl_evaluator'], 1),
                         evaluator_s=round(timing['evaluator_checks_and_frames'], 1),
                         other_s=round(timing['other'], 1), program_s=round(timing['program'], 1),
                         launch_s=round(timing['launch'], 1),
                         episode_wall_s=float((episode/'wall_s.txt').read_text()) if (episode/'wall_s.txt').exists() else None))
    counts = Counter(row['outcome'] for row in rows)
    summary = dict(run=str(run), episodes=len(rows),
                   outcome_counts={name: counts[name] for name in OUTCOMES + ['no_result'] if counts[name]},
                   episodes_detail=rows)
    (run/'summary.json').write_text(json.dumps(summary, indent=2))
    columns = ['episode', 'outcome', 'final_success', 'success_ever', 'undo', 'collision', 'failed_arm_actions',
               'sim_time_s', 'llm_calls', 'llm_s',
               'planner_s', 'execution_s', 'other_s', 'program_s', 'episode_wall_s']
    print('\t'.join(columns))
    for row in rows:
        print('\t'.join(str(row.get(column, '')) for column in columns))
    print(json.dumps(summary['outcome_counts']))


if __name__ == '__main__':
    main()
