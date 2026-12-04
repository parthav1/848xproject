"""Planner programs of every episode in the given run dirs, grouped by (task, instruction):
sub-task list, outcome, success@first/@end, and whether all seeds got the same planner output."""
import json
import pickle
from collections import defaultdict
from pathlib import Path

import click


@click.command()
@click.argument('runs', nargs=-1, required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option('--out', type=click.Path(path_type=Path), required=True)
def main(runs, out):
    groups = defaultdict(list)
    for run in runs:
        for path in sorted(run.glob('*/result.json')):
            r = json.loads(path.read_text())
            calls = json.loads((path.parent/'language_calls.json').read_text()) if (path.parent/'language_calls.json').exists() else []
            groups[(r['task'], r['instruction'])].append(dict(
                episode=str(path.parent), seed=r['seed'], outcome=r['outcome'], first=r['success_ever'],
                end=r['final_success'], undo=r['undo'], subtasks=[s['query'] for s in r['subtasks']],
                planner=calls[0]['generated_code'] if calls else None,
                n_failed_arm_actions=r['n_failed_arm_actions'], error=r.get('error'),
                responses=sorted((k.stem, pickle.loads(k.read_bytes())[1]) for k in (path.parent/'llm_cache').glob('*.pkl'))))
    rows = []
    for (task, instruction), eps in sorted(groups.items()):
        planners = {e['planner'] for e in eps}
        same_all = len({json.dumps(e['responses']) for e in eps}) == 1
        for e in eps:
            del e['responses']
        rows.append(dict(task=task, instruction=instruction, n=len(eps), same_planner_all_seeds=len(planners) == 1,
                         same_all_llm_responses_all_seeds=same_all, episodes=sorted(eps, key=lambda e: e['seed'])))
        print(f'## {task} | {instruction} | n={len(eps)} | distinct planner outputs={len(planners)} | all LLM responses identical={same_all}')
        for e in sorted(eps, key=lambda e: e['seed']):
            print(f"  s{e['seed']} {e['outcome']:<18} first={e['first']!s:<5} end={e['end']!s:<5} fails={e['n_failed_arm_actions']} {e['subtasks']}"
                  + (f" ERR {e['error'][:80]}" if e['error'] else ''))
    out.write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
