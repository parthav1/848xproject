"""Per-task E1 table from one or more run dirs: success@first, success@end, undo, outcomes, failed
arm actions, LLM calls/latency, sim time. 95% Wilson intervals. Episodes without result.json are
listed as no_result and excluded from the rates (never counted as failures)."""
import json
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path

import click


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k/n
    centre = (p + z*z/(2*n))/(1 + z*z/n)
    half = z*sqrt(p*(1-p)/n + z*z/(4*n*n))/(1 + z*z/n)
    return (round(centre-half, 3), round(centre+half, 3))


@click.command()
@click.argument('runs', nargs=-1, required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option('--out', type=click.Path(path_type=Path), required=True)
def main(runs, out):
    by_task, missing = defaultdict(list), []
    for run in runs:
        for episode in sorted(p.parent for p in run.glob('*/exit_code.txt')):
            if not (episode/'result.json').exists():
                missing.append(str(episode))
                continue
            r = json.loads((episode/'result.json').read_text())
            r['_dir'] = str(episode)
            by_task[r['task']].append(r)
    table = {}
    for task, rs in sorted(by_task.items()):
        scored = [r for r in rs if r['outcome'] != 'setup_error']
        n = len(scored)
        first = sum(r['success_ever'] for r in scored)
        end = sum(bool(r['final_success']) for r in scored)
        undo = sum(r['undo'] for r in scored)
        calls = [r['timing_s']['llm_calls'] for r in scored]
        tokens = [json.loads((Path(r['_dir'])/'language_calls.json').read_text()) if (Path(r['_dir'])/'language_calls.json').exists() else [] for r in scored]
        llm_s = [r['timing_s']['llm'] for r in scored]
        table[task] = dict(n=n, setup_errors=len(rs)-n,
                           success_first=first, success_first_ci=wilson(first, n),
                           success_end=end, success_end_ci=wilson(end, n),
                           undo=undo, outcomes=dict(Counter(r['outcome'] for r in scored)),
                           success_end_collision_free=sum(bool(r['final_success']) and not r['collision'] for r in scored),
                           prompt_tokens_mean=round(sum(c['usage']['prompt_tokens'] for t in tokens for c in t)/n) if n else None,
                           completion_tokens_mean=round(sum(c['usage']['completion_tokens'] for t in tokens for c in t)/n) if n else None,
                           episodes_with_failed_arm_actions=sum(r['n_failed_arm_actions'] > 0 for r in scored),
                           failed_arm_actions=sum(r['n_failed_arm_actions'] for r in scored),
                           llm_calls_mean=round(sum(calls)/n, 2) if n else None,
                           llm_s_mean=round(sum(llm_s)/n, 2) if n else None,
                           llm_s_per_call=round(sum(llm_s)/sum(calls), 3) if sum(calls) else None,
                           sim_time_s_mean=round(sum(r['sim_time_s'] for r in scored)/n, 1) if n else None,
                           sim_time_s_max=round(max(r['sim_time_s'] for r in scored), 1) if n else None)
    out.write_text(json.dumps(dict(runs=[str(r) for r in runs], no_result=missing, tasks=table), indent=2))
    cols = ['n', 'success_first', 'success_end', 'undo', 'success_end_collision_free', 'episodes_with_failed_arm_actions',
            'llm_calls_mean', 'llm_s_mean', 'llm_s_per_call', 'prompt_tokens_mean', 'completion_tokens_mean', 'sim_time_s_mean', 'sim_time_s_max']
    print('task\t' + '\t'.join(cols) + '\toutcomes')
    for task, row in table.items():
        print(task + '\t' + '\t'.join(str(row[c]) for c in cols) + '\t' + json.dumps(row['outcomes']))
    print('no_result:', len(missing))


if __name__ == '__main__':
    main()
