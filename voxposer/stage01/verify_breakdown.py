"""Breakdown of a verification condition run against B0: planner re-queries, fix rate per initial check,
residual flags, and the execution-noise floor (B0-vs-condition discordance on unflagged, unchanged programs)."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import click


@click.command()
@click.option('--b0', 'b0_runs', multiple=True, required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option('--cond', required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option('--tasks', default=None)
def main(b0_runs, cond, tasks):
    keep = None if tasks is None else set(tasks.split(','))
    b0 = {p.parent.name: json.loads(p.read_text()) for run in b0_runs for p in run.glob('*/result.json')}
    rows = []
    for p in sorted(cond.glob('*/result.json')):
        r = json.loads(p.read_text())
        if keep is not None and r['task'] not in keep:
            continue
        v = json.loads((p.parent / 'verify.json').read_text())
        rows.append(dict(e=p.parent.name, task=r['task'], end=bool(r['final_success']), b0=bool(b0[p.parent.name]['final_success']),
                         requeries=len(v) - 1, checks=sorted({f['check'] for f in v[0]['flags']}),
                         residual=sorted({f['check'] for f in v[-1]['flags']}), changed=r['verify_summary']['changed']))
    print('n', len(rows), '| planner re-queries per episode', dict(Counter(r['requeries'] for r in rows)),
          '| total', sum(r['requeries'] for r in rows))
    flagged = [r for r in rows if r['checks']]
    print('flagged', len(flagged), 'changed', sum(r['changed'] for r in flagged), 'still flagged after the last round',
          sum(bool(r['residual']) for r in flagged))
    by = defaultdict(list)
    for r in flagged:
        for c in r['checks']:
            by[c].append(r)
    for c, rs in sorted(by.items()):
        print(f'  initial check {c}: n={len(rs)} B0 success={sum(r["b0"] for r in rs)} condition success={sum(r["end"] for r in rs)} '
              f'changed={sum(r["changed"] for r in rs)} residual flag={sum(bool(r["residual"]) for r in rs)}')
    same = [r for r in rows if not r['checks'] and not r['changed']]
    print('noise floor (unflagged, unchanged): n', len(same), 'B0-only success', sum(r['b0'] and not r['end'] for r in same),
          'condition-only success', sum(r['end'] and not r['b0'] for r in same),
          [r['e'] for r in same if r['b0'] != r['end']])
    unflagged_changed = [r for r in rows if not r['checks'] and r['changed']]
    print('unflagged but changed (self-refine edits correct-looking programs):', len(unflagged_changed),
          'B0 success', sum(r['b0'] for r in unflagged_changed), 'condition success', sum(r['end'] for r in unflagged_changed))


if __name__ == '__main__':
    main()
