"""Offline evaluation of the pre-execution checks (verify.py) on a program bank: the first-round flags of a
`--verify check` run against the E1 failure labels (stage01/e1_attribution.py output).

Per check: episodes flagged, broken down by label (success = B0 success@end), recall on the labels the check
targets, precision w.r.t. failure and w.r.t. its target labels, false alarms on successful episodes. Every count
is also given in distinct programs (identical bank contents = one program; plan.md: the effective n)."""
import hashlib
import json
import pickle
from collections import defaultdict
from pathlib import Path

import click

TARGET = {'syntax': lambda a: a == 'L-syntax', 'api': lambda a: a == 'L-code', 'dry_run': lambda a: a == 'L-code',
          'undo': lambda a: a == 'L-plan:release-undoes-goal', 'goal': lambda a: a.startswith('L-plan'),
          'ground': lambda a: a == 'L-ground', 'any': lambda a: a.startswith('L-')}
CHECKS = ['syntax', 'api', 'dry_run', 'undo', 'goal', 'ground', 'any']


def program_id(episode):
    """Hash of the episode's whole bank (every LLM request key and response)."""
    items = sorted((p.stem, pickle.loads(p.read_bytes())[1]) for p in (episode / 'llm_cache').glob('*.pkl'))
    return hashlib.sha1(json.dumps(items).encode()).hexdigest()[:12]


@click.command()
@click.argument('check_run', type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option('--attribution', required=True, type=click.Path(exists=True, path_type=Path))
@click.option('--out', required=True, type=click.Path(path_type=Path))
def main(check_run, attribution, out):
    labels = {r['episode']: ('success' if r['end'] else r['attribution']) for r in json.loads(attribution.read_text())['episodes']}
    rows = []
    for path in sorted(check_run.glob('*/verify.json')):
        name = path.parent.name
        rounds = json.loads(path.read_text())
        result = json.loads((path.parent / 'result.json').read_text())
        bank = Path(result['replayed_from'])
        flags = rounds[0]['flags']
        rows.append(dict(episode=name, task=result['task'], label=labels[name], program=program_id(bank),
                         complete=rounds[0]['facts']['complete'], error=rounds[0]['facts']['error'],
                         checks=sorted({f['check'] for f in flags}), flags=flags))
    missing = sorted(set(labels) - {r['episode'] for r in rows})
    assert not missing, f'no verify.json for {missing}'
    for r in rows:
        if r['checks']:
            r['checks'].append('any')
    all_labels = sorted({r['label'] for r in rows}, key=lambda a: (a == 'success', a))
    table = {}
    for c in CHECKS:
        flagged = [r for r in rows if c in r['checks']]
        target = [r for r in rows if r['label'] != 'success' and TARGET[c](r['label'])]
        tp = [r for r in flagged if r['label'] != 'success' and TARGET[c](r['label'])]
        fail = [r for r in flagged if r['label'] != 'success']
        ok = [r for r in flagged if r['label'] == 'success']
        progs = lambda rs: len({r['program'] for r in rs})
        table[c] = dict(flagged=len(flagged), flagged_programs=progs(flagged), target=len(target), target_programs=progs(target),
                        tp=len(tp), tp_programs=progs(tp), flagged_failures=len(fail), false_alarms_on_success=len(ok),
                        false_alarm_programs=progs(ok),
                        recall=len(tp) / len(target) if target else None,
                        precision_failure=len(fail) / len(flagged) if flagged else None,
                        precision_target=len(tp) / len(flagged) if flagged else None,
                        by_label={a: sum(r['label'] == a for r in flagged) for a in all_labels})
    n_label = {a: sum(r['label'] == a for r in rows) for a in all_labels}
    p_label = {a: len({r['program'] for r in rows if r['label'] == a}) for a in all_labels}
    out.write_text(json.dumps(dict(n=len(rows), programs=len({r['program'] for r in rows}), n_label=n_label,
                                   programs_label=p_label, table=table, episodes=rows), indent=1))
    print(f'n={len(rows)} episodes, {len({r["program"] for r in rows})} distinct programs; incomplete dry runs: '
          f'{sum(not r["complete"] for r in rows)}')
    print('| check | flagged (prog) | recall on target | precision vs failure | precision vs target | false alarms on success (prog) | '
          + ' | '.join(all_labels) + ' |')
    print('|---' * (6 + len(all_labels)) + '|')
    print('| n (prog) | | | | | | ' + ' | '.join(f'{n_label[a]} ({p_label[a]})' for a in all_labels) + ' |')
    fmt = lambda x: '-' if x is None else f'{x:.2f}'
    for c in CHECKS:
        t = table[c]
        print(f"| {c} | {t['flagged']} ({t['flagged_programs']}) | {t['tp']}/{t['target']} = {fmt(t['recall'])} | "
              f"{fmt(t['precision_failure'])} | {fmt(t['precision_target'])} | {t['false_alarms_on_success']} ({t['false_alarm_programs']}) | "
              + ' | '.join(str(t['by_label'][a]) for a in all_labels) + ' |')


if __name__ == '__main__':
    main()
