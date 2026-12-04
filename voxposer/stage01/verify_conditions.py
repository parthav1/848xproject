"""Paired comparison of B0 and the verification conditions (abort / repair / self-refine) on the same episodes.

Per condition and task: success@end, undo, programs changed, false repairs (B0 succeeded, program changed,
condition failed), LLM cost: distinct LLM requests per episode (what a live run issues, bank hits included),
live calls and their latency (requests the B0 bank did not hold). Exact McNemar (two-sided binomial on the
discordant pairs) vs B0 and between conditions, with the number of distinct B0 programs among the discordant
episodes (the effective n; identical bank contents = one program)."""
import hashlib
import json
import pickle
from collections import defaultdict
from math import comb
from pathlib import Path

import click
import numpy as np


def mcnemar(b, c):
    """Exact two-sided McNemar p-value for b vs c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def program_id(episode):
    items = sorted((p.stem, pickle.loads(p.read_bytes())[1]) for p in (episode / 'llm_cache').glob('*.pkl'))
    return hashlib.sha1(json.dumps(items).encode()).hexdigest()[:12]


LID_RADIUS_M = 0.115   # half the lid's x extent in the E1 scenes (aabb 0.142-0.371 m)
HELD_Z_M = 0.95        # above the pan rim (~0.87 m) and the lid resting on the pan (~0.83 m)


def lid_instruction_satisfied(r):
    """decisions.md 35 secondary column (manual rule, never merged with success@end): the lid is held up
    (z > HELD_Z_M) or its centre rests outside the pot body (farther than LID_RADIUS_M from its start = pot centre)."""
    i, f = r['initial_object_positions']['saucepan_lid'], r['final_object_positions']['saucepan_lid']
    return f[2] > HELD_Z_M or ((f[0] - i[0]) ** 2 + (f[1] - i[1]) ** 2) ** 0.5 > LID_RADIUS_M


def cluster_bootstrap(es, a, b, pid, n=10000, seed=0):
    """95% CI of the paired success@end difference (b - a) per episode, resampling B0 programs (clusters)."""
    rng = np.random.default_rng(seed)
    clusters = {}
    for e in es:
        clusters.setdefault(pid[e], []).append(int(b[e]['end']) - int(a[e]['end']))
    sums = np.array([sum(v) for v in clusters.values()])
    sizes = np.array([len(v) for v in clusters.values()])
    draws = rng.integers(0, len(sums), size=(n, len(sums)))
    diffs = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def load(run):
    out = {}
    for path in sorted(run.glob('*/result.json')):
        r = json.loads(path.read_text())
        req = json.loads((path.parent / 'llm_requests.json').read_text())
        out[path.parent.name] = dict(task=r['task'], end=bool(r['final_success']), undo=bool(r['undo']), outcome=r['outcome'],
                                     distinct_requests=len({q['key_sha1'] for q in req}), live_calls=r['timing_s']['llm_calls'],
                                     live_llm_s=r['timing_s']['llm'], verify=r.get('verify_summary'),
                                     bank=r.get('replayed_from'), dir=path.parent,
                                     lid_ok=lid_instruction_satisfied(r) if r['task'] == 'TakeLidOffSaucepan' else None)
    return out


@click.command()
@click.option('--b0', 'b0_runs', multiple=True, required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option('--cond', 'conds', multiple=True, required=True, help='name=run_dir')
@click.option('--tasks', default=None, help='Comma-separated task subset (default: all tasks of the B0 runs).')
@click.option('--out', required=True, type=click.Path(path_type=Path))
def main(b0_runs, conds, tasks, out):
    keep = None if tasks is None else set(tasks.split(','))
    b0 = {}
    for run in b0_runs:
        b0.update({e: r for e, r in load(run).items() if keep is None or r['task'] in keep})
    runs = {name: {e: r for e, r in load(Path(d)).items() if keep is None or r['task'] in keep}
            for name, d in (c.split('=', 1) for c in conds)}
    for name, eps in runs.items():
        assert set(eps) == set(b0), f'{name}: episodes differ from B0 ({len(eps)} vs {len(b0)})'
        for e, r in eps.items():
            assert Path(r['bank']).name == e, (name, e, r['bank'])   # replayed from this episode's bank (B0's or a condition's)
    pid = {e: program_id(r['dir']) for e, r in b0.items()}
    tasks = sorted({r['task'] for r in b0.values()})
    summary = dict(n=len(b0), b0_programs=len(set(pid.values())), conditions={})
    rows = {'B0': b0, **runs}
    for name, eps in rows.items():
        per = {}
        for t in tasks + ['ALL']:
            es = [e for e in b0 if t == 'ALL' or b0[e]['task'] == t]
            c = [eps[e] for e in es]
            changed = [e for e in es if name != 'B0' and eps[e]['verify']['changed']]
            false_rep = [e for e in changed if b0[e]['end'] and not eps[e]['end']]
            per[t] = dict(n=len(es), programs=len({pid[e] for e in es}), success_end=sum(x['end'] for x in c),
                          lid_instruction_satisfied=sum(bool(x['lid_ok']) for x in c),
                          undo=sum(x['undo'] for x in c), flagged=sum(bool(x['verify'] and x['verify']['flagged_initial']) for x in c),
                          changed=len(changed), changed_on_b0_success=sum(b0[e]['end'] for e in changed),
                          false_repairs=len(false_rep), fixed=sum(not b0[e]['end'] and eps[e]['end'] for e in es),
                          distinct_requests=sum(x['distinct_requests'] for x in c) / len(c),
                          live_calls=sum(x['live_calls'] for x in c), live_llm_s=sum(x['live_llm_s'] for x in c))
        summary['conditions'][name] = per
    tests = {}
    pairs = [('B0', n) for n in runs] + [(a, b) for i, a in enumerate(runs) for b in list(runs)[i + 1:]]
    for a, b in pairs:
        for t in tasks + ['ALL']:
            es = [e for e in b0 if t == 'ALL' or b0[e]['task'] == t]
            only_a = [e for e in es if rows[a][e]['end'] and not rows[b][e]['end']]
            only_b = [e for e in es if rows[b][e]['end'] and not rows[a][e]['end']]
            tests[f'{a} vs {b} | {t}'] = dict(only_a=len(only_a), only_b=len(only_b), p=mcnemar(len(only_a), len(only_b)),
                                              discordant_programs=len({pid[e] for e in only_a + only_b}),
                                              programs=len({pid[e] for e in es}),
                                              diff=(sum(rows[b][e]['end'] for e in es) - sum(rows[a][e]['end'] for e in es)) / len(es),
                                              cluster_bootstrap_ci=cluster_bootstrap(es, rows[a], rows[b], pid))
    summary['mcnemar'] = tests
    out.write_text(json.dumps(summary, indent=1))
    names = list(rows)
    print(f"n = {len(b0)} episodes, {summary['b0_programs']} distinct B0 programs")
    print('| task | n (prog) | ' + ' | '.join(f'{n} @end' for n in names) + ' | ' + ' | '.join(f'{n} undo' for n in names) + ' |')
    print('|---' * (2 + 2 * len(names)) + '|')
    for t in tasks + ['ALL']:
        p = summary['conditions']['B0'][t]
        print(f"| {t} | {p['n']} ({p['programs']}) | " + ' | '.join(str(summary['conditions'][n][t]['success_end']) for n in names)
              + ' | ' + ' | '.join(str(summary['conditions'][n][t]['undo']) for n in names) + ' |')
    print()
    print('| condition | flagged | changed | changed on B0 success | false repairs | fixed | distinct LLM requests/ep | live calls | live LLM s |')
    print('|---|---|---|---|---|---|---|---|---|')
    for n in names:
        p = summary['conditions'][n]['ALL']
        print(f"| {n} | {p['flagged']} | {p['changed']} | {p['changed_on_b0_success']} | {p['false_repairs']} | {p['fixed']} | "
              f"{p['distinct_requests']:.1f} | {p['live_calls']} | {p['live_llm_s']:.0f} |")
    print()
    for k, v in tests.items():
        if v['only_a'] or v['only_b'] or k.endswith('ALL'):
            print(f"{k}: {v['only_a']} vs {v['only_b']} discordant ({v['discordant_programs']} of {v['programs']} programs), exact McNemar p = {v['p']:.4f}, "
                  f"diff {v['diff']:+.3f}, program-cluster bootstrap 95% CI [{v['cluster_bootstrap_ci'][0]:+.3f}, {v['cluster_bootstrap_ci'][1]:+.3f}]")


if __name__ == '__main__':
    main()
