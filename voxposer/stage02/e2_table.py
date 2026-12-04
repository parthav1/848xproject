"""E2a table, case validity and retention decisions from E2 run dirs (episode names from make_e2_suite.py).

Case validity (plan.md 4.6), per (task, seed, family, level):
  fired     every event of the level happened in the episode (perturbations.json has one record per event)
  valid     every event record says valid (displacement > 2 cm, plausibility checks, hood occlusion real, ...)
  solvable  the --family-oracle episode of the case (B0 replay up to the event, then RLBench's waypoints) succeeds
Rates use the episodes whose own events fired and were valid and whose case is solvable; the others are
counted in `excluded` and listed, never replaced.

Effective sample size: episodes of one cell share programs (E1 groups replay the same cached program on
several seeds). k = distinct programs (sha1 of the set of LLM responses in the replayed bank); ESS = n / (1 + (m - 1) ICC)
with m = n / k and the one-way ANOVA ICC of success@end over programs (clipped at 0); `None` when every episode
has the same outcome (ICC undefined).

Retention (plan.md E2a): retain if B1 success@end < 80% on at least one level; harden once if B1 >= 90% on both
levels; otherwise drop ("periodic refresh suffices"). For the obstacle family the rate is collision-free success
(success@end without a physical collision, EVAL_PROTOCOL), since a success through the obstacle is not one.

python stage02/e2_table.py RUN... --out table.json
"""
import hashlib
import json
from collections import defaultdict
from math import sqrt
from pathlib import Path

import click


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(centre - half, 3), round(centre + half, 3))


def program_id(source):
    """sha1 over the set of LLM responses in the replayed bank (DiskCache files hold (request, response)); the
    requests are left out, so paraphrases that produced the same code are one program."""
    import pickle
    responses = sorted({json.dumps(pickle.loads(f.read_bytes())[1]) for f in (Path(source) / 'llm_cache').iterdir()})
    return hashlib.sha1(json.dumps(responses).encode()).hexdigest()[:10]


def ess(outcomes_by_program):
    groups = [g for g in outcomes_by_program.values() if g]
    n = sum(len(g) for g in groups)
    k = len(groups)
    values = [v for g in groups for v in g]
    if len(set(values)) <= 1:
        return None
    if k == 1:
        return 1.0
    mean = sum(values) / n
    m0 = (n - sum(len(g) ** 2 for g in groups) / n) / (k - 1)
    msb = sum(len(g) * (sum(g) / len(g) - mean) ** 2 for g in groups) / (k - 1)
    msw = sum((v - sum(g) / len(g)) ** 2 for g in groups for v in g) / (n - k) if n > k else 0.
    icc = max(0., (msb - msw) / (msb + (m0 - 1) * msw)) if msb + (m0 - 1) * msw > 0 else 1.
    return round(n / (1 + (n / k - 1) * icc), 1)


def parse(name):
    """<task>_s<seed>_p<p>_<case>_<method>, or ..._<case>_oracle_b0; a case may contain '_' (obstacle_farA)."""
    parts = name.split('_')
    if name.endswith('_oracle_b0'):
        return parts[0], int(parts[1][1:]), '_'.join(parts[3:-2]), 'oracle'
    return parts[0], int(parts[1][1:]), '_'.join(parts[3:-1]), parts[-1]


@click.command()
@click.argument('runs', nargs=-1, required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option('--out', required=True, type=click.Path(path_type=Path))
def main(runs, out):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    episodes, missing = {}, []
    for run in runs:
        for d in sorted(p.parent for p in run.glob('*/exit_code.txt')):
            if not (d / 'result.json').exists():
                missing.append(str(d))
                continue
            episodes[parse(d.name)] = (d, json.loads((d / 'result.json').read_text()))
    solvable = {}
    for (task, seed, case, method), (d, r) in episodes.items():
        if method == 'oracle' and 'oracle' not in r:   # the B0 replay never reached the level's last event
            solvable[(task, seed, case)] = dict(success=False, error=f'event not reached ({r["outcome"]})',
                                                events_valid=[e.get('valid') for e in r['perturbations'] or []])
        elif method == 'oracle':
            solvable[(task, seed, case)] = dict(success=bool(r['oracle']['success']), error=r['oracle']['error'],
                                                events_valid=[e.get('valid') for e in r['perturbations']])
    cells = defaultdict(list)
    excluded = []
    for (task, seed, case, method), (d, r) in sorted(episodes.items()):
        if method == 'oracle':
            continue
        family, level = (case[:-1], case[-1]) if case != 'none' else ('none', '-')
        if family != 'none':
            from perturbations import FAMILIES
            n_events = len(FAMILIES[task][family][level])
            records = r['perturbations'] or []
            fired = len(records) == n_events
            valid = fired and all(e.get('valid') is True for e in records)
            oracle = solvable.get((task, seed, case))
            ok = valid and (n_events == 0 or (oracle is not None and oracle['success']))
            if not ok:
                excluded.append(dict(episode=d.name, fired=fired, valid=valid, oracle=oracle, outcome=r['outcome'],
                                     records=[{k: e.get(k) for k in ('phase', 'action', 'valid', 'reason', 'plausible')}
                                              for e in records]))
                continue
        cells[(task, family, level, method)].append((d, r))
    table = []
    for (task, family, level, method), rs in sorted(cells.items()):
        n = len(rs)
        end = sum(bool(r['final_success']) for _, r in rs)
        cf = sum(bool(r['final_success']) and not r['collision'] for _, r in rs)
        by_program = defaultdict(list)
        for _, r in rs:
            by_program[program_id(r['replayed_from'])].append(int(bool(r['final_success'])))
        table.append(dict(task=task, family=family, level=level, method=method, n=n, success_end=end,
                          rate=round(end / n, 3), ci=wilson(end, n), collision_free=cf, cf_rate=round(cf / n, 3),
                          cf_ci=wilson(cf, n), programs=len(by_program), ess=ess(by_program),
                          success_first=sum(r['success_ever'] for _, r in rs),
                          collision=sum(r['collision'] for _, r in rs),
                          outcomes={o: sum(r['outcome'] == o for _, r in rs) for o in sorted({r['outcome'] for _, r in rs})}))
    retention = {}
    for task, family in sorted({(t['task'], t['family']) for t in table if t['family'] != 'none'}):
        key = 'cf_rate' if family.startswith('obstacle') else 'rate'
        b1 = {t['level']: t[key] for t in table if (t['task'], t['family'], t['method']) == (task, family, 'b1')}
        if set(b1) != {'A', 'B'}:
            retention[f'{task}/{family}'] = dict(b1=b1, decision='incomplete')
            continue
        decision = 'retain' if min(b1.values()) < 0.8 else 'harden' if min(b1.values()) >= 0.9 else \
            'drop (periodic refresh suffices)'
        retention[f'{task}/{family}'] = dict(b1=b1, metric=key, decision=decision)
    out.write_text(json.dumps(dict(table=table, retention=retention, excluded=excluded, missing=missing,
                                   oracle=[dict(task=k[0], seed=k[1], case=k[2], **v) for k, v in sorted(solvable.items())]),
                              indent=1))
    print(f'{"task":16s} {"family":13s} lvl {"method":6s} {"n":>3s} {"@end":>4s} {"rate":>5s} {"CI":15s} {"cf":>3s} {"k":>2s} {"ess":>5s} coll outcomes')
    for t in table:
        print(f'{t["task"][:16]:16s} {t["family"]:13s} {t["level"]:3s} {t["method"]:6s} {t["n"]:3d} {t["success_end"]:4d} '
              f'{t["rate"]:5.2f} {str(t["ci"]):15s} {t["collision_free"]:3d} {t["programs"]:2d} {str(t["ess"]):>5s} {t["collision"]:4d} {t["outcomes"]}')
    for k, v in retention.items():
        print('retention', k, v)
    reasons = defaultdict(int)
    for e in excluded:
        why = 'not fired' if not e['fired'] else 'event invalid' if not e['valid'] else 'oracle failed' \
            if e['oracle'] is not None else 'no oracle episode'
        reasons[(parse(e['episode'])[2], why)] += 1
    print('excluded by (case, reason):', dict(reasons))
    print(f'excluded {len(excluded)}, missing {len(missing)}, oracle cases {len(solvable)} '
          f'(solvable {sum(v["success"] for v in solvable.values())})')


if __name__ == '__main__':
    main()
