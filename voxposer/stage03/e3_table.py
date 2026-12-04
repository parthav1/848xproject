"""E3 table: methods x families x levels on E3 run dirs (episode names <bank>_s<seed>_p<p>_<case>_<method>).

Validity as in stage02/e2_table.py: an episode counts if its own events fired and were valid and the case's
--family-oracle episode succeeded (oracle episodes are named ..._<case>_oracle_b0 in the same runs).

Per (family, level, method): success@end, undo, collision-free success (EVAL_PROTOCOL), and from h1's
recovery_metrics.episode_metrics (methods with decisions.jsonl): wrong-recovery rate (first non-T0 tier after the
event vs the event's required_tier), recovery time, valid sub-tasks re-executed per recovery; false stops on
T0 levels (any non-T0 decision or LLM re-query after the event); LLM calls and live LLM seconds per episode.

Statistics, clustered by bank program (sha1 of the replayed bank's LLM responses):
  * program-cluster bootstrap 95% CI of each rate and of the paired difference ours - other (resampling programs);
  * exact McNemar on episode pairs (same bank episode, seed, case) and on program-majority outcomes.
E3b support test (plan.md E3b) is printed at the end; it uses success@end (collision-free for obstacle families).

python stage03/e3_table.py RUN... --out table.json
"""
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import click
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'stage02'))
from e2_table import program_id  # noqa: E402
from recovery_metrics import episode_metrics  # noqa: E402

METHODS = ['b0', 'b1', 'b2', 'b3', 'b4a', 'b4b', 'ours', 'ours_boundary']


def parse(name):
    """<bank>_s<seed>_p<p>_<case>_<method> or ..._<case>_oracle_b0; method names may contain '_'."""
    parts = name.split('_')
    if name.endswith('_oracle_b0'):
        return parts[0], int(parts[1][1:]), '_'.join(parts[3:-2]), 'oracle'
    for k in (2, 1):
        if '_'.join(parts[-k:]) in METHODS:
            return parts[0], int(parts[1][1:]), '_'.join(parts[3:-k]), '_'.join(parts[-k:])
    raise ValueError(name)


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def cluster_ci(values_by_program, n=10000, seed=0):
    """95% bootstrap CI of the pooled mean, resampling programs."""
    sums = np.array([sum(v) for v in values_by_program.values()], dtype=float)
    sizes = np.array([len(v) for v in values_by_program.values()], dtype=float)
    if len(sums) == 0:
        return None
    draws = np.random.default_rng(seed).integers(0, len(sums), size=(n, len(sums)))
    means = sums[draws].sum(1) / sizes[draws].sum(1)
    return [round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)]


def ok(r, family):
    return bool(r['final_success']) and (not r['collision'] if family.startswith('obstacle') else True)


@click.command()
@click.argument('runs', nargs=-1, required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option('--out', required=True, type=click.Path(path_type=Path))
def main(runs, out):
    from perturbations import FAMILIES
    episodes, missing = {}, []
    for run in runs:
        for d in sorted(p.parent for p in run.glob('*/exit_code.txt')):
            if not (d / 'result.json').exists():
                missing.append(str(d))
                continue
            episodes[parse(d.name)] = (d, json.loads((d / 'result.json').read_text()))
    solvable = {}
    for (bank, seed, case, method), (d, r) in episodes.items():
        if method == 'oracle':
            solvable[(bank, seed, case)] = bool(r.get('oracle', {}).get('success', False))
    rows, excluded = {}, []
    for (bank, seed, case, method), (d, r) in sorted(episodes.items()):
        if method == 'oracle':
            continue
        family, level = (case[:-1], case[-1]) if case != 'none' else ('none', '-')
        if family != 'none':
            events = FAMILIES[r['task']][family][level]
            records = r['perturbations'] or []
            fired = len(records) == len(events)
            valid = fired and all(e.get('valid') is True for e in records)
            solved = not events or solvable.get((bank, seed, case), False)
            if not (valid and solved):
                excluded.append(dict(episode=d.name, fired=fired, valid=valid, solvable=solved, outcome=r['outcome']))
                continue
        m = episode_metrics(d) if (d / 'decisions.jsonl').exists() else None
        after = [x for x in (r['perturbations'] or [])][:1]
        t0_level = bool(after) and after[0]['required_tier'] == 'T0'
        false_stop = None
        if t0_level and m is not None:
            false_stop = bool([x for x in m['recoveries'] if x['t_sim'] >= after[0]['t_sim']]) or m['requeries'] > 0
        rows[(bank, seed, family, level, method)] = dict(
            dir=str(d), program=program_id(r['replayed_from']) if r['replayed_from'] else program_id(d),
            ok=ok(r, family), end=bool(r['final_success']), undo=bool(r['undo']), cf=bool(r['final_success']) and not r['collision'],
            outcome=r['outcome'], llm_calls=r['timing_s']['llm_calls'], llm_s=r['timing_s']['llm'],
            wrong=None if m is None or 'wrong_recovery' not in m else m['wrong_recovery'],
            first_tier=None if m is None else m.get('first_tier_after_change'),
            required=after[0]['required_tier'] if after else None,
            recovery_time=None if m is None else m.get('recovery_time_s'),
            reexec=None if m is None else [x['valid_reexecuted'] for x in m['recoveries']],
            requeries=None if m is None else m['requeries'], false_stop=false_stop)
    cells = defaultdict(list)
    for (bank, seed, family, level, method), v in rows.items():
        cells[(family, level, method)].append(((bank, seed), v))
    table = []
    for (family, level, method), vs in sorted(cells.items()):
        by_prog = defaultdict(list)
        for _, v in vs:
            by_prog[v['program']].append(int(v['ok']))
        n = len(vs)
        wrong = [v['wrong'] for _, v in vs if v['wrong'] is not None]
        fs = [v['false_stop'] for _, v in vs if v['false_stop'] is not None]
        rt = [v['recovery_time'] for _, v in vs if v['recovery_time'] is not None]
        rx = [x for _, v in vs if v['reexec'] for x in v['reexec']]
        table.append(dict(family=family, level=level, method=method, n=n, programs=len(by_prog),
                          ok=sum(v['ok'] for _, v in vs), rate=round(sum(v['ok'] for _, v in vs) / n, 3),
                          ci_program=cluster_ci(by_prog), undo=sum(v['undo'] for _, v in vs),
                          cf=sum(v['cf'] for _, v in vs),
                          wrong_recovery=None if not wrong else f'{sum(wrong)}/{len(wrong)}',
                          false_stop=None if not fs else f'{sum(fs)}/{len(fs)}',
                          recovery_time_s=None if not rt else round(float(np.median(rt)), 2),
                          reexecuted_per_recovery=None if not rx else round(float(np.mean(rx)), 2),
                          llm_calls_mean=round(float(np.mean([v['llm_calls'] for _, v in vs])), 2),
                          llm_s_mean=round(float(np.mean([v['llm_s'] for _, v in vs])), 2),
                          outcomes={o: sum(v['outcome'] == o for _, v in vs) for o in sorted({v['outcome'] for _, v in vs})}))
    # paired tests: ours vs every other method, same (bank, seed, family, level)
    tests = []
    for family, level in sorted({(f, l) for f, l, _ in cells}):
        ours = dict(cells.get((family, level, 'ours'), []))
        for method in METHODS:
            if method == 'ours' or (family, level, method) not in cells:
                continue
            other = dict(cells[(family, level, method)])
            keys = sorted(set(ours) & set(other))
            if not keys:
                continue
            b = sum(ours[k]['ok'] and not other[k]['ok'] for k in keys)
            c = sum(other[k]['ok'] and not ours[k]['ok'] for k in keys)
            progs = defaultdict(list)
            for k in keys:
                progs[ours[k]['program']].append((ours[k]['ok'], other[k]['ok']))
            pb = sum(np.mean([a for a, _ in v]) > .5 and not np.mean([o for _, o in v]) > .5 for v in progs.values())
            pc = sum(np.mean([o for _, o in v]) > .5 and not np.mean([a for a, _ in v]) > .5 for v in progs.values())
            diffs = defaultdict(list)
            for k in keys:
                diffs[ours[k]['program']].append(int(ours[k]['ok']) - int(other[k]['ok']))
            tests.append(dict(family=family, level=level, other=method, pairs=len(keys), ours_only=b, other_only=c,
                              p_episode=round(mcnemar(b, c), 4), programs=len(progs), prog_ours_only=int(pb),
                              prog_other_only=int(pc), p_program=round(mcnemar(int(pb), int(pc)), 4),
                              diff=round((b - c) / len(keys), 3), diff_ci_program=cluster_ci(diffs)))
    out.write_text(json.dumps(dict(table=table, tests=tests, excluded=excluded, missing=missing), indent=1))
    hdr = (f'{"family":13s} lvl {"method":13s} {"n":>3s} {"k":>2s} {"ok":>3s} {"rate":>5s} {"prog-CI":15s} {"undo":>4s} {"cf":>3s} '
           f'{"wrong":>6s} {"fstop":>6s} {"rec_t":>5s} {"reex":>4s} {"llm":>5s} {"llm_s":>5s} outcomes')
    print(hdr)
    for t in table:
        print(f'{t["family"]:13s} {t["level"]:3s} {t["method"]:13s} {t["n"]:3d} {t["programs"]:2d} {t["ok"]:3d} {t["rate"]:5.2f} '
              f'{str(t["ci_program"]):15s} {t["undo"]:4d} {t["cf"]:3d} {str(t["wrong_recovery"]):>6s} {str(t["false_stop"]):>6s} '
              f'{str(t["recovery_time_s"]):>5s} {str(t["reexecuted_per_recovery"]):>4s} {t["llm_calls_mean"]:5.2f} {t["llm_s_mean"]:5.1f} {t["outcomes"]}')
    print('\nours vs other (paired): family lvl other pairs ours-only other-only p_ep | programs p_prog | diff [program CI]')
    for t in tests:
        print(f'  {t["family"]:13s} {t["level"]} {t["other"]:13s} {t["pairs"]:3d} {t["ours_only"]:3d} {t["other_only"]:3d} {t["p_episode"]:.3f} | '
              f'{t["programs"]:2d} {t["p_program"]:.3f} | {t["diff"]:+.2f} {t["diff_ci_program"]}')
    # E3b support test (plan.md section 7 E3b)
    rate = {(t['family'], t['level'], t['method']): t for t in table}
    print('\nE3b support test:')
    slip = [t for t in tests if t['family'] == 'slip' and t['level'] == 'B' and t['other'] == 'b1']
    print('  (1) ours > B1 on slip B (McNemar p < 0.05):', slip and (slip[0]['ours_only'] > slip[0]['other_only'] and slip[0]['p_episode'] < .05), slip)
    pert = [(f, l) for f, l, m in rate if m == 'ours' and f != 'none']
    within = all(rate[(f, l, 'ours')]['rate'] >= rate[(f, l, 'b2')]['rate'] - .05 for f, l in pert if (f, l, 'b2') in rate)
    calls_o = sum(rate[(f, l, 'ours')]['llm_calls_mean'] * rate[(f, l, 'ours')]['n'] for f, l in pert)
    calls_b2 = sum(rate[(f, l, 'b2')]['llm_calls_mean'] * rate[(f, l, 'b2')]['n'] for f, l in pert if (f, l, 'b2') in rate)
    print(f'  (2) ours within 5 points of B2 on every family level: {within}; LLM calls ours {calls_o:.0f} vs B2 {calls_b2:.0f} '
          f'(>= 50% fewer: {calls_o <= .5 * calls_b2})')
    beats = defaultdict(set)
    for t in tests:
        if t['other'] in ('b4a', 'b4b') and t['ours_only'] > t['other_only']:
            beats[t['other']].add(t['family'])
    for f, l, m in rate:
        if m == 'ours':
            for b4 in ('b4a', 'b4b'):
                o, x = rate[(f, l, m)], rate.get((f, l, b4))
                if x and o['wrong_recovery'] and x['wrong_recovery']:
                    wo, no = map(int, o['wrong_recovery'].split('/'))
                    wx, nx = map(int, x['wrong_recovery'].split('/'))
                    if wo / no < wx / nx:
                        beats[b4].add(f)
    print('  (3) families where ours beats B4a / B4b on success@end or wrong-recovery rate:', {k: sorted(v) for k, v in beats.items()},
          '-> need >= 2 for each')
    print(f'excluded {len(excluded)}, missing {len(missing)}')


if __name__ == '__main__':
    main()
