"""Per-episode metrics of --method runs (plan.md section 3), from result.json, decisions.jsonl and the
evaluator's perturbations.json. `python recovery_metrics.py <run_dir>` writes <episode>/metrics.json and
prints one row per episode. Definitions:
  recoveries               non-T0 decisions; a B4 abort counts once, with the tier of its ladder rung
  valid_reexecuted         per recovery: sub-tasks started after it (until the next recovery) whose text was
                           in the decision's `valid_completed` list (shared validity predicate: effects hold)
  decision_latency_wall_s  per recovery: wall time from the decision to the next sub-task start / skip / end
  recovery_time_s          sim time from the perturbation until every effect that held at the last check
                           before it holds again (None if never, or if no effect held)
  first_tier_after_change  tier of the first recovery after the perturbation (T0 if none); compared with
                           the evaluator label `required_tier` for the wrong-recovery rate
"""
import json
import sys
from pathlib import Path


def episode_metrics(directory):
    result = json.loads((directory / 'result.json').read_text())
    records = [json.loads(line) for line in (directory / 'decisions.jsonl').read_text().splitlines()]
    perturbations = json.loads((directory / 'perturbations.json').read_text()) \
        if (directory / 'perturbations.json').exists() else []
    recoveries = []
    for i, r in enumerate(records):
        if r['kind'] != 'decision' or r['tier'] == 'T0':
            continue
        tier = r['tier']
        if r['action'] == 'abort_attempt':
            ladder = next((x for x in records[i + 1:] if x['kind'] == 'ladder'), None)
            tier = 'stop' if ladder is None else ladder['tier']
        valid, reexecuted, latency = list(r['valid_completed']), 0, None
        for x in records[i + 1:]:
            if x['kind'] == 'decision' and x['tier'] != 'T0':
                break
            if latency is None and x['kind'] in ('subtask_start', 'subtask_skip', 'episode_end'):
                latency = x['t_wall'] - r['t_wall']
            if x['kind'] == 'subtask_start' and x['text'] in valid:
                valid.remove(x['text'])
                reexecuted += 1
        recoveries.append(dict(t_sim=r['t_sim'], phase=r['phase'], tier=tier, action=r['action'],
                               valid_reexecuted=reexecuted, decision_latency_wall_s=latency))
    metrics = dict(method=result['method'], perturb=result['perturb'], outcome=result['outcome'],
                   success_end=result['final_success'], success_first=result['success_ever'],
                   undo=bool(result['success_ever'] and not result['final_success']),
                   llm_calls=result['timing_s']['llm_calls'], llm_s=result['timing_s']['llm'],
                   program_wall_s=result['timing_s']['program'],
                   requeries=sum(r['kind'] == 'requery' for r in records),
                   acquisitions=sum(r['kind'] == 'primitive' and r['name'] == 'acquire' for r in records),
                   subtask_starts=sum(r['kind'] == 'subtask_start' for r in records),
                   subtask_skips=sum(r['kind'] == 'subtask_skip' for r in records),
                   recoveries=recoveries,
                   stop=next(r['stop'] for r in records if r['kind'] == 'episode_end')
                   if records[-1]['kind'] == 'episode_end' else 'no episode_end record')
    if perturbations:
        p = perturbations[0]
        checks = [r for r in records if r['kind'] == 'check']
        before = [c for c in checks if c['t_sim'] <= p['t_sim']]
        held = [k for k, v in before[-1]['effects'].items() if v is True] if before else []
        restored = next((c['t_sim'] for c in checks if c['t_sim'] > p['t_sim']
                         and all(c['effects'].get(k) is True for k in held)), None)
        first = next((r['tier'] for r in recoveries if r['t_sim'] >= p['t_sim']), 'T0')
        metrics.update(perturbation_valid=p['valid'], required_tier=p['required_tier'],
                       first_tier_after_change=first, wrong_recovery=first != p['required_tier'],
                       recovery_time_s=None if not held or restored is None else restored - p['t_sim'])
    return metrics


def main(run_dir):
    for directory in sorted(Path(run_dir).iterdir()):
        if not (directory / 'decisions.jsonl').exists() or not (directory / 'result.json').exists():
            continue
        m = episode_metrics(directory)
        (directory / 'metrics.json').write_text(json.dumps(m, indent=2))
        tiers = ' '.join(f'{r["phase"]}:{r["tier"]}({r["valid_reexecuted"]})' for r in m['recoveries']) or '-'
        print(f'{directory.name:44s} {m["method"]:13s} {m["outcome"]:13s} undo={int(m["undo"])} '
              f'llm={m["llm_calls"]:2d} requery={m["requeries"]} starts={m["subtask_starts"]} '
              f'skips={m["subtask_skips"]} first={m.get("first_tier_after_change", "-")} '
              f'need={m.get("required_tier", "-")} rec_t={m.get("recovery_time_s")} tiers[valid re-run]={tiers}')


if __name__ == '__main__':
    main(sys.argv[1])
