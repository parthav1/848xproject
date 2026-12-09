"""Combine official terminal scores and identify the source for each of the ten task counts."""
import argparse
import csv
import json
from pathlib import Path


STATES = range(25, 50)
SKILLS = {2: 'bowl', 4: 'plate_drawer', 6: 'bowl', 7: 'stove', 9: 'rack'}


def native_scores(path: Path, task: int, skill: str = '') -> list[dict]:
    result = json.loads(path.read_text())
    details = result['perturbations']['task']['task_details']
    if (result['suite'], result['num_trials'], result['trial_offset'], len(details)) != ('goal', 25, 25, 1):
        raise ValueError(f'Unexpected evaluation protocol in {path}')
    data = details[0]
    if data['task_id'] != task or len(data['trial_meta']) != 25 or 'error' in data:
        raise ValueError(f'Incomplete task in {path}')
    if data['trials'] != [m['success'] for m in data['trial_meta']]:
        raise ValueError(f'Conflicting scores in {path}')
    rows = []
    for i, meta in enumerate(data['trial_meta']):
        if type(meta['success']) is not bool or meta['trial'] != i:
            raise ValueError(f'Invalid trial {i} in {path}')
        if skill and (meta.get('visual_skill') != skill or meta.get('n_llm_calls') != 0):
            raise ValueError(f'Unexpected controller on trial {i} in {path}')
        if not skill and ('visual_skill' in meta or result.get('visual_skills')):
            raise ValueError(f'Expected the original Qwen path in {path}')
        # SPARK starts its step counter after the ten initial settling controls.
        controls = meta['sim_steps'] + 10
        if not 10 <= controls <= 2000:
            raise ValueError(f'Invalid native control count on trial {i} in {path}')
        rows.append(dict(task=task, state=i+25, success=meta['success'],
                         source='new native visual skill' if skill else 'new native Qwen',
                         controls=controls, llm_calls=meta.get('n_llm_calls', 0),
                         error=meta.get('error', meta.get('skill_failure', '')), file=str(path)))
    return rows


def write_csv(path: Path, records: list[dict]) -> None:
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def write_scorecard(root: Path, summary: dict) -> None:
    rows = summary['tasks']
    fresh = summary['fresh_episodes']
    total = summary['successes']
    if fresh == 250:
        headline = f'**{total}/250 ({total/250:.1%})** on 250 freshly scored official episodes.'
    else:
        headline = (f'**{summary["fresh_successes"]}/{fresh}** on completed new episodes. '
                    f'Including the archived counts for the remaining {250-fresh} episodes gives '
                    f'**{total}/250 ({total/250:.1%})**.')
    lines = ['# LIBERO-PRO Goal scorecard', '', headline, '',
             'The previous SPARK policy scored **141/250 (56.4%)** on the same task and initial-state IDs.',
             '', '| Task | Previous | Current | Source of current count |',
             '|---|---:|---:|---|']
    for row in rows:
        lines.append(f'| {row["task"]} · {row["description"]} | {row["archive"]}/25 '
                     f'| {row["successes"]}/25 | {row["source"]} |')
    lines += ['', f'The two simulator entry points agreed on the final outcome in '
                  f'{summary["native_skill_agreement"]}/{summary["native_skills_checked"]} '
                  'cross-checked skill episodes.',
              '', 'External OpenAI API cost was **$0**. The fallback planner runs locally.',
              '', '[Episode records](fresh-episodes.csv) · [Study design, limitations and videos](README.md)']
    (root/'SCORE.md').write_text('\n'.join(lines)+'\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/score-improvement'))
    parser.add_argument('--archive', type=Path, default=Path('results/heldout_per_task.csv'))
    parser.add_argument('--require-complete', action='store_true', help='Require 250 new native episodes')
    args = parser.parse_args()
    root = args.root
    frozen = dict(line.split() for line in (root/'provenance/final-skills.tsv').read_text().splitlines())
    with args.archive.open() as source:
        archive = [r for r in csv.DictReader(source) if r['task'] in {f't{i}' for i in range(10)}]
    if len(archive) != 10 or sum(int(row['ours']) for row in archive) != 141:
        raise ValueError('Historical task table is incomplete')
    totals, measured, parity = [], [], []
    for row in archive:
        t = int(row['task'][1:])
        baseline = int(row['ours'])
        trials = []
        if str(t) in frozen:
            for state in STATES:
                path = root / 'eval-final' / f'task{t}-state{state}.json'
                rec = json.loads(path.read_text())
                if (rec['task'], rec['state'], rec['fingerprint']) != (t, state, frozen[str(t)]):
                    raise ValueError(f'State or frozen source does not match in {path}')
                if type(rec['success']) is not bool or not 11 <= rec['controls'] <= 2000:
                    raise ValueError(f'Invalid official score or step budget in {path}')
                trials.append(dict(task=t, state=state, success=rec['success'], source='new visual skill',
                                   controls=rec['controls'], llm_calls=0,
                                   error=rec['details'].get('skill_failure', ''), file=str(path)))
            native = root / 'native-skills' / f'task{t}/goal.json'
            if native.exists():
                regular = native_scores(native, t, SKILLS[t])
                for direct, official in zip(trials, regular):
                    parity.append(dict(task=t, state=direct['state'], focused=direct['success'],
                                       native=official['success'], agree=direct['success']==official['success']))
                trials = regular
        else:
            path = root / 'native-qwen' / f'task{t}/goal.json'
            if path.exists():
                trials = native_scores(path, t)
        measured.extend(trials)
        points = sum(r['success'] for r in trials) if trials else baseline
        totals.append(dict(task=t, description=row['description'], archive=baseline, successes=points,
                           attempts=25, source=trials[0]['source'] if trials else 'historical unchanged task',
                           gain=points-baseline))
    write_csv(root/'per-task.csv', totals)
    write_csv(root/'fresh-episodes.csv', measured)
    if parity:
        write_csv(root/'native-skill-check.csv', parity)
    summary = dict(successes=sum(r['successes'] for r in totals), attempts=250, original_successes=141,
                   fresh_episodes=len(measured), fresh_successes=sum(r['success'] for r in measured),
                   native_episodes=sum(r['source'].startswith('new native') for r in measured),
                   native_skill_agreement=sum(r['agree'] for r in parity), native_skills_checked=len(parity),
                   local_reported_llm_calls=sum(r['llm_calls'] for r in measured),
                   openai_api_cost_usd=0.0,
                   historical_tasks=[r['task'] for r in totals if r['source']=='historical unchanged task'],
                   tasks=totals)
    (root/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    write_scorecard(root, summary)
    print(f"{summary['successes']}/250; {len(measured)} fresh episodes")
    if args.require_complete and summary['native_episodes'] != 250:
        parser.exit(1, 'Incomplete native evaluation. See per-task.csv for the outstanding tasks.\n')


if __name__ == '__main__':
    main()
