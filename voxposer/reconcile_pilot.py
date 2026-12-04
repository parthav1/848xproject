"""Explicit provenance for the six pilot trials and numerical-only replacements.

This is an exploratory reconciliation across execution bug fixes, not a single
unchanged benchmark run. Never replace the genuine specification failure.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/'qwen_results/8574633'
REPAIRED = {
    ('SlideBlockToTarget', 1): ROOT/'qwen_reruns/8576192/SlideBlockToTarget_1',
    ('PutRubbishInBin', 0): ROOT/'qwen_reruns/8575995/PutRubbishInBin_0',
}


def main():
    rows = []
    for task in ['TakeLidOffSaucepan', 'SlideBlockToTarget', 'PutRubbishInBin']:
        for seed in [0, 1]:
            initial = SOURCE/f'{task}_{seed}'
            chosen = REPAIRED.get((task, seed), initial)
            path = chosen/'result.json'
            result = json.loads(path.read_text()) if path.exists() else None
            rows.append(dict(task=task, seed=seed, original_trial=str(initial.relative_to(ROOT)),
                             chosen_trial=str(chosen.relative_to(ROOT)), numerical_replacement=chosen != initial,
                             result=result, source_result_exists=path.exists()))
    report = dict(scope='Exploratory six-trial pilot across documented numerical bug fixes; not an unchanged benchmark success-rate estimate',
                  model='Qwen2.5-Coder-14B-Instruct BF16',
                  rule='Only two established numerical failures replaced; genuine saucepan specification failure preserved',
                  measured_successes=sum(bool(r['result'] and r['result']['final_success']) for r in rows),
                  missing_records=sum(not r['source_result_exists'] for r in rows), trials=rows)
    (ROOT/'reconciled_pilot.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(measured_successes=report['measured_successes'], missing=report['missing_records'])))


if __name__ == '__main__':
    main()
