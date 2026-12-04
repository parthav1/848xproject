"""Recompute the place-centre test (fresh official states 15-24): per-task successes for b0 / place / pvol and paired pvol-vs-place transitions."""
import json
tot = {'b0': 0, 'place': 0, 'pvol': 0}; g = l = 0
for t in (9, 4, 8, 1, 2, 6):
    r = {a: json.load(open(f'results/round2/pvol/{a}/task{t}/goal.json'))['perturbations']['task']['task_details'][0]['trials'] for a in tot}
    gg = sum((not x) and y for x, y in zip(r['place'], r['pvol'])); ll = sum(x and (not y) for x, y in zip(r['place'], r['pvol']))
    g += gg; l += ll
    for a in tot: tot[a] += sum(r[a])
    print(f't{t}', {a: sum(v) for a, v in r.items()}, f'pvol vs place +{gg} -{ll}')
print(tot, f'pvol vs place +{g} -{l}')
