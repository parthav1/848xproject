"""Recompute round-2 final-evaluation numbers from raw goal.json files: per-arm per-task successes and paired transitions vs b0."""
import json, glob, sys, os
root = 'results/round2/final'
def load(arm):
    r = {}
    for f in glob.glob(f'{root}/{arm}/task*/goal.json'):
        d = json.load(open(f))['perturbations']['task']['task_details'][0]
        r[d['task_id']] = d['trials']
    return r
arms = sorted(os.listdir(root))
data = {a: load(a) for a in arms}
b0 = data['b0']
print('arm  total  per-task(t0..t9)  | paired vs b0: gains/losses')
for a in arms:
    d = data[a]; tot = sum(sum(v) for v in d.values()); n = sum(len(v) for v in d.values())
    pt = ' '.join(f'{sum(d[t]) if t in d else "-"}' for t in range(10))
    g = l = 0
    for t in d:
        if t in b0:
            for x, y in zip(b0[t], d[t]):
                g += (not x) and y; l += x and (not y)
    print(f'{a:6s} {tot}/{n}  {pt} | +{g} -{l}')
