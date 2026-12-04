"""Paired B0 vs B1 per (task, family, level) from e2_table.py output: cases where both episodes are valid; b = B1
succeeds and B0 fails, c = the reverse; exact two-sided McNemar (binomial on b + c). Uses collision-free success for
the obstacle family (as the retention rule). python stage02/paired.py RUN... (reads the episodes again)."""
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


table = json.loads(Path(sys.argv[1]).read_text())
excluded = {e['episode'] for e in table['excluded']}
pairs = defaultdict(dict)
for run in sys.argv[2:]:
    for f in Path(run).glob('*/result.json'):
        name = f.parent.name
        if name in excluded or name.endswith('_oracle_b0'):
            continue
        parts = name.split('_')
        task, seed, case, method = parts[0], parts[1], '_'.join(parts[3:-1]), parts[-1]
        r = json.loads(f.read_text())
        ok = bool(r['final_success']) and (not r['collision'] if case.startswith('obstacle') else True)
        pairs[(task, case)][(seed, method)] = ok
for (task, case), d in sorted(pairs.items()):
    seeds = sorted({s for s, _ in d})
    both = [s for s in seeds if (s, 'b0') in d and (s, 'b1') in d]
    b = sum(d[(s, 'b1')] and not d[(s, 'b0')] for s in both)
    c = sum(d[(s, 'b0')] and not d[(s, 'b1')] for s in both)
    print(f'{task:16s} {case:15s} pairs={len(both):2d}  B1-only={b:2d}  B0-only={c:2d}  exact McNemar p={mcnemar(b, c):.3f}')
