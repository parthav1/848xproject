"""Run-to-run variance of replayed episodes (decisions.md 31): for each episode run as <name>_<mode>_r<k>, are the
replicates bitwise identical (tip and joints at every simulator step), where do they first diverge, and do the
outcomes differ? Usage: python determinism_check.py <run dir> [...]"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path


def first_divergence(t1, t2):
    for i, (a, b) in enumerate(zip(t1, t2)):
        if a['tip'] != b['tip'] or a['joints'] != b['joints']:
            return i
    return None if len(t1) == len(t2) else min(len(t1), len(t2))


def main(dirs):
    groups = defaultdict(list)
    for root in dirs:
        for d in sorted(Path(root).glob('*_r[0-9]')):
            if (d / 'result.json').exists():
                name, mode = re.match(r'(.*)_(off|ompl|all|det)_r\d$', d.name).groups()
                groups[(mode, name)].append(d)
    summary = defaultdict(lambda: [0, 0, 0])   # mode -> [episodes, identical, outcome differs]
    for (mode, name), reps in sorted(groups.items()):
        trajs = [json.loads((d / 'trajectory.json').read_text()) for d in reps]
        results = [json.loads((d / 'result.json').read_text()) for d in reps]
        divs = [first_divergence(trajs[0], t) for t in trajs[1:]]
        outcomes = [(r['success_ever'], r['final_success'], r['outcome']) for r in results]
        identical = all(x is None for x in divs)
        summary[mode][0] += 1
        summary[mode][1] += identical
        summary[mode][2] += len(set(outcomes)) > 1
        print(f'{mode:5s} {name:42s} reps={len(reps)} identical={identical} diverge@={divs} '
              f'outcomes={[o[2] + ("/end" if o[1] else "") for o in outcomes]}')
    for mode, (n, same, diff) in summary.items():
        print(f'{mode}: {same}/{n} episodes bitwise identical across replicates; outcome differs in {diff}/{n}')


if __name__ == '__main__':
    main(sys.argv[1:])
