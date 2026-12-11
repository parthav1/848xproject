"""Q2 totals and Q3 examples. Totals: 28 dynamic scenes x 20 initial states (300-319) = 560 runs per method and arm speed.
The 'unexplained change' group (scenes 8, 13, 32) is left out of the totals.   python moving_objects/scripts/count.py"""
import json, os

R = os.path.join(os.path.dirname(__file__), '..', 'results')
GROUPS = {'uniform': [1, 2, 3, 4, 7, 15, 16, 17], 'non-uniform': [21, 22, 23, 24, 25, 26], 'interaction': [18, 19, 20],
          'flight and slope': ['toss', 'ramp', 'toss_block', 'ramp_cushion'], 'thing in the way': ['open_.2', 'block_.1', 'block_.2', 'block_.3', 'block_.4', 'cushion_.2', 'cushion_.4']}
NAME = {'L': 'L', 'ONE': 'ONE', 'OURS': 'MANY'}                 # MANY is called OURS in the code and result files
for arm, speed in (('fast', '0.50 m/s'), ('slow', '0.26 m/s')):
    res = json.load(open(f'{R}/final_{arm}_LONE.json')) + json.load(open(f'{R}/final_{arm}_OURSOURS2.json'))
    ok = {(r['method'], str(r['scene']), r['init']): r['success'] for r in res}
    print(f'\nhand {speed}' + ''.join(f'{NAME[q]:>8s}' for q in NAME))
    for g, ss in [*GROUPS.items(), ('total', sum(GROUPS.values(), []))]:
        runs = [(str(s), i) for s in ss for i in range(300, 320)]
        print(f'{g:16s} n={len(runs):3d}' + ''.join(f'{sum(ok[q, s, i] for s, i in runs):8d}' for q in NAME))
    if arm == 'fast':                                           # Q3 examples, out of 20 each
        for s in ('32', '22', 'block_.3', 'ramp'):
            print(f'Q3 {s:13s}' + ''.join(f'{sum(ok[q, s, i] for i in range(300, 320)):8d}' for q in NAME))
