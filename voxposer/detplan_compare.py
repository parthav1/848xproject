"""decisions.md 42: outcomes with the seeded IK sampler (--deterministic-planning) vs CoppeliaSim's sampler: per
episode the deterministic outcome, the 3 unseeded replicate outcomes, the E1 v2 outcome, whether the initial scene
(object positions) equals E1 v2's, and the seeded sampler's calls. Usage:
python detplan_compare.py <det run dir> <unseeded replicate run dir> <E1 v2 run dir> [...]"""
import glob
import json
import os
import sys
from collections import defaultdict


def outcome(r):
    return r['outcome'] + ('/end' if r['final_success'] else '')


def main(det, off, e1v2_dirs):
    v2 = {os.path.basename(os.path.dirname(f)): json.load(open(f))
          for root in e1v2_dirs for f in glob.glob(f'{root}/*/result.json')}
    rows = defaultdict(dict)
    for f in sorted(glob.glob(f'{det}/*_det_r0/result.json')):
        name = os.path.basename(os.path.dirname(f))[:-len('_det_r0')]
        r = json.load(open(f))
        offs = [outcome(json.load(open(g))) for g in sorted(glob.glob(f'{off}/{name}_off_r*/result.json'))]
        same_scene = r.get('initial_object_positions') == v2[name].get('initial_object_positions')
        print(f'{name:42s} det={outcome(r):16s} unseeded={offs} e1v2={outcome(v2[name]):16s} '
              f'same_scene={same_scene} ik_calls={[(c["configs"], c["iterations"]) for c in r["ik_sampling_calls"]]} '
              f'program_s={r["timing_s"]["program"]:.0f} (e1v2 {v2[name]["timing_s"]["program"]:.0f})')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
