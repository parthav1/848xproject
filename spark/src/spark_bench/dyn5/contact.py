"""Smallest test of the joint rollout: does knowing that the milk will push the plate help?   python -m spark_bench.dyn5.contact OUT   (ORACLE POSITIONS, delayed)
L: every object alone, constant velocity. J: all objects rolled forward together as discs; a driven one pushes a resting one along."""
import json
import os
import pickle
import sys
from multiprocessing import get_context

import numpy as np

from spark_bench.dyn2.policy import AHEAD
from spark_bench.dyn2.policy import Policy as Skills
from spark_bench.dynfield import policy as D
from spark_bench.dynfield import run as R
from spark_bench.dynfield import scenes as S
from spark_bench.dynfield.scenes import C, M, P

SIZE = {P: .066, M: .027, C: .03}                                # disc radii, m


class Joint(D.Belief):
    method = 'J'

    def __init__(self):
        super().__init__(True, True, False)
        self.key = None

    def roll(self):
        """Positions of all objects at every AHEAD from now."""
        key = (len(self.E), [len(h) for h in self.obs.values()])
        if key != self.key:
            now, v = len(self.E) - 1, {o: self.fit(o, self.obs[o]) for o in self.obs}
            x = {o: h[-1][1] + v[o] * (now - h[-1][0]) * D.DT + (self.E[now] - self.E[h[-1][0]] if o == C else 0) for o, h in self.obs.items()}
            self.path, self.key = {o: [] for o in x}, key
            for _ in AHEAD:
                for o in x:
                    self.path[o].append(x[o].copy())
                    x[o] = x[o] + v[o] * D.DT
                for a in x:
                    for b in x:
                        d = x[b] - x[a]
                        gap = np.linalg.norm(d) - SIZE[a] - SIZE[b]
                        if C not in (a, b) and gap < 0 and np.linalg.norm(v[a]) > .015 > np.linalg.norm(v[b]):       # the driven one pushes the other
                            x[b] = x[b] - gap * d / np.linalg.norm(d)
            self.path = {o: np.array(p) for o, p in self.path.items()}
        return self.path

    def at(self, o, ahead=0.):
        p = self.roll()[o]
        return np.array([np.interp(ahead, AHEAD, p[:, i]) for i in (0, 1)])

    def vel(self, o):
        return (self.at(o, .1) - self.at(o)) / .1


class Policy(Skills):
    """dyn2's skills: aim read from the forecast at the moment the skill ends."""

    def __init__(self, method, skill, obstacles):
        super().__init__('L', skill, obstacles, S.PUSH_OFFSET)
        if method == 'J':
            self.b = Joint()


def work(jobs):
    R.Policy = Policy
    env, res = S.make_env(False), []
    for q, s, i, out in jobs:
        r, log = R.episode(env, R.oracle_image, q, s, i)
        pickle.dump(log, open(f'{out}/{q}_{s}_{i}.pkl', 'wb'))
        res.append(r)
    S.mujoco.set_mjcb_control(None)
    return res


if __name__ == '__main__':
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    jobs = [(q, s, i, out) for s in (19, 20, 7, 6) for i in range(100, 106) for q in ('L', 'J')]
    with get_context('spawn').Pool(16) as pool:
        res = sum(pool.map(work, [jobs[w::16] for w in range(16)], chunksize=1), [])
    json.dump(res, open(f'{out}/results.json', 'w'), indent=1)
    for s in (19, 20, 7, 6):
        for q in ('L', 'J'):
            r = [x for x in res if (x['scene'], x['method']) == (s, q)]
            miss = [np.linalg.norm(np.subtract(x['end'][C], x['end'][P])[:2] - S.PUSH_OFFSET) * 100 for x in r]
            print('SUM', S.SCENES[s].name, q, f"{sum(x['success'] for x in r)}/6", 'miss cm', np.round(miss, 1), 't', [x['t'] for x in r])
