"""The original SPARK (S0: own executor, monitor and recovery, SAM3, scripted plan) on the scenes it had not seen.   python -m spark_bench.dyn3.spark OUT lanes|ball
lanes: dyn2's non-uniform scenes; SPARK starts after the same watching time as the others. ball: 'put the orange ball on the plate', counted as caught once the ball is lifted."""
import json
import os
import pickle
import sys

import numpy as np

from spark_bench.dyn2 import scenes as L
from spark_bench.dyn3 import scenes as T
from spark_bench.dynfield import scenes as S
from spark_bench.dynfield.spark_s0 import spark_episode

out, part = sys.argv[1:]
os.makedirs(out, exist_ok=True)
env, res = (L if part == 'lanes' else T).make_env(True), []
if os.environ.get('ARM'):                                       # dyn6: the faster arm
    from spark_bench.dyn5.run import fast
    fast(env, *map(float, os.environ['ARM'].split(',')))
BALL = [('toss', .16), ('ramp', .16), ('open', .2), ('block', .2), ('block', .4), ('cushion', .4)]


def lane(env, sid, init):
    s, st, watch, _ = L.load(env, sid, init)
    for _ in range(round(watch / .05)):
        env.step(np.array([0, 0, 0, 0, 0, 0, -1.]))
    return s, st


def ball(env, sid, init):
    name, v = BALL[sid - 900]
    st = T.load(env, name, init, v)
    m, d = env.sim.model._model, env.sim.data._data
    a = m.joint(f'{S.P}_joint0').qposadr[0]
    d.qpos[a:a + 2] = [-.05, .38] if name != 'ramp' else [.2, -.2]         # SPARK's plan needs a plate; out of the ball's way
    T.mujoco.mj_forward(m, d)
    return S.Scene(name, 'place', {S.P: (0, 0)}), st


for sid in ((21, 22, 23, 24, 25, 26, 13) if part == 'lanes' else range(900, 900 + len(BALL))):
    for init in range(3):
        if part == 'lanes':
            r, log = spark_episode(env, sid, init, load=lane)
            r['success'] = L.success(env, S.SCENES[sid])
        else:
            r, log = spark_episode(env, sid, init, load=ball, names=('orange ball', 'plate', 'orange ball'))
            q = env.sim.model._model.joint('ball').qposadr[0]
            z = np.array([a['qpos'][q + 2] for a in log])
            r.update(scene=f'{BALL[sid - 900][0]} {BALL[sid - 900][1]}', success=bool((z[40:] > .96).sum() > 10))        # after a toss has landed (2 s)
        pickle.dump(log, open(f'{out}/S0_{sid}_{init}.pkl', 'wb'))
        res.append(r)
        print('SPARK', r['scene'], init, r['success'], r['t'], r['grasps'], flush=True)
        json.dump(res, open(f'{out}/results.json', 'w'), indent=1)
