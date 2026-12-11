"""Original SPARK (S0, scripted plan, SAM3, fast arm) on the video cases, at the same states as L/ONE/OURS.   python spark_cases.py OUT KINDS (table,lane,ball)
Cases from cases_all.json; skips what OUT or runs/spark_table already has. Writes OUT/results_KINDS.json."""
import json, os, pickle, sys
import numpy as np
from spark_bench.dyn2 import scenes as L
from spark_bench.dyn3 import scenes as T
from spark_bench.dynfield import scenes as S
from spark_bench.dynfield.spark_s0 import spark_episode
from spark_bench.dyn5.run import fast

out, kinds = sys.argv[1], sys.argv[2].split(',')
os.makedirs(out, exist_ok=True)
have = {os.path.basename(f) for d in (out, f'{out}/../spark_table') if os.path.isdir(d) for f in os.listdir(d)}
cases = [c for c in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cases_all.json')))
         if c['kind'] in kinds and f"S0_{c['scene']}_{c['init']}.pkl" not in have]
print('to run', [(c['scene'], c['init']) for c in cases], flush=True)
res, env = [], {}


def get(kind):
    S.mujoco.set_mjcb_control(None)                    # the belts' callback, set by L.load
    if kind not in env:
        env[kind] = {'table': S, 'lane': L, 'ball': T}[kind].make_env(True)
        fast(env[kind], 2, 150, .5)
    return env[kind]


def lane(env, sid, init):
    s, st, watch, _ = L.load(env, sid, init)
    for _ in range(round(watch / .05)):
        env.step(np.array([0, 0, 0, 0, 0, 0, -1.]))
    return s, st


for c in cases:
    sid, init, e = c['scene'], c['init'], get(c['kind'])
    if c['kind'] == 'table':
        r, log = spark_episode(e, sid, init)
    elif c['kind'] == 'lane':
        r, log = spark_episode(e, sid, init, load=lane)
        r['success'] = L.success(e, S.SCENES[sid])
    else:
        name, _, v = sid.rpartition('_') if sid[-1].isdigit() else (sid, 0, .16)

        def ball(env, _sid, init, name=name, v=float(v)):
            st = T.load(env, name, init, v)
            m, d = env.sim.model._model, env.sim.data._data
            a = m.joint(f'{S.P}_joint0').qposadr[0]
            d.qpos[a:a + 2] = [-.05, .38] if name != 'ramp' else [.2, -.2]      # SPARK's plan needs a plate; out of the ball's way
            T.mujoco.mj_forward(m, d)
            return S.Scene(name, 'place', {S.P: (0, 0)}), st
        r, log = spark_episode(e, 900, init, load=ball, names=('orange ball', 'plate', 'orange ball'))
        q = e.sim.model._model.joint('ball').qposadr[0]
        z = np.array([a['qpos'][q + 2] for a in log])
        r.update(scene=sid, success=bool((z[40:] > .96).sum() > 10))           # counted as caught once the ball is lifted (after a toss has landed)
    pickle.dump(log, open(f'{out}/S0_{sid}_{init}.pkl', 'wb'))
    res.append(r)
    print('SPARK', sid, init, r['success'], r['t'], flush=True)
    json.dump(res, open(f"{out}/results_{'_'.join(kinds)}.json", 'w'), indent=1)
