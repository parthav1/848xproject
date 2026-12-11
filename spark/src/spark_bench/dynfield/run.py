"""python -m spark_bench.dynfield.run --obs oracle|sam3 --methods S1,S2 --scenes 1,2 --out DIR [--workers N]"""
import argparse
import json
import os
import pickle
from collections import deque
from multiprocessing import get_context

import mujoco
import numpy as np

from spark_bench.dynfield import scenes as S
from spark_bench.dynfield.policy import DT, LAT, METHODS, VMAX, Policy

PROMPT = {S.C: 'cream cheese box', S.P: 'plate', S.W: 'wine bottle', S.M: 'milk carton'}
TOP = {S.C: (.041, .021, .009), S.P: (.06, .06, .012), S.W: (.015, .015, .12), S.M: (.026, .026, .066)}   # sample points for visibility


def oracle_image(env, objs):
    """ORACLE STATE, diagnostic: true xy of every object the agentview camera can see (more than half of 9 rays free)."""
    m, d = env.sim.model._model, env.sim.data._data
    cam, out = d.cam_xpos[m.camera('agentview').id], {}
    for o in objs:
        c, b, free = S.truth(env, o), m.body(f'{o}_main').id, 0
        for i in (-.9, 0, .9):
            for j in (-.9, 0, .9):
                ray = c + np.array([i, j, 1]) * TOP[o] - cam
                hit = mujoco.mj_ray(m, d, cam, ray / np.linalg.norm(ray), None, 1, b, np.zeros(1, np.int32))
                free += hit < 0 or hit > np.linalg.norm(ray) - .003
        if free > 4:
            out[o] = c[:2].copy()
    return out


def episode(env, image, method, sid, init, plan=None):
    """``plan(env)`` (LLM runs, e2e.py) gives the Policy arguments and the objects to look for; without it the plan is scripted."""
    s, st = S.load(env, sid, init)
    if hasattr(image, 'ref'):
        image.ref = {}
    m, d = env.sim.model._model, env.sim.data._data
    ee_id, fj = m.site('gripper0_grip_site').id, [m.joint(f'gripper0_finger_joint{i}').qposadr[0] for i in (1, 2)]
    pol = Policy(method, s.skill, [o for o in (S.W, S.M) if o in s.pos]) if plan is None else Policy(method, *plan(env))
    look = s.pos if plan is None else [S.C, S.P, *pol.obstacles]
    pending, log, done = deque(), [], False
    for k in range(500):
        if k % LAT == 0:
            if pending:                                  # the image taken LAT steps ago arrives now
                k0, det = pending.popleft()
                for o, xy in det.items():
                    pol.b.see(o, k0 + 1, xy)      # E[k + 1] is the state at control step k
            pending.append((k, image(env, look)))
        ee, ap = d.site_xpos[ee_id].copy(), float(abs(d.qpos[fj]).sum())
        u, close, done = pol.act(ee, ap)
        log.append(dict(k=k, ee=ee, ap=ap, phase=pol.phase, qpos=d.qpos.copy(), V=pol.V, true={o: S.truth(env, o) for o in s.pos},
                        est={o: pol.b.at(o) for o in pol.b.obs}, vel={o: pol.b.vel(o) for o in pol.b.obs}))
        if done:
            break
        env.step(np.array([*np.clip(u / VMAX, -1, 1), 0, 0, 0, 1. if close else -1.]))
    st['stop'] = True
    for _ in range(20):
        env.step(np.array([0, 0, 0, 0, 0, 0, -1. if s.skill == 'place' else 1.]))
    end = {o: S.truth(env, o) for o in s.pos}
    log.append(dict(k=k + 20, qpos=d.qpos.copy(), true=end, phase='end'))
    return dict(gate=[(*g[:5], g[5].round(4).tolist()) for g in pol.gate], method=method, scene=sid, init=init, success=S.success(env, s), done=bool(done), t=round(k * DT, 2), end={o: p.round(3).tolist() for o, p in end.items()},
                phases=[a['phase'] for a, b in zip(log[1:], log) if a['phase'] != b['phase']]), log


def work(a):
    jobs, obs, out = a
    env = S.make_env(obs == 'sam3')
    if os.environ.get('ARM'):                                   # dyn6: the faster arm, the same for every method
        from spark_bench.dyn5.run import fast
        fast(env, *map(float, os.environ['ARM'].split(',')))
    if obs == 'sam3':
        from spark_bench.dynfield.sam3_image import Sam3Image
        image = Sam3Image(PROMPT)
        from spark_bench.dynfield.spark_s0 import spark_episode
        globals()['spark_episode'] = spark_episode
    else:
        image = oracle_image
    res = []
    for method, sid, init in jobs:
        r, log = (spark_episode(env, sid, init) if method == 'S0' else episode(env, image, method, sid, init))
        pickle.dump(log, open(f'{out}/{method}_{sid}_{init}.pkl', 'wb'))
        print(json.dumps(r), flush=True)
        res.append(r)
    mujoco.set_mjcb_control(None)
    return res


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--obs', choices=['oracle', 'sam3'], required=True)
    p.add_argument('--methods', default=','.join(METHODS))
    p.add_argument('--scenes', default='1,2,3,4,5,6,7,8')
    p.add_argument('--inits', default='0,1,2')
    p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(q, int(s), i) for s in a.scenes.split(',') for i in map(int, a.inits.split(',')) for q in a.methods.split(',')]
    with get_context('spawn').Pool(a.workers) as pool:
        res = sum(pool.map(work, [(jobs[w::a.workers], a.obs, a.out) for w in range(a.workers)], chunksize=1), [])
    json.dump(res, open(f'{a.out}/results.json', 'w'), indent=1)
    for q in a.methods.split(','):
        n = [sum(r['success'] for r in res if r['method'] == q and r['scene'] == int(s)) for s in a.scenes.split(',')]
        print(q, n, sum(n))
