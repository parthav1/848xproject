"""One method on all scenes.   python -m spark_bench.dyn5.run OUT METHODS INITS [SCENES]     ORACLE POSITIONS, 0.35 s late like real images
OURS: World. NONE: World without any cause. ONE: nominal values of all unknowns, always follows the best-fitting earlier object, no holding. -g -c -p: OURS without gravity, contact, place. L: constant velocity (the same skills, without World's way of choosing the place to meet the object)."""
import json
import os
import pickle
import sys
from collections import deque
from multiprocessing import get_context

import numpy as np

from spark_bench.dyn2 import scenes as L
from spark_bench.dyn2.policy import Policy as Skills
from spark_bench.dyn3 import scenes as T
from spark_bench.dyn5.world import SIZE, STAND, Policy, World
from spark_bench.dynfield import scenes as S
from spark_bench.dynfield import policy as D
from spark_bench.dynfield.policy import DT, HELD
from spark_bench.dynfield.run import oracle_image
from spark_bench.dynfield.scenes import C, M, P, W

FLAT = {'block': (.02, .13), 'cushion': (.04, .13), 'ramp': (.05, .12)}
GROUPS = {'1 uniform': [1, 2, 3, 4, 7, 15, 16, 17], '1 non-uniform': [21, 22, 23, 24, 25, 26], '1 unexplained change': [8, 13, 32], '1 interaction': [18, 19, 20],
          '2 flight and slope': ['toss', 'ramp', 'toss_block', 'ramp_cushion'], '3 thing in the way': ['open_.2', 'block_.1', 'block_.2', 'block_.3', 'block_.4', 'cushion_.2', 'cushion_.4']}


def solids(props):
    """Footprints of the things on the table, as a depth image would show them."""
    out = []
    for n, (p, q) in props.items():
        hx, hy = FLAT[n]
        if n == 'ramp':
            out.append((p[0], p[1], hx, hy, p[2] + .004, 2 * q[0] * q[1]))
        else:
            hx, hy = (hy, hx) if q[3] else (hx, hy)
            out.append((p[0], p[1], hx, hy, p[2] + .03, 0))
    return out


def episode(env, method, sid, init, memory=None, watch_only=False, image=oracle_image):
    ball, watch = isinstance(sid, str), 0
    if ball:
        name, _, v = sid.rpartition('_') if sid[-1].isdigit() else (sid, 0, .16)
        st, skill, others = T.load(env, name, init, float(v)), 'place', []
    elif sid in L.LANES or sid in L.WATCH:
        s, st, watch, _ = L.load(env, sid, init)
    else:
        s, st = S.load(env, sid, init)
    if not ball:
        skill, others = s.skill, [o for o in (W, M) if o in s.pos]
    if method == 'L':
        pol = Skills('L', skill, others, S.PUSH_OFFSET)
    else:
        geo = dict(solids=solids(st['props']), size={**SIZE, C: T.R}, rest={**STAND, C: T.R}) if ball else {}
        pol = Policy(World('' if method == 'NONE' else ''.join(c for c in 'gcp' if method != '-' + c), method != 'ONE', seed=init, memory=memory, **geo), skill, others, S.PUSH_OFFSET, v2={'OURS2': 'WHR'}.get(method, method[5:] if method.startswith('OURS+') else ''))
    if ball:
        pol.grasp = .92                                                   # the ball's middle; at the box's height the palm comes down on the ball
    m, d = env.sim.model._model, env.sim.data._data
    robot, touched = {i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.startswith(('robot0', 'gripper0'))}, []
    ee_id, fj = m.site('gripper0_grip_site').id, [m.joint(f'gripper0_finger_joint{i}').qposadr[0] for i in (1, 2)]
    pending, log, done, got, first = deque(), [], False, False, round(watch / DT)
    for k in range(first + (300 if ball else 600)):
        if k % D.LAT == 0:
            if pending:
                k0, det = pending.popleft()
                for o, x in det.items():
                    pol.b.see(o, k0 + 1, x[:2] if method == 'L' else x)
            if ball and image is not oracle_image:                       # dyn6: SAM3 on the image, the ball's centre from a sphere fit (no observation if not found)
                b = image.ball(env, 'orange ball', T.R)
                seen = {P: np.array([8., 8., .9055]), **({C: b} if b is not None else {})}
            else:
                seen = {C: T.where(env, 'ball'), P: np.array([8., 8., .9055])} if ball else {o: S.truth(env, o) for o in image(env, [C, P, *others])} if image is oracle_image else image(env, [C, P, *others])
            pending.append((k, seen))
        ee, ap = d.site_xpos[ee_id].copy(), float(abs(d.qpos[fj]).sum())
        if k < first or watch_only:
            pol.b.step(ee, ap, False)
            u, close = np.zeros(3), False
        else:
            u, close, done = pol.act(ee, ap)
        z = T.where(env, 'ball')
        log.append(dict(k=k, ee=ee, ap=ap, phase=pol.phase if k >= first else 'watch', qpos=d.qpos.copy(), mocap=(d.mocap_pos.copy(), d.mocap_quat.copy()), ball=z, seen=seen.get(C),
                        true={} if ball else {o: S.truth(env, o) for o in s.pos}, led={o: pol.b.at(o, 2.) for o in pol.b.obs}, held=getattr(pol, 'held', 0), learnt=pol.b.learnt() if watch_only else None))
        if os.environ.get('FAN') and k % D.LAT == 0 and getattr(pol.b, 'path', None) is not None:   # for the figures: the futures of the target, every image
            log[-1]['fan'] = dict(k0=pol.b.k, X=pol.b.path[0][:, ::3, :2, :3] + [[*pol.b.E[-1], 0], [0, 0, 0]], w=pol.b.w[::3] * 3)       # box or ball, plate
        g = m.geom('ball').id
        touched.append([m.body(m.geom_bodyid[c.geom1 + c.geom2 - g]).name for c in d.contact[:d.ncon] if g in (c.geom1, c.geom2) and c.geom1 + c.geom2 - g in robot])
        got = ball and pol.phase == 'move' and ap > HELD and z[2] > .96
        if done or got or (ball and z[2] < .8):
            break
        env.step(np.array([*np.clip(u / D.VMAX, -1, 1), 0, 0, 0, 1. if close else -1.]))
    miss = None
    if not ball:
        st['stop'] = True
        for _ in range(20):
            env.step(np.array([0, 0, 0, 0, 0, 0, -1. if skill == 'place' else 1.]))
        got = done and (L.success(env, s) if watch else S.success(env, s))
        miss = round(float(np.linalg.norm(S.truth(env, C)[:2] - S.truth(env, P)[:2] - (S.PUSH_OFFSET if skill == 'push' else 0))), 3)
    return dict(method=method, scene=sid, init=init, success=bool(got), t=round((k - first) * DT, 2), miss=miss, held=log[-1]['held'], first_touch=next(((i, *t) for i, t in enumerate(touched) if t), None),
                grasps=sum(a['phase'] == 'close' != b['phase'] for a, b in zip(log[1:], log))), log


def fast(env, f, kp, v):
    """Faster arm (dyn6): the controller's step limit times f, stiffness kp, measured hand speed v at action 1. Every method, the same."""
    c = env.env.robots[0].controller
    c.output_max[:3], c.output_min[:3], c.action_scale = .05 * f, -.05 * f, None
    c.kp[:3], c.kd[:3] = kp, 2 * np.sqrt(kp)
    from spark_bench.dyn2 import policy as D2
    from spark_bench.dyn5 import world
    for mod in (D, D2, world):
        mod.VMAX = v


def camera(lat):
    """Images every lat steps, lat steps late (dyn6: a faster camera). Every method, the same."""
    from spark_bench.dyn2 import policy as D2
    for mod in (D, D2):
        mod.LAT = lat
    D2.P_ = lat * DT


def work(a):
    jobs, out = a
    sam = os.environ.get('OBS') == 'sam3'                                 # SAM3 on rendered images (table: xy only; ball: 3D sphere fit), instead of true positions
    env, res = T.make_env(sam), []
    image = oracle_image
    if sam:
        from spark_bench.dynfield.run import PROMPT
        from spark_bench.dynfield.sam3_image import Sam3Image
        image = Sam3Image(PROMPT)
    if os.environ.get('ARM'):
        fast(env, *map(float, os.environ['ARM'].split(',')))
    if os.environ.get('CAM'):
        camera(int(os.environ['CAM']))
    for j in jobs:
        if j[0] == 'MEM':                                                 # watch one ball of the same kind first (other state), keep what was learnt
            _, w = episode(env, 'OURS', j[1], j[2] + 500, watch_only=True)
            r, log = episode(env, 'MEM', j[1], j[2], memory=w[-1]['learnt'])
            r['memory'] = None if w[-1]['learnt'] is None else np.percentile(w[-1]['learnt'], [10, 50, 90], axis=1).round(2).tolist()      # None: it saw no contact, the prior stays
        else:
            if hasattr(image, 'ref'):
                image.ref = {}
            r, log = episode(env, *j, image=image)
        pickle.dump(log, open(f'{out}/{"_".join(map(str, j))}.pkl', 'wb'))
        res.append(r)
    S.mujoco.set_mjcb_control(None)
    return res


def table(res):
    ms = list(dict.fromkeys(r['method'] for r in res))
    print('SUM', f'{"":22s}', ''.join(f'{q:>14s}' for q in ms))
    for g, ss in [*GROUPS.items(), ('all', sum(GROUPS.values(), []))]:
        for s in [*([x] for x in ss if g != 'all'), ss]:
            row = [[r for r in res if r['method'] == q and r['scene'] in s] for q in ms]
            if row[0]:
                name = (S.SCENES[s[0]].name if isinstance(s[0], int) and s[0] in S.SCENES else L.LANES[s[0]].name if isinstance(s[0], int) else s[0]) if len(s) == 1 else '== ' + g
                print('SUM', f'{name:22s}', ''.join(f"{sum(x['success'] for x in r):4d}/{len(r):<3d}{np.mean([x['t'] for x in r]):5.1f}s" for r in row))


if __name__ == '__main__':
    out, methods, inits = sys.argv[1:4]
    a, b = map(int, inits.split('-')) if not inits.startswith('cases') else (0, 0)
    scenes = [int(s) if s.isdigit() else s for s in sys.argv[4].split(',')] if len(sys.argv) > 4 else sum(GROUPS.values(), [])
    os.makedirs(out, exist_ok=True)
    jobs = [(q, s, i) for s in scenes for i in range(a, b) for q in methods.split(',')]
    if inits.startswith('cases'):                                         # dyn6: chosen failures (cases) or successes (cases_ok) of OURS
        jobs = [(q, s, i) for s, i in json.load(open(f'runs/dyn6/{inits}.json')) for q in methods.split(',')]
    w = int(os.environ.get('WORKERS', 16))
    with get_context('spawn').Pool(w) as pool:
        res = sum(pool.map(work, [(jobs[i::w], out) for i in range(w)], chunksize=1), [])
    json.dump(res, open(f'{out}/results.json', 'w'), indent=1)
    table(res)
