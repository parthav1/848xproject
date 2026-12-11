"""Eight scenes on one LIBERO table. Moving objects ride on an ideal conveyor: every object has its own invisible slab (contact pair
with that object only) that slides at the scheduled velocity, so the object is carried by real MuJoCo friction. A grasped or
lifted object loses the contact and with it the drive; a blocked object slips on the slab. The schedule runs in mjcb_control,
i.e. on every physics substep of env.step and of SPARK's joint_move alike."""
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import mujoco
import numpy as np
from libero.libero.envs.env_wrapper import ControlEnv

TABLE_Z = 0.90
LIFT = 0.002          # slab top above the table, so only the slab carries the object
C, P, W, M = 'cream_cheese_1', 'plate_1', 'wine_bottle_1', 'milk_1'
OBJS = (C, P, W, M)
PUSH_OFFSET = np.array([0.0, -0.14])   # push goal in the plate frame: right beside the plate


@dataclass
class Scene:
    name: str
    skill: str                                   # 'place' (pick C, put on P) or 'push' (C to P + PUSH_OFFSET)
    pos: dict                                    # object -> start xy
    vel: dict = field(default_factory=dict)      # object -> belt velocity
    friction: float = 1.0                        # factor on the cream cheese / table friction
    change: tuple = ()                           # per init state: (time, factor on the velocity afterwards)
    legs: str = ''                               # irregular motion (PLAN_TRUST.md): 'stopgo', 'turns' or 'burst', drawn per init state


SCENES = {
    1: Scene('static', 'place', {C: (-.10, .15), P: (.05, -.15)}),
    2: Scene('drift_pick', 'place', {C: (-.05, -.30), P: (.13, .05)}, {C: (0, .08)}),
    3: Scene('drift_plate', 'place', {C: (-.15, .18), P: (.05, -.35)}, {P: (0, .05)}),
    4: Scene('occluded', 'place', {C: (-.08, -.12), P: (.08, .22), M: (.02, -.02)}, {C: (0, .06)}),
    5: Scene('crossing', 'place', {C: (-.10, .22), P: (-.05, -.20), W: (.085, .0)}, {W: (-.04, 0)}),
    6: Scene('slippery_push', 'push', {C: (-.10, -.10), P: (-.05, .26)}, friction=0.3),
    7: Scene('push_to_drifting', 'push', {C: (-.10, -.10), P: (-.12, .26)}, {P: (.03, 0)}),
    8: Scene('wrong_prediction', 'place', {C: (-.05, -.30), P: (.13, .05)}, {C: (0, .08)}, change=((1.6, 0.), (1.6, -1.), (1.8, 0.))),
    # supplementary, added after the review: outside drift AND robot pushing on the same object
    9: Scene('push_cross_drift', 'push', {C: (-.15, -.10), P: (-.02, .26)}, {C: (.04, 0)}),
    10: Scene('push_against_drift', 'push', {C: (-.08, -.02), P: (-.05, .26)}, {C: (0, -.04)}),
    # when to trust the prediction (PLAN_TRUST.md)
    11: Scene('stop_and_go_pick', 'place', {C: (-.08, -.28), P: (.13, .0)}, {C: (0, .12)}, legs='stopgo'),
    12: Scene('restless_then_calm_plate', 'place', {C: (-.15, .18), P: (.05, -.12)}, {P: (0, .07)}, legs='burst'),
    13: Scene('push_to_turning_plate', 'push', {C: (-.10, -.10), P: (-.13, .26)}, {P: (.02, 0)}, legs='turns'),
    # dyn3: two objects that meet
    15: Scene('pass', 'place', {C: (-.10, -.34), P: (.08, .05)}, {C: (0, .08)}),                          # the box rides past the standing plate
    16: Scene('overtake', 'place', {C: (-.10, -.36), P: (.06, -.22)}, {C: (0, .10), P: (0, .04)}),        # the box overtakes the moving plate
    17: Scene('oncoming', 'place', {C: (-.10, -.34), P: (.08, .34)}, {C: (0, .08), P: (0, -.04)}),
    18: Scene('bump', 'place', {C: (-.16, -.05), P: (.06, -.02), M: (.06, -.26)}, {M: (0, .05)}),         # the milk rides into the plate and pushes it along
    19: Scene('bump_push', 'push', {C: (.00, -.10), P: (-.05, .26), M: (-.25, .26)}, {M: (.06, 0)}),       # the milk will push the plate away while the robot pushes the box next to it
    20: Scene('near_miss_push', 'push', {C: (.00, -.10), P: (-.05, .24), M: (-.25, .37)}, {M: (.06, 0)}),  # the milk passes the plate without touching it
}
SPEED = (1.0, 0.8, 1.2)     # belt speed factor of init states 0, 1, 2


def legs(kind, rng):
    """End time of every leg and the factor on the velocity during it."""
    t, f, out = 0., 1., []
    calm = rng.uniform(6, 8)                               # burst: restless until then, one calm leg of 8 s, restless again
    while t < 40:
        d = rng.uniform(.4, 1.2) if kind == 'burst' else rng.uniform(1.2, 2.8)
        if kind == 'burst' and t > calm:
            d, calm = 8., np.inf
        t += d
        out.append((t, f))
        f = 1 - f if kind == 'stopgo' else -f
    return out


def make_env(render: bool):
    kw = dict(has_renderer=False, has_offscreen_renderer=render, use_camera_obs=render, horizon=100000, ignore_done=True)
    if render:
        kw.update(camera_heights=480, camera_widths=640, camera_depths=True)
    env = ControlEnv(bddl_file_name=os.path.join(os.path.dirname(__file__), 'scene.bddl'), **kw)
    env.reset()
    root = ET.fromstring(env.sim.model.get_xml())
    world = root.find('worldbody')
    contact = root.find('contact')
    if contact is None:
        contact = ET.SubElement(root, 'contact')
    for o in OBJS:
        b = ET.SubElement(world, 'body', name=f'belt_{o}', pos=f'0 0 {TABLE_Z + LIFT - 0.05}')
        for ax in 'xy':
            ET.SubElement(b, 'joint', name=f'belt_{o}_{ax}', type='slide', axis='1 0 0' if ax == 'x' else '0 1 0')
        ET.SubElement(b, 'geom', name=f'belt_{o}', type='box', size='6 6 0.05', mass='1000', contype='0', conaffinity='0', rgba='0 0 0 0', group='0')
        for g in [g for body in world.iter('body') if body.get('name') == f'{o}_main' for g in body.iter('geom')]:
            if g.get('contype') != '0':
                ET.SubElement(contact, 'pair', geom1=f'belt_{o}', geom2=g.get('name'), condim='4', friction='0.95 0.95 0.005 0.0001 0.0001')
    env.reset_from_xml_string(ET.tostring(root, encoding='unicode'))
    env.home = env.sim.get_state().flatten()
    return env


def load(env, sid: int, init: int):
    """Put the scene in its initial state, start the belts, return the success test."""
    s, m, d = SCENES[sid], env.sim.model._model, env.sim.data._data
    rng = np.random.default_rng(100 * sid + init)
    mujoco.set_mjcb_control(None)
    for i in range(m.npair):
        if m.geom(m.pair_geom1[i]).name == f'belt_{C}' or m.geom(m.pair_geom2[i]).name == f'belt_{C}':
            m.pair_friction[i, :2] = 0.95 * s.friction
    mujoco.mj_resetData(m, d)                                  # solver warm start, controls
    env.sim.set_state_from_flattened(env.home)
    for k, o in enumerate(OBJS):
        a = m.joint(f'{o}_joint0').qposadr[0]
        xy = np.array(s.pos[o]) + rng.uniform(-.015, .015, 2) if o in s.pos else np.array([3.0, k])   # unused: out of view
        d.qpos[a:a + 7] = [*xy, TABLE_Z + LIFT + REST[o], *QUAT[o]]
    plan = legs(s.legs, rng) if s.legs else []
    adr = {o: [m.joint(f'belt_{o}_{ax}').dofadr[0] for ax in 'xy'] for o in OBJS}
    mujoco.mj_forward(m, d)
    robot = env.env.robots[0]                                  # nothing of the previous episode may survive
    robot.controller.update(force=True)
    robot.controller.reset_goal()
    robot.gripper.current_action = np.zeros_like(robot.gripper.current_action)
    st = {'t0': None, 'stop': False}

    def belts(m_, d_):
        for o in OBJS:
            v = np.zeros(2)
            if st['t0'] is not None and not st['stop'] and o in s.vel:
                v = np.array(s.vel[o], float) * SPEED[init % 3]
                if s.change and d_.time - st['t0'] > s.change[init % 3][0]:
                    v = v * s.change[init % 3][1]
                if plan:
                    v = v * next(f for t, f in plan if d_.time - st['t0'] < t)
            d_.qvel[adr[o]] = v
    mujoco.set_mjcb_control(belts)
    for _ in range(20):
        env.step(np.array([0, 0, 0, 0, 0, 0, -1.]))
    st['t0'] = d.time
    return s, st


def truth(env, o):
    return env.sim.data._data.xpos[env.sim.model._model.body(f'{o}_main').id].copy()


def success(env, s):
    """Read once, after the belts stopped and 1 s of settling."""
    c, p = truth(env, C), truth(env, P)
    if s.skill == 'push':
        return bool(np.linalg.norm(c[:2] - p[:2] - PUSH_OFFSET) < 0.03 and c[2] < TABLE_Z + 0.03)
    ok = np.linalg.norm(c[:2] - p[:2]) < 0.06 and TABLE_Z < c[2] < TABLE_Z + 0.06
    for o in (W, M):     # a standing obstacle must still stand
        if o in s.pos:
            R = env.sim.data._data.xmat[env.sim.model._model.body(f'{o}_main').id].reshape(3, 3)
            ok = ok and abs(R[2] @ UP[o]) > 0.9
    return bool(ok)


# resting height of the body origin above the support, and upright orientation (collision geometry, measured)
REST = {C: 0.0095, P: 0.0035, W: 0.0, M: 0.0665}
QUAT = {C: (1, 0, 0, 0), P: (1, 0, 0, 0), W: (1, 0, 0, 0), M: (2 ** -.5, 2 ** -.5, 0, 0)}
UP = {W: np.array([0., 0, 1]), M: np.array([0., 1, 0])}   # body axis that points up when the object stands
