"""dyn3: free physics on dynfield's table (no scripted path for the target). A ball, and props that change what it or the box will do.
Scenes of one group share the target's motion until the event; only the rest of the scene differs."""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from spark_bench.dynfield import scenes as S
from spark_bench.dynfield.scenes import C, M, P, TABLE_Z, W

R = .02                                             # ball radius
WOOD, CLOTH, STEEL = '.55 .36 .2 1', '.75 .2 .25 1', '.6 .62 .65 1'
PROPS = {      # name: half sizes, colour, solref (negative: stiffness, damping)
    'block': ('.02 .13 .03', WOOD, '-22500 -40'), 'cushion': ('.04 .13 .03', CLOTH, '-5000 -170'),
    'cabinet_l': ('.004 .06 .035', WOOD, '.02 1'), 'cabinet_r': ('.004 .06 .035', WOOD, '.02 1'), 'cabinet_b': ('.1 .004 .035', WOOD, '.02 1'), 'cabinet_t': ('.1 .06 .004', WOOD, '.02 1'),
    'ramp': ('.05 .12 .004', WOOD, '.02 1')}
SCENES = {
    # what our model can and cannot do: objects that meet, pass, fly
    'pass': 'the box rides past a standing plate', 'overtake': 'the box overtakes the moving plate', 'oncoming': 'box and plate move in opposite directions',
    'bump': 'the milk rides into the standing plate and pushes it along', 'ramp': 'a ball rolls down a ramp', 'toss': 'a ball is thrown up and falls',
    # the answer is elsewhere
    'block': 'the ball rolls to a wooden block', 'cushion': 'the ball rolls to a cushion', 'open': 'the ball rolls on, nothing in its way',
    'toss_block': 'a thrown ball lands and rolls to a block', 'ramp_cushion': 'a ball rolls down a ramp to a cushion',
    'door': 'a cabinet door opens and pushes the box', 'door_free': 'the same door, the box stands outside its arc'}


def make_env(render):
    env = S.make_env(render)
    root = ET.fromstring(env.sim.model.get_xml())
    world = root.find('worldbody')
    b = ET.SubElement(world, 'body', name='ball', pos='4 0 1')
    ET.SubElement(b, 'freejoint', name='ball')
    ET.SubElement(b, 'geom', name='ball', type='sphere', size=str(R), mass='.03', rgba='.95 .5 .08 1', condim='6', friction='.8 .005 .00002', solref='.01 .25', priority='1', group='1')
    for n, (size, rgba, ref) in PROPS.items():
        q = ET.SubElement(world, 'body', name=n, mocap='true', pos='0 0 -2')
        ET.SubElement(q, 'geom', name=n, type='box', size=size, rgba=rgba, solref=ref, priority='2', condim='6', friction='.2 .005 .00002', group='1')
        if n == 'cushion':                                  # looks like a pillow, collides as a box
            q[0].set('rgba', '0 0 0 0')
            for y in (-.065, 0, .065):
                ET.SubElement(q, 'geom', type='ellipsoid', size='.05 .075 .036', pos=f'-.008 {y} 0', rgba=rgba, contype='0', conaffinity='0', group='1')
    d = ET.SubElement(world, 'body', name='door', pos='0 0 -2')
    ET.SubElement(d, 'joint', name='door', type='hinge', axis='0 0 1', damping='.01')
    ET.SubElement(d, 'geom', name='door', type='box', size='.1 .004 .032', pos='-.1 0 0', mass='2', rgba=WOOD, friction='.3 .005 .0001', group='1')
    ET.SubElement(d, 'geom', name='knob', type='sphere', size='.009', pos='-.18 -.012 0', mass='.01', rgba=STEEL, group='1')
    env.reset_from_xml_string(ET.tostring(root, encoding='unicode'))
    env.home = env.sim.get_state().flatten()
    return env


def load(env, name, init, speed=.16):
    """Deterministic per (group, init). Returns the state dict; st['stop'] = True freezes the belts."""
    group = {'cushion': 'block', 'open': 'block', 'door_free': 'door', 'toss_block': 'toss', 'ramp_cushion': 'ramp'}.get(name, name)
    rng = np.random.default_rng([sum(map(ord, group)), init])
    j, k = rng.uniform(-1, 1, 4), rng.uniform(.9, 1.1)
    m, d = env.sim.model._model, env.sim.data._data
    pos, vel, ball, v, door = {}, {}, None, (0, 0, 0), None
    props = {}
    m.body_pos[m.body('door').id] = [0, 0, -2]

    def put(n, x, y, z, quat=(1, 0, 0, 0)):
        props[n] = [x, y, TABLE_Z + z], quat
    if name == 'pass':
        pos, vel = {C: (-.10, -.34), P: (.08, .05)}, {C: (0, .08)}
    if name == 'overtake':
        pos, vel = {C: (-.10, -.36), P: (.06, -.22)}, {C: (0, .10), P: (0, .04)}
    if name == 'oncoming':
        pos, vel = {C: (-.10, -.34), P: (.08, .34)}, {C: (0, .08), P: (0, -.04)}
    if name == 'bump':
        pos, vel = {C: (-.16, -.05), P: (.06, -.02), M: (.06, -.36)}, {M: (0, .05)}
    if group == 'ramp':
        a = np.deg2rad(3)                                   # 24 cm long, high end at the left, ends on the table
        put('ramp', -.02, -.28, .12 * np.sin(a) + .001, (np.cos(a / 2), -np.sin(a / 2), 0, 0))
        ball = (-.02 + .02 * j[0], -.385 + .01 * j[1], .12 * np.sin(a) + .105 * np.tan(a) + .006 + R)
    if group == 'toss':
        ball, v = (.02 + .03 * j[0], -.25 + .03 * j[1], .15), (.02 * j[2], .28 * k, 2.6)
    if name == 'toss_block':                                # dyn5: two causes in a row; the thing lies across the ball's way
        put('block', .02, .17, .03, (.5 ** .5, 0, 0, .5 ** .5))
    if name == 'ramp_cushion':
        put('cushion', -.02, .19, .03, (.5 ** .5, 0, 0, .5 ** .5))
    if group == 'block':
        ball, v = (.30, .04 * j[1], R + .001), (-speed * k, .005 * j[2], 0)
        if name != 'open':
            put(name, -.18 - {'block': .02, 'cushion': .04}[name], 0, .03)
    if group == 'door':
        x, y = -.02, .22                                    # middle of the cabinet front; it opens to the left in the image, hinge on the camera's side
        put('cabinet_l', x - .104, y + .064, .035), put('cabinet_r', x + .104, y + .064, .035), put('cabinet_b', x, y + .12, .035), put('cabinet_t', x, y + .064, .074)
        m.body_pos[m.body('door').id] = [x + .1, y, TABLE_Z + .036]
        door = .35 * k
        pos = {C: (x - .05 + .01 * j[0], y - (.07 if name == 'door' else .26)), P: (-.10, -.30)}
    mujoco.set_mjcb_control(None)
    for i in range(m.npair):
        if f'belt_{C}' in (m.geom(m.pair_geom1[i]).name, m.geom(m.pair_geom2[i]).name):
            m.pair_friction[i, :2] = .95
    mujoco.mj_resetData(m, d)
    env.sim.set_state_from_flattened(env.home)
    for i, o in enumerate(S.OBJS):
        a = m.joint(f'{o}_joint0').qposadr[0]
        xy = np.array(pos[o]) + .01 * rng.uniform(-1, 1, 2) * (group != 'door') if o in pos else (3., i)
        d.qpos[a:a + 7] = [*xy, TABLE_Z + S.LIFT + S.REST[o], *S.QUAT[o]]
    for n in PROPS:
        i = m.body_mocapid[m.body(n).id]
        d.mocap_pos[i], d.mocap_quat[i] = props.get(n, ([0, 0, -2], (1, 0, 0, 0)))
    qa, va = m.joint('ball').qposadr[0], m.joint('ball').dofadr[0]
    d.qpos[qa:qa + 7] = [*(np.add(ball, (0, 0, TABLE_Z)) if ball else (4, 0, 1)), 1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    robot = env.env.robots[0]
    robot.controller.update(force=True)
    robot.controller.reset_goal()
    robot.gripper.current_action = np.zeros_like(robot.gripper.current_action)
    st = {'t0': d.time, 'stop': False, 'props': props}
    if ball:
        d.qvel[va:va + 6] = [*v, *((-v[1] / R, v[0] / R, 0) if group != 'toss' else (0, 0, 0))]       # rolling without slipping
    adr = {o: [m.joint(f'belt_{o}_{ax}').dofadr[0] for ax in 'xy'] for o in S.OBJS}
    hinge = m.joint('door')

    def drive(m_, d_):
        for o in S.OBJS:
            d_.qvel[adr[o]] = np.multiply(vel.get(o, (0, 0)), k) * (not st['stop'])
        if not ball:
            d_.qvel[va:va + 6] = 0
        d_.qvel[hinge.dofadr[0]] = door if door and 1.5 < d_.time - st['t0'] and d_.qpos[hinge.qposadr[0]] < 1.75 and not st['stop'] else 0
    mujoco.set_mjcb_control(drive)
    return st


def where(env, o):
    if o == 'door':
        return env.sim.data._data.geom_xpos[env.sim.model._model.geom('knob').id].copy()
    return env.sim.data._data.xpos[env.sim.model._model.body(o if o == 'ball' else f'{o}_main').id].copy()
