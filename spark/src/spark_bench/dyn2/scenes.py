"""Scenes 51-54 (LLM): the milk turns off in all of them; the picture of the belts and a note tell whether the plate will.
Lanes: every object on a lane moves the same way at the same place (belt corner, faster belt, stop station, shuttle). Conveyor physics and table from dynfield."""
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco
import numpy as np

from spark_bench.dynfield import scenes as S
from spark_bench.dynfield.scenes import C, M, P, W


@dataclass
class Lane:
    name: str
    skill: str
    start: tuple          # lane origin: where the target starts
    legs: object          # rng -> [(seconds, velocity)], the last leg goes on
    target: str
    head: float           # the milk is this many seconds ahead on the lane (0: no milk)
    watch: float          # all methods only look during this time
    still: dict           # objects at rest
    other: object = None  # the milk is on another lane after all (misleading)


CH = {C: (-.10, -.10)}


def fork(t, turn):
    return [(t, (.025, 0)), (99, (0, .025) if turn else (.025, 0))]


LANES = {
    21: Lane('corner_push', 'push', (-.30, .24), lambda r: [(r.uniform(7.5, 9.5), (.03, 0)), (99, (0, .03))], P, 5.2, 6.3, CH),
    22: Lane('faster_push', 'push', (-.28, .26), lambda r: [(r.uniform(7.5, 9.5), (.025, 0)), (99, (.06, 0))], P, 4.5, 6, CH),
    23: Lane('station_push', 'push', (-.32, .26), lambda r: [(r.uniform(7, 8.5), (.04, 0)), (1.5, (0, 0)), (99, (.04, 0))], P, 4.5, 6, CH),
    24: Lane('shuttle_push', 'push', (-.20, .26), lambda r: [(d, v) for d in [r.uniform(2.5, 3.5)] for _ in range(80) for v in ((.03, 0), (-.03, 0))], P, 0, 8, CH),
    25: Lane('corner_pick', 'place', (-.15, -.42), lambda r: [(r.uniform(3.5, 4.5), (0, .12)), (99, (.12, 0))], C, 1.5, 2.6, {P: (.12, -.15)}),
    # sorter: the milk turned off, the bottle behind it went straight on, the plate does one or the other
    26: Lane('fork_push', 'push', (-.34, .24), lambda r: fork(r.uniform(10.3, 11.3), True), P, 8.2, 8.6, CH),
    # controls
    31: Lane('uniform_push', 'push', (-.30, .26), lambda r: [(99, (.03, 0))], P, 4.5, 6, CH),
    32: Lane('misleading_push', 'push', (-.30, .24), lambda r: [(99, (.03, 0))], P, 5.2, 6.3, CH,
             other=lambda r: [(r.uniform(7.5, 9.5), (.03, 0)), (99, (0, .03))]),
}
NOTES = {     # states 0-9 use note init % 5 (52: init // 2); states from 100 on are for debugging
    51: [''] * 5,
    52: ['', '', 'The milk expires tomorrow.', 'The belts were cleaned this morning.', ''],
    53: ['Food goes onto the side belt, dishes stay on the main belt.', 'Drinks are diverted to the fridge, everything else continues straight on.', 'Only cartons branch off here.',
         'The side belt is for things that must be kept cold.', 'Tableware never leaves the main belt.'],
    54: ['Everything for table 2 takes the side belt: the milk and the plate.', 'The main belt is closed behind the junction today.', 'All items branch off here.',
         'The side belt leads to the breakfast table, where both the milk and the dishes are needed.', 'Nothing may continue straight on, the end of the main belt is under repair.'],
}
NOTES2 = {    # states 10-19, for the second wording of the question
    51: [''] * 5,
    52: ['The plate is new.', '', 'Breakfast is at eight.', '', 'The belt is a bit noisy today.'],
    53: ['The side belt ends in the milk crate.', 'The cook waits for clean plates at the far end of the main belt.', 'A sensor kicks out everything taller than a hand, flat things pass.',
         'Perishable goods are taken off the main belt here.', 'Apart from the milk, nothing is sent to the side today.'],
    54: ['There is no way through straight ahead this week.', 'All traffic is redirected to the side belt.', 'The far half of the main belt has been switched off, so the sorter clears everything to the side.',
         'Plates and drinks are both collected at the end of the side belt.', 'The sorter is stuck in the position it had for the milk.'],
}
DEV = {51: [''], 52: ['', 'It is raining outside.'], 53: ['Groceries leave the main belt, crockery does not.', 'Milk turns off here, plates go straight on.'], 54: ['Every object turns off here.', 'Milk and plates both go to the side belt.']}


def note(sid, init):
    if 10 <= init < 20:
        return NOTES2[sid][(init - 10) // 2 if sid == 52 else init % 5]
    return DEV[sid][init % len(DEV[sid])] if init >= 100 else NOTES[sid][init // 2 if sid == 52 else init % 5]


def make_env(render):
    """dynfield's table plus two painted belts (no contact), placed by load()."""
    env = S.make_env(render)
    root = ET.fromstring(env.sim.model.get_xml())
    for n in ('main', 'side'):
        ET.SubElement(root.find('worldbody'), 'geom', name=f'paint_{n}', type='box', size='.1 .1 .0005', pos='0 0 -1', contype='0', conaffinity='0', group='1', rgba='.22 .24 .27 1')
    env.reset_from_xml_string(ET.tostring(root, encoding='unicode'))
    env.home = env.sim.get_state().flatten()
    return env


def paint(m, name, lo, hi):
    g = m.geom(f'paint_{name}').id
    m.geom_pos[g] = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, S.TABLE_Z + .0005]
    m.geom_size[g] = [(hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2, .0005]


WATCH = {13: 6.0}         # dynfield scene 13: the plate turns at random times


def along(legs, t):
    """Displacement and velocity after t seconds on the lane."""
    x = np.zeros(2)
    for i, (d, v) in enumerate(legs):
        if t < d or i == len(legs) - 1:                                          # the last leg goes on (SPARK needs over 100 s)
            return x + np.multiply(v, t), np.array(v, float)
        x, t = x + np.multiply(v, d), t - d


def load(env, sid, init):
    """-> scene, belt switch, seconds to watch, true position of the target at a time (expert only)"""
    if sid in WATCH:
        s, st = S.load(env, sid, init)
        return s, st, WATCH[sid], None
    base, eps = (sid // 100, sid % 100 / 100) if sid > 100 else (sid, 0)          # 2120: scene 21, the milk 20 % faster
    if sid in NOTES:
        base = 21
    ln, rng = LANES[base], np.random.default_rng(1000 * base + init)
    legs, head = {ln.target: ln.legs(rng)}, {ln.target: 0.}
    if ln.head:
        legs[M] = ln.other(rng) if ln.other else [(d / (1 + eps), tuple(np.multiply(v, 1 + eps))) for d, v in legs[ln.target]]
        head[M] = ln.head / (1 + eps)
    if sid == 53 or (sid == 52 and init % 2):                                    # the milk turned off, the plate goes straight on
        legs[P] = [(99, (.03, 0))]
    if base == 26:
        legs[P], legs[M], legs[W], head[W] = fork(legs[P][0][0], init % 2 == 0), legs[P], fork(0, False), 4.2     # even states turn off
    start = {o: np.add(ln.start, along(l, head[o])[0]) for o, l in legs.items()}
    same = np.random.default_rng(5000 + init)
    jit, pos = np.random.default_rng(100 * sid + init), {}                        # S.load adds this jitter; lane objects must not have it
    for o in S.OBJS:
        if o in ln.still or o in start:
            e = jit.uniform(-.015, .015, 2)
            pos[o] = ln.still[o] + (same.uniform(-.015, .015, 2) - e) * (sid in NOTES) if o in ln.still else start[o] - e      # 51-54: the same box position
    S.SCENES[sid] = S.Scene(ln.name, ln.skill, pos)
    s, st = S.load(env, sid, init)
    m = env.sim.model._model
    if sid in NOTES:
        x, b = ln.start[0] + along(legs[M], 60)[0][0], .08                       # belts 16 cm wide; a bend (51) or a junction
        paint(m, 'main', (-.5, ln.start[1] - b), (x + b if sid == 51 else .5, ln.start[1] + b))
        paint(m, 'side', (x - b, ln.start[1] + b), (x + b, .6))
    adr = {o: [m.joint(f'belt_{o}_{ax}').dofadr[0] for ax in 'xy'] for o in S.OBJS}

    def belts(m_, d_):
        for o in S.OBJS:
            d_.qvel[adr[o]] = along(legs[o], d_.time - st['t0'] + head[o])[1] if o in legs and not st['stop'] else 0
    mujoco.set_mjcb_control(belts)
    return s, st, ln.watch, lambda t: start[ln.target] + along(legs[ln.target], t)[0]


def success(env, s):
    """dynfield's test without 'the milk still stands': it has left on its belt."""
    c, p = S.truth(env, C), S.truth(env, P)
    if s.skill == 'push':
        return S.success(env, s)
    return bool(np.linalg.norm(c[:2] - p[:2]) < 0.06 and S.TABLE_Z < c[2] < S.TABLE_Z + 0.06)
