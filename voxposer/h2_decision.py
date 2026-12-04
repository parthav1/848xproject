"""H2: whole-arm, time-aware go / hold / evade decision with hold risk (plan.md H2).

Shared by E4a (branch h2, challenges/h2/e4a.py) and H1's T2 tier: an `H2` instance replaces
recovery.NoH2 (same assess / execute contract).

- Obstacles are oracle boxes: an observation is dict(time_s, boxes=[dict(position, size), ...]), same
  box order in every observation. The forecast is constant velocity from two observations.
- A plan is a list of commanded joint configurations, one per simulation step, plan[0] = now. Its swept
  volume is checked with a kinematic ghost Panda (a second, static, non-respondable copy of panda.ttm,
  so the live arm is never moved) against each forecast box inflated by MARGIN. State j is checked
  against the forecast at now + j dt and now + (j-1) dt, the evaluator's two-state rule.
- decide(): go if the next `horizon` steps are clear; else the shortest hold d <= HOLD_MAX whose
  "hold d, then continue" plan is clear (hold risk is scored, not assumed); else the first clear evade
  candidate (native OMPL plans around the forecast boxes, from plan_candidates); else the option
  (go / hold / candidate) whose first predicted contact is latest.

Low-level choices (not in plan.md, see the h2 E4a README): MARGIN 1 cm (measured commanded-vs-executed
link lag <= 7.3 mm), hold grid 0.25-2 s, forecast boxes every 0.1 s over H for the planner, OMPL
parameters of challenges/native_path_bank.py, the latest-contact fallback.
"""
import math

import numpy as np
from pyrep.backend import sim
from pyrep.const import ConfigurationPathAlgorithms, ObjectType, PrimitiveShape
from pyrep.errors import ConfigurationError, ConfigurationPathError
from pyrep.objects.shape import Shape
from pyrep.robots.arms.panda import Panda

from path_adapter import NonDuplicatePath

H = 1.0            # prediction horizon, s (plan.md H2 [choice])
MARGIN = .01       # forecast box inflation per side, m
HOLD_STEP, HOLD_MAX = .25, 2.
SWEEP_DT = .1      # spacing of the forecast boxes the planner avoids, s
PANDA_TTM = '/fs/gamma-projects/FFD3D/Junhui/RLBench/rlbench/robot_ttms/panda.ttm'
EE = ['Panda_gripper', 'Panda_leftfinger_respondable', 'Panda_rightfinger_respondable']


def forecast(previous, latest, static=False):
    """Constant-velocity forecast per box; static=True assumes every box stays where last seen."""
    dt = latest['time_s'] - previous['time_s']
    return [dict(t0=latest['time_s'], p0=np.asarray(b['position'], dtype=float), size=float(b['size']),
                 v=np.zeros(3) if static else (np.asarray(b['position']) - np.asarray(a['position']))/dt)
            for a, b in zip(previous['boxes'], latest['boxes'])]


def predicted(box, time_s):
    return box['p0'] + box['v']*(time_s - box['t0'])


def commanded(arm, configurations, dt):
    """PyRep's RML timing of a configuration path as one joint target per step
    (same arithmetic as ArmConfigurationPath._step_motion; reproduces executed paths to 1e-3 rad)."""
    path = NonDuplicatePath(arm, configurations)
    points, n = path._path_points, arm.get_joint_count()
    if len(path) == 1:
        return [points.copy()]
    handle, lengths = path._get_rml_handle(), path._get_path_point_lengths()
    targets = []
    while True:
        state, pos_vel_accel = sim.simRMLStep(handle, dt, 1)
        position = pos_vel_accel[0]
        for i in range(len(lengths)-1):
            if lengths[i] <= position <= lengths[i+1] or i == len(lengths)-2:
                t = (position-lengths[i])/(lengths[i+1]-lengths[i])
                targets.append(points[n*i:n*i+n] + (points[n*(i+1):n*(i+1)+n]-points[n*i:n*i+n])*t)
                break
        if state == 1:
            sim.simRMLRemove(handle)
            return targets


class Ghost:
    """Kinematic copy of the live Panda for forward kinematics, IK and swept-volume checks."""

    def __init__(self, pyrep, arm):
        self.live_shapes = [s for s in arm.get_objects_in_tree(object_type=ObjectType.SHAPE) if s.is_collidable()]
        self.names = [s.get_name() for s in self.live_shapes]
        base = pyrep.import_model(PANDA_TTM)
        base.set_pose(arm.get_pose())
        sim.simSetModelProperty(base.get_handle(), sim.simGetModelProperty(base.get_handle()) | sim.sim_modelproperty_not_dynamic)
        shapes = {s.get_name(): s for s in base.get_objects_in_tree(object_type=ObjectType.SHAPE, exclude_base=False)}
        for shape in shapes.values():
            shape.set_dynamic(False)
            shape.set_respondable(False)
            shape.set_renderable(False)
            shape.set_collidable(False)
        suffix = base.get_name()[len('Panda'):]   # '#0' for the first copy
        self.shapes = [shapes[name + suffix] for name in self.names]
        self.arm = Panda(count=int(suffix[1:]) + 1)
        self.ee = [self.names.index(n) for n in EE]
        self.all = list(range(len(self.names)))
        self.probes = {}
        # Exact prefilter for first_contact: a sphere around each shape's local bounding box encloses its mesh,
        # so a shape whose sphere does not reach an (axis-aligned) probe cannot collide with it.
        boxes = np.array([s.get_bounding_box() for s in self.shapes])   # [minx, maxx, miny, maxy, minz, maxz], local
        lo, hi = boxes[:, 0::2], boxes[:, 1::2]
        self.sphere_centre = (lo + hi)/2
        self.sphere_radius = np.linalg.norm(hi - lo, axis=1)/2 + 1e-6
        self.fk_cache = {}

    def set(self, joints):
        for joint, value in zip(self.arm.joints, joints):
            sim.simSetJointPosition(joint.get_handle(), float(value))

    def ik(self, seed, position, quaternion_xyzw):
        """Jacobian IK on the ghost from `seed` (no sampling). Raises PyRep's IKError if it fails."""
        self.set(seed)
        return np.asarray(self.arm.solve_ik_via_jacobian(list(position), quaternion=list(quaternion_xyzw)))

    def probe(self, size):
        if size not in self.probes:
            self.probes[size] = Shape.create(PrimitiveShape.CUBOID, [size + 2*MARGIN]*3, static=True,
                                             respondable=False, renderable=False, position=[0, 0, 4])
            self.probes[size].set_collidable(False)
        return self.probes[size]

    def matrices(self, joints):
        """World matrices (n_shapes, 3, 4) of the ghost shapes at `joints`, cached per configuration."""
        key = np.asarray(joints, dtype=float).tobytes()
        if key not in self.fk_cache:
            self.set(joints)
            self.fk_cache[key] = np.array([s.get_matrix()[:3] for s in self.shapes])
        return self.fk_cache[key]

    def touches_now(self, joints, boxes, time_s, indices):
        """Does the ghost at `joints` touch any forecast box at time_s (inflated by MARGIN)?"""
        return self.first_contact([joints], time_s, 0., boxes, indices) is not None

    def first_contact(self, plan, now, dt, boxes, indices):
        """First predicted contact time (s after now) of `plan` with the forecast `boxes`, or None.
        Same result as first_contact_reference: the mesh checks run in the same (state, time, box) order, but
        only where a shape's enclosing sphere reaches the probe (decisions.md 41; verified by test_h2_sim.py
        and e4a.py --verify-contact)."""
        if not plan or not boxes:
            return None
        idx = np.asarray(indices)
        m = np.array([self.matrices(q) for q in plan])[:, idx]                         # (J, L, 3, 4)
        centres = np.einsum('jlab,lb->jla', m[..., :3], self.sphere_centre[idx]) + m[..., 3]   # (J, L, 3)
        radius = self.sphere_radius[idx]
        half = np.array([b['size']/2 + MARGIN for b in boxes])                         # (B,)
        times = now + dt*np.arange(len(plan))
        positions = np.array([[predicted(b, t) for b in boxes] for t in times])        # (J, B, 3)
        # reach[j, k, b, l]: shape l at state j may touch box b at time index k (k in {j-1, j})
        candidates = []
        for j in range(len(plan)):
            ks = sorted({max(j-1, 0), j})
            gap = np.abs(centres[j][None, None] - positions[ks][:, :, None]) - half[None, :, None, None]
            reach = np.linalg.norm(np.maximum(gap, 0.), axis=-1) <= radius[None, None]   # (K, B, L)
            if reach.any():
                candidates.append((j, ks, reach))
        if not candidates:
            return None
        probes = [self.probe(box['size']) for box in boxes]
        for p in probes:
            p.set_collidable(True)
        try:
            for j, ks, reach in candidates:
                self.set(plan[j])
                for ki, k in enumerate(ks):
                    for bi, p in enumerate(probes):
                        links = idx[reach[ki, bi]]
                        if not len(links):
                            continue
                        p.set_position(positions[k, bi].tolist())
                        for i in links:
                            self.shapes[i].set_collidable(True)
                        hit = any(self.shapes[i].check_collision(p) for i in links)
                        for i in links:
                            self.shapes[i].set_collidable(False)
                        if hit:
                            return j*dt
            return None
        finally:
            for p in probes:
                p.set_collidable(False)

    def first_contact_reference(self, plan, now, dt, boxes, indices):
        """The original exhaustive check (every state, time, box and shape through CoppeliaSim)."""
        probes = [self.probe(box['size']) for box in boxes]
        for i in indices:
            self.shapes[i].set_collidable(True)
        for p in probes:
            p.set_collidable(True)
        try:
            for j, joints in enumerate(plan):
                self.set(joints)
                for k in sorted({max(j-1, 0), j}):
                    for box, p in zip(boxes, probes):
                        p.set_position(predicted(box, now + k*dt).tolist())
                        if any(self.shapes[i].check_collision(p) for i in indices):
                            return j*dt
            return None
        finally:
            for i in indices:
                self.shapes[i].set_collidable(False)
            for p in probes:
                p.set_collidable(False)


def decide(contact, current, remaining, horizon, dt, get_candidates):
    """H2 decision. contact(plan) -> first predicted contact (s) or None; current = commanded joints now;
    remaining = the rest of the current route (one config per step); get_candidates() -> list of
    dict(algorithm, route), called only when go and every hold are predicted unsafe."""
    go = contact([current] + remaining[:horizon])
    if go is None:
        return dict(decision='go')
    for d in np.arange(HOLD_STEP, HOLD_MAX + 1e-9, HOLD_STEP):
        if contact([current]*(round(d/dt)+1) + remaining[:horizon]) is None:
            return dict(decision='hold', hold_s=float(d), go_contact_s=go)
    scored = [(contact([current] + c['route'][:horizon]), c) for c in get_candidates()]
    clear = [c for t, c in scored if t is None]
    if clear:
        return dict(decision='evade', candidate=min(clear, key=lambda c: len(c['route'])), go_contact_s=go)
    hold = contact([current]*(horizon+1))
    options = [(go, 'go', None), (math.inf if hold is None else hold, 'hold', None)]
    options += [(t, 'evade', c) for t, c in scored]
    _, decision, chosen = max(options, key=lambda option: option[0])
    return dict(decision=decision, candidate=chosen, fallback=True, go_contact_s=go, hold_contact_s=hold,
                hold_s=HOLD_STEP if decision == 'hold' else 0.)


def plan_candidates(arm, ghost, current, boxes, now, goal_position, goal_quaternion_xyzw, hide, dt, static=False):
    """Native OMPL plans (SBL, RRTConnect) for the live arm from its current state to the goal pose,
    around static boxes at the forecast positions over [now, now + H] (static: one box per obstacle at
    its last observed position). Boxes touching the arm at `current` are dropped (it has to leave that
    space anyway). Shapes in `hide` (the true obstacles) are non-collidable while planning, so the planner
    sees only forecast geometry. Planning restores the arm state exactly and does not step simulation."""
    times = [0.] if static else np.arange(0., H + 1e-9, SWEEP_DT)
    placed = []
    for box in boxes:
        for tau in times:
            position = predicted(box, now + tau)
            if ghost.touches_now(current, [dict(box, p0=position, v=np.zeros(3), t0=0.)], 0., ghost.all):
                continue
            shape = Shape.create(PrimitiveShape.CUBOID, [box['size'] + 2*MARGIN]*3, static=True, respondable=False,
                                 renderable=False, position=position.tolist())
            shape.set_collidable(True)
            placed.append(shape)
    for shape in hide:
        shape.set_collidable(False)
    found = []
    try:
        for algorithm in ['SBL', 'RRTConnect']:
            try:
                path = arm.get_nonlinear_path(list(goal_position), quaternion=list(goal_quaternion_xyzw),
                    ignore_collisions=False, trials=300, max_configs=10, max_time_ms=10, trials_per_goal=3,
                    algorithm=getattr(ConfigurationPathAlgorithms, algorithm))
            except (ConfigurationError, ConfigurationPathError):  # no IK solution / no path
                continue
            found.append(dict(algorithm=algorithm, start=np.array(current),
                              route=commanded(arm, np.asarray(path._path_points).reshape(-1).tolist(), dt)))
    finally:
        for shape in hide:
            shape.set_collidable(True)
        for shape in placed:
            shape.remove()
    return found, len(placed)


class H2:
    """T2 tier for recovery.Episode (replaces NoH2).

    observations() -> (previous, latest) timestamped box observations (the runner records them every
    simulation step from oracle geometry); hide() -> the true obstacle shapes (hidden from the planner);
    step() advances the simulation one step with the runner's per-step recording (e.g. scene.step).
    The remaining EE waypoints are turned into joints by ghost Jacobian IK, each waypoint reached by its
    own RML segment from the previous one (RLBench's EndEffectorPoseViaPlanning stops at every waypoint).
    Approximations: joint-space segments instead of RLBench's Cartesian linear path; the ghost's fingers
    stay open."""

    def __init__(self, pyrep, arm, observations, hide, step, dt):
        self.arm, self.observations, self.hide, self.step, self.dt = arm, observations, hide, step, dt
        self.ghost = Ghost(pyrep, arm)
        self.horizon = round(H/dt)
        self.log = []

    def remaining_plan(self, traj_world, i):
        q = np.asarray(self.arm.get_joint_target_positions())
        plan, configs = [], [q]
        for waypoint in traj_world[i+1:]:
            w, x, y, z = waypoint[1]
            configs.append(self.ghost.ik(configs[-1], waypoint[0], [x, y, z, w]))
            plan += commanded(self.arm, np.concatenate(configs[-2:]).tolist(), self.dt)
            if len(plan) > self.horizon:
                break
        return q, plan, traj_world[-1]

    def assess(self, env, traj_world, i):
        previous, latest = self.observations()
        if previous is None or not latest['boxes']:
            return None
        boxes = forecast(previous, latest)
        now = latest['time_s']
        current, remaining, goal = self.remaining_plan(traj_world, i)

        def contact(plan):
            return self.ghost.first_contact(plan, now, self.dt, boxes, self.ghost.all)

        def candidates():
            w, x, y, z = goal[1]
            return plan_candidates(self.arm, self.ghost, current, boxes, now, goal[0], [x, y, z, w],
                                   self.hide(), self.dt)[0]
        d = decide(contact, current, remaining, self.horizon, self.dt, candidates)
        self.log.append(dict(time_s=now, waypoint=i, **{k: v for k, v in d.items() if k != 'candidate'}))
        return None if d['decision'] == 'go' else d

    def execute(self, assessment, env):
        """hold: keep the current joint targets for hold_s; evade: follow the candidate route. The caller
        replans afterwards (recovery.Episode.step_hook returns 'replan')."""
        if assessment['decision'] == 'hold':
            q = self.arm.get_joint_target_positions()
            for _ in range(round(assessment['hold_s']/self.dt)):
                self.arm.set_joint_target_positions(q)
                self.step()
            return
        assert assessment['decision'] == 'evade', assessment
        for q in assessment['candidate']['route']:
            self.arm.set_joint_target_positions(q)
            self.step()
