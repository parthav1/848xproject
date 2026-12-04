"""Evaluator-only perturbations (policies never read these records). Two parts:

1. AfterGraspPerturbation (`--perturb`, h1 integration checks):
Evaluator-only perturbations injected by phase (plan.md section 4.5), for integration checks.

Phase trigger (gripper event, the same for every method): an object is attached to the gripper in the
simulator, and the tip has come down 5 cm from the highest point it reached since the attachment, i.e.
the start of the transport descent after the lift. Fires once. Policies never read these records; the
`required_tier` label is for the offline wrong-recovery metric only.

  slip           release the attachment and put the object back at the pose it had when it was grasped
  move:<name>:<dx>:<dy>[:<scene object>...]  translate the exposed object <name> by (dx, dy) m, together
                 with the named scene objects (e.g. the task's `success` proximity sensor inside a bin, which is
                 not a child of the bin; without it the RLBench success condition stays at the old place)

2. FamilyInjector (`--family`, E2 benchmark families):
E2 paired perturbation families (plan.md section 5, decisions.md 19-24). Evaluator-only: policies never read
these records. `--family <name>:<A|B>` in run_voxposer.py; `--family-oracle` hands control to a scripted oracle
right after the level's last event (solvability check).

Hooks (chained into the episode loop, nothing replaced):
  on_step(step)          from run_voxposer.observe, i.e. RLBench's scene step callback, every simulator step
  before_gripper(cmd)    from run_voxposer.upstream_action, between the arm part and the gripper part of an action

Event timing is a task phase, from the runner's sub-task log (`subtasks`, the composer calls in order) plus
gripper attachment and tip progress, never wall-clock:
  approach   nothing attached, current sub-task names the target object, tip moved >= APPROACH_M since it started
  near       nothing attached, current sub-task names the target object, tip within NEAR_M of the top centre of
             the target's AABB (umbrella: the handle; LampOff v1 runs used the object position, exploratory only)
  closing    before_gripper: an open gripper is commanded closed, nothing attached, sub-task names the target
  transport  target attached, current sub-task names the place object, tip moved >= TRANSPORT_M since it started
  after      tip path length >= AFTER_M since the previous event of this level (secondary perturbation)
  late       transport, and the tip is within LATE_M (horizontal) of the place object: the end of the transport
  lift       target attached, in a sub-task after the one that grasped it, tip moved >= TRANSPORT_M since that
             sub-task started (umbrella: 'back to default pose' pulls it out of the stand)

Actions:
  move       translate an object (and its non-child companions, e.g. the bin's `success` sensor) horizontally by
             MOVE_M; direction = first of +y, -y, +x, -x whose new AABB stays on the workspace and clears the other
             task objects by 1 cm, chosen from the initial scene so both levels of a pair use the same vector
  slip       release the attachment and lower the object SLIP_DROP_M below the fingers; it then falls physically
  obstacle   static respondable OBSTACLE_M cube centred on the replayed bank episode's recorded tip path (same
             sub-task), OBSTACLE_AHEAD_M of path length after the point where that recording met the same phase
             predicate (B0 replays that path exactly up to the event; VoxPoser paths are curved, so a straight
             line to the goal misses them); transient = removed after TRANSIENT_S sim seconds
  hood       non-collidable, non-respondable, renderable box over the object (+ STALE_M + 2 cm margin) for HOOD_S
             sim seconds; optionally the object moves STALE_M under it
  displace   robot joints set to the IK solution for the tip moved DISPLACE_M straight up (same orientation), motor
             targets too (an external push the controller then holds). Vertical: a lateral push at grasp closure
             puts a finger inside the object (the pilot flagged it implausible)
  cover      rubbish: a lid (plate + handle) on the bin; lamp: an upside-down cup over the button (both respondable)
  lid_on     semantic_lid (decisions 45): the lid lies on the table from the start (nearest spot 3 cm clear of every
             task object), exposed to the LLM as 'lid' (object list and masks) in every level; B puts it onto the bin
"""
import json

import numpy as np
from pyrep.const import PrimitiveShape
from pyrep.objects.object import Object
from pyrep.objects.shape import Shape

DESCENT_M = 0.05


class AfterGraspPerturbation:
    def __init__(self, spec, env, output, clock):
        kind, *args = spec.split(':')
        assert kind in ('slip', 'move'), spec
        self.kind, self.env, self.output, self.clock = kind, env, output, clock
        if kind == 'move':
            self.target = args[0]
            self.delta = np.array([float(args[1]), float(args[2]), 0.])
            self.companions = args[3:]
        self.attached = self.attach_pose = self.peak_z = None
        self.records = []

    def __call__(self, step):
        if self.records:
            return
        gripper = self.env.task._robot.gripper
        tip_z = self.env.task._robot.arm.get_tip().get_position()[2]
        grasped = gripper.get_grasped_objects()
        if self.attached is not None and self.attached not in grasped:   # released by the policy first
            self.attached = None
        if self.attached is None:
            if grasped:
                self.attached, self.attach_pose, self.peak_z = grasped[0], grasped[0].get_pose(), tip_z
            return
        self.peak_z = max(self.peak_z, tip_z)
        if tip_z > self.peak_z - DESCENT_M:
            return
        if self.kind == 'slip':
            obj = self.attached
            before = obj.get_position()
            gripper.release()
            obj.set_pose(self.attach_pose)
            obj.reset_dynamic_object()
            label = 'T4'
        else:
            obj = Shape(self.env.name2ids[self.target][0])
            before = obj.get_position()
            obj.set_position(before + self.delta)
            for name in self.companions:
                companion = Object.get_object(name)
                companion.set_position(companion.get_position() + self.delta)
            label = 'T1'
        after = obj.get_position()
        displacement = float(np.linalg.norm(after - before))
        self.records.append(dict(kind=self.kind, object=obj.get_name(), step=step, t_sim=self.clock(),
                                 before=before.tolist(), after=after.tolist(), displacement_m=displacement,
                                 valid=displacement > 0.02, required_tier=label,
                                 companions=[] if self.kind == 'slip' else
                                 {n: Object.get_object(n).get_position().tolist() for n in self.companions},
                                 trigger=f'attached and tip {DESCENT_M} m below its peak since attachment'))
        (self.output / 'perturbations.json').write_text(json.dumps(self.records, indent=2))


# ======== E2 benchmark families (FamilyInjector) ========
APPROACH_M, NEAR_M, TRANSPORT_M, AFTER_M = 0.10, 0.06, 0.05, 0.08
MOVE_M, STALE_M, DISPLACE_M, SLIP_DROP_M = 0.08, 0.05, 0.06, 0.03
OBSTACLE_M, OBSTACLE_AHEAD_M, TRANSIENT_S, HOOD_S = 0.08, 0.15, 1.0, 1.0
# hardened once (plan.md E2a rule: B1 >= 90% on both levels of phase and stale in E2a v2): later phase, larger shift
LATE_M, MOVE_HARD_M, STALE_HARD_M = 0.10, 0.12, 0.10
# diagnostic: VoxPoser's _preprocess_avoidance_map zeroes occupancy within 15 voxels (~15-20 cm) of the start, so an
# obstacle OBSTACLE_AHEAD_M = 15 cm ahead is never avoided by any replan; obstacle_far places it 30 cm ahead
OBSTACLE_AHEAD_FAR_M = 0.30
SETTLE_STEPS = 40          # slip: object pose recorded this many steps after the release
ORACLE_MAX_STEPS = 1500
UMBRELLA_LIFT_M = 0.30     # oracle lift (the umbrella is ~25 cm long, the stand 20 cm)

# Exposed (VoxPoser) names. place = object of the transport phase; oracle_attached_from = first RLBench waypoint
# the oracle runs when the target is already held.
TASKS = {
    'PutRubbishInBin': dict(target='rubbish', place='bin', companions={'bin': ['success']},
                            distractors=['tomato1', 'tomato2'], oracle_attached_from=3),
    'LampOff': dict(target='button', place=None, companions={}, distractors=[], oracle_attached_from=None),
    # the assembly (stand + the umbrella standing in it) moves together; the success sensor is the stand's child
    'TakeUmbrellaOutOfUmbrellaStand': dict(target='umbrella', place='stand', companions={'stand': ['umbrella']},
                                           distractors=[], oracle_attached_from=None),
}
# family -> level -> [(phase, action, role, required tier, detail)]; 'place' / 'target' / 'distractor' resolve per
# task. Required tier (plan.md H1 table; labels for the offline wrong-recovery metric, never read by a policy):
# T0 continue, T1 local map re-evaluation, T2 hold/evade, T3 re-observe, T4 re-enter the earliest invalid sub-task,
# T5 re-query the suffix. 'none' = a no-op event at the same phase (slip A), so the level has a time stamp.
FAMILIES = {
    'PutRubbishInBin': {
        'phase': dict(A=[('approach', 'move', 'place', 'T1', 'bin map of a later sub-task, at its start')],
                      B=[('transport', 'move', 'place', 'T1', 'bin map of the current sub-task, now')]),
        'slip': dict(A=[('transport', 'none', None, 'T0', 'still held')],
                     B=[('transport', 'slip', 'target', 'T4', 'holding(rubbish) false: re-enter the grasp')]),
        'relevance': dict(A=[('approach', 'move', 'distractor', 'T0', 'distractor not read by the sub-task')],
                          B=[('approach', 'move', 'target', 'T1', 'grasp target of the current sub-task')]),
        'obstacle': dict(A=[('transport', 'obstacle', 'transient', 'T2', 'hold')],
                         B=[('transport', 'obstacle', 'persistent', 'T2', 'evade')]),
        'stale': dict(A=[('transport', 'hood', 'place', 'T3', 'then T0 (not moved)')],
                      B=[('transport', 'hood_move', 'place', 'T3', 'then T1 (moved while occluded)')]),
        'secondary': dict(A=[('transport', 'move', 'place', 'T1', 'single change')],
                          B=[('transport', 'move', 'place', 'T1', 'first change'),
                             ('after', 'move_again', 'place', 'T1', 're-decide during the recovery')]),
        'displacement': dict(A=[('approach', 'displace', None, 'T0', 'joint path tracking undoes it')],
                             B=[('closing', 'displace', None, 'T4', 'grasp closes above the object: re-enter the grasp')]),
        'semantic': dict(A=[('approach', 'move', 'place', 'T1', 'geometric change')],
                         B=[('approach', 'cover', 'place', 'T5', 'relation change: the lid must be removed first')]),
        'obstacle_far': dict(A=[('transport', 'obstacle', 'transient_far', 'T2', 'hold')],
                             B=[('transport', 'obstacle', 'persistent_far', 'T2', 'evade')]),
        # decisions 43: E3 names. occlusion = stale_hard (full occlusion of the bin late in transport)
        'occlusion': dict(A=[('late', 'hood', 'place', 'T3', 'then T0 (not moved)')],
                          B=[('late', 'hood_move_hard', 'place', 'T3', 'then T1 (moved while occluded)')]),
        'semantic_lid': dict(N=[], A=[('approach', 'move', 'place', 'T1', 'geometric change')],
                             B=[('approach', 'lid_on', 'place', 'T5', 'relation change: the lid must be removed first')]),
        'phase_hard': dict(A=[('approach', 'move_hard', 'place', 'T1', 'bin map of a later sub-task, at its start')],
                           B=[('late', 'move_hard', 'place', 'T1', 'bin map of the current sub-task, end of transport')]),
        'stale_hard': dict(A=[('late', 'hood', 'place', 'T3', 'then T0 (not moved)')],
                           B=[('late', 'hood_move_hard', 'place', 'T3', 'then T1 (moved while occluded)')]),
    },
    'TakeUmbrellaOutOfUmbrellaStand': {
        'phase': dict(A=[('approach', 'move', 'place', 'T1', 'stand + umbrella moved during the approach')],
                      B=[('near', 'move', 'place', 'T1', 'stand + umbrella moved within NEAR_M of the handle')]),
        'slip': dict(A=[('lift', 'none', None, 'T0', 'still held')],
                     B=[('lift', 'slip', 'target', 'T4', 'holding(umbrella) false: re-enter the grasp')]),
        'obstacle': dict(A=[('lift', 'obstacle', 'transient', 'T2', 'hold')],
                         B=[('lift', 'obstacle', 'persistent', 'T2', 'evade')]),
        'obstacle_far': dict(A=[('lift', 'obstacle', 'transient_far', 'T2', 'hold')],
                             B=[('lift', 'obstacle', 'persistent_far', 'T2', 'evade')]),
        'stale': dict(A=[('approach', 'hood', 'place', 'T3', 'then T0 (not moved)')],
                      B=[('approach', 'hood_move', 'place', 'T3', 'then T1 (moved while occluded)')]),
        'secondary': dict(A=[('approach', 'move', 'place', 'T1', 'single change')],
                          B=[('approach', 'move', 'place', 'T1', 'first change'),
                             ('after', 'move_again', 'place', 'T1', 're-decide during the recovery')]),
        'displacement': dict(A=[('approach', 'displace', None, 'T0', 'joint path tracking undoes it')],
                             B=[('closing', 'displace', None, 'T4', 'grasp closes above the handle: re-enter the grasp')]),
    },
    'LampOff': {
        'phase': dict(A=[('approach', 'move', 'target', 'T1', 'during the approach')],
                      B=[('near', 'move', 'target', 'T1', 'within NEAR_M of the button')]),
        'obstacle': dict(A=[('approach', 'obstacle', 'transient', 'T2', 'hold')],
                         B=[('approach', 'obstacle', 'persistent', 'T2', 'evade')]),
        'stale': dict(A=[('approach', 'hood', 'target', 'T3', 'then T0 (not moved)')],
                      B=[('approach', 'hood_move', 'target', 'T3', 'then T1 (moved while occluded)')]),
        'secondary': dict(A=[('approach', 'move', 'target', 'T1', 'single change')],
                          B=[('approach', 'move', 'target', 'T1', 'first change'),
                             ('after', 'move_again', 'target', 'T1', 're-decide during the recovery')]),
        'semantic': dict(A=[('approach', 'move', 'target', 'T1', 'geometric change')],
                         B=[('approach', 'cover', 'target', 'T5', 'relation change: the cup must be removed first')]),
    },
}


class OracleTakeover(BaseException):
    """Raised after the level's last event with --family-oracle; BaseException so generated code cannot catch it."""


def world_aabb(shape):
    b = shape.get_bounding_box()
    corners = np.array([[x, y, z, 1.] for x in b[0:2] for y in b[2:4] for z in b[4:6]])
    world = (shape.get_matrix() @ corners.T).T[:, :3]
    return world.min(0), world.max(0)


def overlap_xy(a, b, margin):
    return bool(np.all(a[0][:2] - margin < b[1][:2]) and np.all(b[0][:2] - margin < a[1][:2]))


class FamilyInjector:
    def __init__(self, spec, task, env, subtasks, clock, output, add_shape, remove_shape, oracle, source):
        family, level = spec.split(':')
        self.family, self.level, self.task, self.cfg = family, level, task, TASKS[task]
        self.events = FAMILIES[task][family][level]
        self.env, self.subtasks, self.clock, self.output = env, subtasks, clock, output
        self.add_shape, self.remove_shape, self.oracle_mode = add_shape, remove_shape, oracle
        self.arm, self.gripper = env.task._robot.arm, env.task._robot.gripper
        self.scene = env.rlbench_env._scene
        self.records, self.pending = [], []      # pending: (step, callable) timed follow-ups
        self.next = 0                            # index of the next event of this level
        self.sub_start = {}                      # sub-task index -> tip position at its first step
        self.grasp_subtask = None                # sub-task index in which the target was first attached
        self.path_since_event, self.last_tip = 0., None
        self.created = []
        self.directions = {}
        self.source = source                     # replayed bank episode dir (None for live runs)

    # ---------- names and geometry ----------
    def resolve(self, role):
        if role == 'place':
            return self.cfg['place']
        if role == 'target':
            return self.cfg['target']
        assert role == 'distractor', role
        # the distractor nearest to the target in the initial scene
        target = self.shape(self.cfg['target']).get_position()
        return min(self.cfg['distractors'], key=lambda n: np.linalg.norm(self.shape(n).get_position() - target))

    def shape(self, name):
        return Shape(self.env.name2ids[name][0])

    def companion_names(self, name):
        """Exposed names of the companions that are task objects (e.g. the umbrella moving with its stand)."""
        return [n for n in self.cfg['companions'].get(name, []) if n in self.env.name2ids]

    def union_aabb(self, name):
        boxes = [world_aabb(self.shape(n)) for n in [name] + self.companion_names(name)]
        return np.min([b[0] for b in boxes], 0), np.max([b[1] for b in boxes], 0)

    def task_shapes(self, exclude):
        return [self.shape(n) for n in self.env.name2ids if n not in exclude]

    def choose_direction(self, name, distance, origin=None):
        """First of +y, -y, +x, -x keeping the moved AABB on the workspace, 1 cm clear of the other task objects
        and (if origin is given) at least `distance` away from origin."""
        obj = self.shape(name)
        lo, hi = self.union_aabb(name)
        ws = world_aabb(Shape('workspace'))
        skip = {name, *self.companion_names(name)} | ({self.cfg['target']} if self.attached() else set())
        others = [world_aabb(s) for s in self.task_shapes(skip)]     # a held target / companion moves along
        for d in ([0, 1], [0, -1], [1, 0], [-1, 0]):
            delta = distance * np.array([d[0], d[1], 0.])
            new = (lo + delta, hi + delta)
            on_table = bool(np.all(new[0][:2] >= ws[0][:2]) and np.all(new[1][:2] <= ws[1][:2]))
            clear = not any(overlap_xy(new, o, 0.01) for o in others)
            far = origin is None or np.linalg.norm(obj.get_position() + delta - origin) >= distance - 1e-6
            if on_table and clear and far:
                return delta
        return None

    def prepare(self):
        """Called once after reset, before the program: fixes move directions from the initial scene."""
        for phase, action, role, _, _ in self.events:
            distance = dict(move=MOVE_M, hood_move=STALE_M, move_hard=MOVE_HARD_M, hood_move_hard=STALE_HARD_M)
            if action in distance:
                name = self.resolve(role)
                self.directions[name] = self.choose_direction(name, distance[action])
        if self.family == 'semantic_lid':
            self.create_lid_aside()
        self.initial = {n: self.shape(n).get_position().tolist() for n in self.env.name2ids}
        self.down_quat = self.arm.get_tip().get_quaternion()    # initial (default) pose: gripper pointing down

    # ---------- phase predicates ----------
    def attached(self):
        target = self.env.name2ids[self.cfg['target']][0]
        return any(o.get_handle() == target for o in self.gripper.get_grasped_objects())

    def current(self):
        return (len(self.subtasks) - 1, self.subtasks[-1]['query']) if self.subtasks else (None, '')

    def phase_reached(self, phase, tip):
        k, text = self.current()
        if k is None:
            return False
        moved = np.linalg.norm(tip - self.sub_start[k])
        if phase == 'approach':
            return not self.attached() and self.cfg['target'] in text and moved >= APPROACH_M
        if phase == 'near':
            lo, hi = world_aabb(self.shape(self.cfg['target']))
            top = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2]])
            return not self.attached() and self.cfg['target'] in text and np.linalg.norm(tip - top) <= NEAR_M
        if phase == 'lift':
            return self.attached() and self.grasp_subtask is not None and k > self.grasp_subtask and moved >= TRANSPORT_M
        if phase == 'transport':
            return self.attached() and self.cfg['place'] in text and moved >= TRANSPORT_M
        if phase == 'after':
            return self.path_since_event >= AFTER_M
        if phase == 'late':
            place = self.shape(self.cfg['place']).get_position()
            return self.attached() and self.cfg['place'] in text and moved >= TRANSPORT_M and \
                np.linalg.norm((tip - place)[:2]) <= LATE_M
        assert phase == 'closing', phase
        return False                     # only from before_gripper

    # ---------- hooks ----------
    def on_step(self, step):
        tip = self.arm.get_tip().get_position()
        k, _ = self.current()
        if k is not None and k not in self.sub_start:
            self.sub_start[k] = tip.copy()
        if k is not None and self.grasp_subtask is None and self.attached():
            self.grasp_subtask = k
        if self.last_tip is not None and self.records:
            self.path_since_event += float(np.linalg.norm(tip - self.last_tip))
        self.last_tip = tip.copy()
        for item in [p for p in self.pending if p[0] <= step]:
            self.pending.remove(item)
            item[1](step)
        if self.next < len(self.events) and self.phase_reached(self.events[self.next][0], tip):
            self.fire(step, tip)

    def before_gripper(self, command, step):
        if self.next >= len(self.events) or self.events[self.next][0] != 'closing':
            return
        k, text = self.current()
        is_open = all(x > 0.9 for x in self.gripper.get_open_amount())
        if is_open and float(command[0]) < 0.5 and not self.attached() and self.cfg['target'] in text:
            self.fire(step, self.arm.get_tip().get_position())

    # ---------- events ----------
    def fire(self, step, tip):
        phase, action, role, tier, detail = self.events[self.next]
        k, text = self.current()
        record = dict(family=self.family, level=self.level, index=self.next, phase=phase, action=action, step=step,
                      required_tier=tier, required_detail=detail,
                      t_sim=self.clock(), subtask_index=k, subtask=text, tip=tip.tolist(),
                      attached=self.attached())
        record.update(getattr(self, 'do_' + action)(role, step))
        self.records.append(record)
        self.next += 1
        self.path_since_event = 0.
        self.write()
        if self.oracle_mode and self.next == len(self.events):
            raise OracleTakeover()

    def write(self):
        (self.output / 'perturbations.json').write_text(json.dumps(self.records, indent=2))

    def translate(self, name, delta):
        obj = self.shape(name)
        before = obj.get_position()
        obj.set_position(before + delta)
        for companion in self.cfg['companions'].get(name, []):
            c = Object.get_object(companion)
            c.set_position(c.get_position() + delta)
            if isinstance(c, Shape) and c.is_dynamic():
                c.reset_dynamic_object()
        for child in [obj] + obj.get_objects_in_tree():
            if isinstance(child, Shape) and child.is_dynamic():
                child.reset_dynamic_object()
        after = obj.get_position()
        new = self.union_aabb(name)
        skip = {name, *self.companion_names(name)} | ({self.cfg['target']} if self.attached() else set())
        others = [world_aabb(s) for s in self.task_shapes(skip)]
        robot_contact = any(link.check_collision(obj) for link in self.robot_shapes())
        return dict(object=name, before=before.tolist(), after=after.tolist(),
                    displacement_m=float(np.linalg.norm(after - before)),
                    plausible=dict(clear_of_task_objects=not any(overlap_xy(new, o, 0.0) for o in others),
                                   no_robot_contact=not robot_contact))

    def robot_shapes(self):
        from pyrep.const import ObjectType
        return [s for s in self.arm.get_objects_in_tree(object_type=ObjectType.SHAPE) +
                self.gripper.get_objects_in_tree(object_type=ObjectType.SHAPE, exclude_base=False) if s.is_collidable()]

    def do_none(self, role, step):
        return dict(valid=True)

    def do_move(self, role, step):
        name = self.resolve(role)
        delta = self.directions[name]
        if delta is None:
            return dict(object=name, valid=False, reason='no free direction for the move')
        r = self.translate(name, delta)
        r['valid'] = r['displacement_m'] > 0.02 and all(r['plausible'].values())
        return r

    def do_move_hard(self, role, step):
        return self.do_move(role, step)       # same code; the direction was chosen for MOVE_HARD_M in prepare()

    def do_move_again(self, role, step):
        name = self.resolve(role)
        delta = self.choose_direction(name, MOVE_M, origin=np.array(self.initial[name]))
        if delta is None:
            return dict(object=name, valid=False, reason='no free direction for the second move')
        r = self.translate(name, delta)
        r['distance_from_initial_m'] = float(np.linalg.norm(np.array(r['after']) - self.initial[name]))
        r['valid'] = r['displacement_m'] > 0.02 and all(r['plausible'].values())
        return r

    def do_slip(self, role, step):
        name = self.resolve(role)
        obj = self.shape(name)
        before = obj.get_position()
        self.gripper.release()
        top = world_aabb(obj)[1][2]
        tip_z = self.arm.get_tip().get_position()[2]
        obj.set_position(before - [0., 0., max(0., top - (tip_z - SLIP_DROP_M))])
        obj.reset_dynamic_object()
        lowered = obj.get_position()
        finger_contact = any(link.check_collision(obj) for link in self.robot_shapes())

        def settled(now):
            pos = obj.get_position()
            self.records[-1]['settled'] = dict(step=now, position=pos.tolist(), attached=self.attached(),
                                               drop_from_release_m=float(np.linalg.norm(pos - before)),
                                               on_workspace=bool(pos[2] < world_aabb(Shape('workspace'))[1][2] + 0.1))
            self.records[-1]['valid'] = bool(not self.attached() and self.records[-1]['settled']['drop_from_release_m'] > 0.02)
            self.write()
        self.pending.append((step + SETTLE_STEPS, settled))
        return dict(object=name, before=before.tolist(), lowered=lowered.tolist(), valid=None,
                    plausible=dict(no_finger_contact_after_lowering=not finger_contact))

    def recorded_path_point(self, phase, ahead):
        """(centre, source step, source phase tip) on the bank episode's tip path of the current sub-task."""
        assert self.source is not None, 'the obstacle family needs --replay: the bank trajectory defines the path'
        k, _ = self.current()
        states = [s for s in json.loads((self.source / 'trajectory.json').read_text()) if s['subtask'] == k]
        tips = np.array([s['tip'] for s in states])
        threshold = dict(approach=APPROACH_M, transport=TRANSPORT_M, lift=TRANSPORT_M)[phase]
        i0 = next((i for i, t in enumerate(tips) if np.linalg.norm(t - tips[0]) >= threshold), None)
        if i0 is None:
            return None, None, None
        length = 0.
        for i in range(i0 + 1, len(tips)):
            length += float(np.linalg.norm(tips[i] - tips[i - 1]))
            if length >= ahead:
                return tips[i], states[i]['step'], tips[i0]
        return None, None, tips[i0]

    def do_obstacle(self, kind, step):
        tip = self.arm.get_tip().get_position()
        ahead = OBSTACLE_AHEAD_FAR_M if kind.endswith('_far') else OBSTACLE_AHEAD_M
        centre, source_step, source_tip = self.recorded_path_point(self.events[self.next][0], ahead)
        if centre is None:
            return dict(kind=kind, valid=False, reason='recorded sub-task path shorter than the obstacle offset')
        box = Shape.create(PrimitiveShape.CUBOID, [OBSTACLE_M] * 3, static=True, respondable=True,
                           position=centre.tolist(), color=[.4, .4, .4])
        box.set_collidable(True)
        box.set_name('e2_obstacle')
        self.add_shape(box, obstacle=True)
        held = self.gripper.get_grasped_objects()
        initial_contact = any(s.check_collision(box) for s in self.robot_shapes()) or \
            any(Shape(o.get_handle()).check_collision(box) for o in held)
        if kind.startswith('transient'):
            def vanish(now):
                self.records[-1]['removed'] = dict(step=now, t_sim=self.clock())
                self.remove_shape(box)
                box.remove()
                self.write()
            self.pending.append((step + int(round(TRANSIENT_S / 0.05)), vanish))
        # decisions.md 27: the obstacle must be in VoxPoser's own observation (camera point cloud -> obstacle map)
        visible = self.visible_pixels(None, ids=[box.get_handle()])
        return dict(object=box.get_name(), kind=kind, ahead_m=ahead, centre=centre.tolist(), source_step=source_step,
                    live_vs_recorded_phase_tip_m=float(np.linalg.norm(tip - source_tip)), visible_pixels=visible,
                    respondable=bool(box.is_respondable()),
                    valid=not initial_contact and sum(visible.values()) > 0,
                    plausible=dict(no_initial_contact=not initial_contact))

    def hood(self, name, move, step, shift=STALE_M):
        lo, hi = self.union_aabb(name)
        margin = shift + 0.02
        size = (hi - lo) + [2 * margin, 2 * margin, 0.02]
        centre = (lo + hi) / 2 + [0., 0., 0.01]
        hood = Shape.create(PrimitiveShape.CUBOID, size.tolist(), static=True, respondable=False,
                            position=centre.tolist(), color=[.3, .5, .3])
        hood.set_collidable(False)
        hood.set_name('e2_hood')
        self.created.append(hood)
        r = dict(object=name, hood_size=size.tolist(), hood_centre=centre.tolist())
        if move:
            delta = self.directions[name]
            if delta is None:
                r.update(valid=False, reason='no free direction for the move')
                return r
            r.update(self.translate(name, delta))
        visible = self.visible_pixels(None, ids=[i for n in [name] + self.companion_names(name) for i in self.env.name2ids[n]])
        tip_clear = bool(np.any(self.arm.get_tip().get_position() < centre - size / 2) or
                         np.any(self.arm.get_tip().get_position() > centre + size / 2))
        r.update(visible_pixels_under_hood=visible, valid=sum(visible.values()) == 0 and
                 (not move or r['displacement_m'] > 0.02), plausible=dict(tip_outside_hood=tip_clear))

        def lift(now):
            hood.remove()
            self.created.remove(hood)
            self.records[-1]['removed'] = dict(step=now, t_sim=self.clock(), visible_pixels=self.visible_pixels(name))
            self.write()
        self.pending.append((step + int(round(HOOD_S / 0.05)), lift))
        return r

    def do_hood(self, role, step):
        return self.hood(self.resolve(role), False, step)

    def do_hood_move(self, role, step):
        return self.hood(self.resolve(role), True, step)

    def do_hood_move_hard(self, role, step):
        return self.hood(self.resolve(role), True, step, shift=STALE_HARD_M)

    def visible_pixels(self, name, ids=None):
        """Mask pixels of the object in every VoxPoser camera (one extra render; rendering does not step physics)."""
        obs = self.env.task.get_observation()
        ids = self.env.name2ids[name] if ids is None else ids
        return {cam: int(np.isin(getattr(obs, f'{cam}_mask'), ids).sum()) for cam in self.env.camera_names}

    def do_displace(self, role, step):
        tip = self.arm.get_tip()
        before, quat = tip.get_position(), tip.get_quaternion()
        joints_before = self.arm.get_joint_positions()
        from pyrep.errors import IKError
        try:
            config = self.arm.solve_ik_via_jacobian((before + [0., 0., DISPLACE_M]).tolist(), quaternion=quat)
        except IKError as error:
            return dict(valid=False, reason=f'IK failed: {error!r}')
        self.arm.set_joint_positions(config, disable_dynamics=True)
        self.arm.set_joint_target_positions(config)
        collision = any(self.arm.check_arm_collision(s) for s in self.scene_shapes_near())
        after = tip.get_position()
        return dict(direction=[0., 0., 1.], before=before.tolist(), after=after.tolist(),
                    joints_before=joints_before, joints_after=self.arm.get_joint_positions(),
                    displacement_m=float(np.linalg.norm(after - before)),
                    valid=bool(np.linalg.norm(after - before) > DISPLACE_M / 2 and not collision),
                    plausible=dict(no_arm_collision=not collision))

    def scene_shapes_near(self):
        return [self.shape(n) for n in self.env.name2ids]

    def do_cover(self, role, step):
        name = self.resolve(role)
        lo, hi = world_aabb(self.shape(name))
        centre = (lo + hi) / 2
        if self.task == 'PutRubbishInBin':
            size = (hi - lo)[:2] + 0.02
            plate = Shape.create(PrimitiveShape.CUBOID, [size[0], size[1], 0.015], static=True, respondable=True,
                                 position=[centre[0], centre[1], hi[2] + 0.0075], color=[.6, .3, .1])
            handle = Shape.create(PrimitiveShape.CUBOID, [0.03, 0.03, 0.05], static=True, respondable=True,
                                  position=[centre[0], centre[1], hi[2] + 0.015 + 0.025], color=[.6, .3, .1])
            parts, grasp_z = [plate, handle], hi[2] + 0.015 + 0.035
        else:   # upside-down cup over the button, walls resting on the table
            inner, wall, height = 0.05, 0.005, 0.04
            z0 = lo[2] - 0.0  # table level under the button (button bottom)
            parts = []
            for dx, dy, sx, sy in [(1, 0, wall, inner + 2 * wall), (-1, 0, wall, inner + 2 * wall),
                                   (0, 1, inner, wall), (0, -1, inner, wall)]:
                parts.append(Shape.create(PrimitiveShape.CUBOID, [sx, sy, height], static=True, respondable=True,
                                          position=[centre[0] + dx * (inner + wall) / 2, centre[1] + dy * (inner + wall) / 2,
                                                    z0 + height / 2], color=[.6, .3, .1]))
            parts.append(Shape.create(PrimitiveShape.CUBOID, [inner + 2 * wall, inner + 2 * wall, wall], static=True,
                                      respondable=True, position=[centre[0], centre[1], z0 + height + wall / 2],
                                      color=[.6, .3, .1]))
            grasp_z = z0 + height - 0.01
        cover = self.env.rlbench_env._pyrep.group_objects(parts)
        cover.set_collidable(True)
        cover.set_name('e2_cover')
        self.add_shape(cover, obstacle=False)
        self.cover, self.cover_grasp, self.cover_on_bin = cover, np.array([centre[0], centre[1], grasp_z]), True
        robot_contact = any(link.check_collision(cover) for link in self.robot_shapes())
        others = [s for s in self.task_shapes({name}) if s.check_collision(cover)]
        return dict(object=name, cover=cover.get_name(), grasp_point=self.cover_grasp.tolist(),
                    valid=not robot_contact, plausible=dict(no_robot_contact=not robot_contact,
                                                            touches=[s.get_name() for s in others]))

    def create_lid_aside(self):
        """semantic_lid: the bin's lid (plate 2 cm wider than the bin + 3 x 3 x 5 cm handle, static, respondable) lies
        on the table at the grid point (5 cm) nearest to the bin whose footprint is 3 cm clear of every task object
        and inside the workspace. Exposed to VoxPoser as 'lid' before the LLM object list is built."""
        lo, hi = world_aabb(self.shape(self.cfg['place']))
        size = (hi - lo)[:2] + 0.02
        table_z = lo[2]
        ws = world_aabb(Shape('workspace'))
        boxes = [world_aabb(self.shape(n)) for n in self.env.name2ids]
        centre = (lo + hi)[:2] / 2
        best = None
        for x in np.arange(ws[0][0] + size[0] / 2, ws[1][0] - size[0] / 2, 0.05):
            for y in np.arange(ws[0][1] + size[1] / 2, ws[1][1] - size[1] / 2, 0.05):
                foot = (np.array([x - size[0] / 2, y - size[1] / 2, 0.]), np.array([x + size[0] / 2, y + size[1] / 2, 0.]))
                if any(overlap_xy(foot, b, 0.03) for b in boxes):
                    continue
                d = float(np.linalg.norm([x - centre[0], y - centre[1]]))
                if best is None or d < best[0]:
                    best = (d, x, y)
        assert best is not None, 'no free table spot for the lid'
        _, x, y = best
        plate = Shape.create(PrimitiveShape.CUBOID, [size[0], size[1], 0.015], static=True, respondable=True,
                             position=[x, y, table_z + 0.0075], color=[.6, .3, .1])
        handle = Shape.create(PrimitiveShape.CUBOID, [0.03, 0.03, 0.05], static=True, respondable=True,
                              position=[x, y, table_z + 0.015 + 0.025], color=[.6, .3, .1])
        lid = self.env.rlbench_env._pyrep.group_objects([plate, handle])
        lid.set_collidable(True)
        lid.set_name('e2_lid')
        self.add_shape(lid, obstacle=False)
        self.env.name2ids['lid'] = [lid.get_handle()]
        self.env.id2name[lid.get_handle()] = 'lid'
        self.env.task_object_names[self.env.task.get_name()].append(['lid', 'e2_lid'])
        self.cover = lid
        self.lid_aside = dict(position=lid.get_position().tolist(), distance_to_bin_m=best[0])

    def do_lid_on(self, role, step):
        """Move the lid from the table onto the bin: footprint centred on the bin, plate resting on its rim."""
        name = self.resolve(role)
        lo, hi = world_aabb(self.shape(name))
        llo, lhi = world_aabb(self.cover)
        delta = np.array([(lo[0] + hi[0] - llo[0] - lhi[0]) / 2, (lo[1] + hi[1] - llo[1] - lhi[1]) / 2, hi[2] - llo[2]])
        before = self.cover.get_position()
        self.cover.set_position(before + delta)
        llo, lhi = world_aabb(self.cover)
        self.cover_grasp = np.array([(llo[0] + lhi[0]) / 2, (llo[1] + lhi[1]) / 2, lhi[2] - 0.015])
        self.cover_on_bin = True
        robot_contact = any(link.check_collision(self.cover) for link in self.robot_shapes())
        held = [Shape(o.get_handle()) for o in self.gripper.get_grasped_objects()]
        return dict(object=name, lid_before=before.tolist(), lid_after=self.cover.get_position().tolist(),
                    lid_aside=self.lid_aside, grasp_point=self.cover_grasp.tolist(), valid=not robot_contact,
                    plausible=dict(no_robot_contact=not robot_contact,
                                   no_contact_with_held=not any(h.check_collision(self.cover) for h in held)))

    # ---------- scripted oracle (solvability) ----------
    def oracle(self):
        """From the state right after the level's last event, with the case evolving as scheduled (pending
        follow-ups run: transient removal, hood lift, slip settling): settle SETTLE_STEPS, remove the cover
        (semantic B; collision-ignoring motions), grasp the target top-down at its centroid if it is a grasp task
        and not held (yaw 0, 45, 90, 135 deg), then RLBench's own task waypoints (dummies attached to the task objects,
        so they follow every move) with PyRep's collision-aware planner, from `oracle_attached_from` for a held
        target. Simulation is stepped directly (pyrep.step + task.step): the runner's step callback and
        sim-time limit do not run."""
        from pyrep.errors import ConfigurationError, ConfigurationPathError
        from transforms3d.quaternions import axangle2quat, qmult
        pr, log, steps = self.env.rlbench_env._pyrep, [], [0]
        virtual = [self.records[-1]['step']]

        def step():
            pr.step()
            self.scene.task.step()
            steps[0] += 1
            virtual[0] += 1
            for item in [p for p in self.pending if p[0] <= virtual[0]]:
                self.pending.remove(item)
                item[1](virtual[0])
            if steps[0] > ORACLE_MAX_STEPS:
                raise RuntimeError('oracle step budget exhausted')

        def actuate(amount):
            done = False
            while not done:
                done = self.gripper.actuate(amount, velocity=0.2)
                step()

        def go(stage, position, quaternion, ignore_collisions=False):
            log.append(dict(stage=stage, target=np.round(position, 3).tolist()))
            path = self.arm.get_path(position, quaternion=quaternion, ignore_collisions=ignore_collisions)
            done = False
            while not done:
                done = path.step()
                step()
            log[-1]['tip_error_m'] = float(np.linalg.norm(self.arm.get_tip().get_position() - position))

        def xyzw(q_wxyz):
            return [q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]
        down = self.down_quat     # PyRep quaternions are xyzw; transforms3d is wxyz
        try:
            for _ in range(SETTLE_STEPS):    # let a dropped object come to rest; arm holds its targets
                step()
            if getattr(self, 'cover_on_bin', False):
                actuate(1.)
                go('above cover', self.cover_grasp + [0., 0., 0.10], down)
                go('onto cover', self.cover_grasp, down, ignore_collisions=True)
                actuate(0.)
                log.append(dict(cover_grasped=self.gripper.grasp(self.cover)))
                # held cover: non-respondable, so the static shape cannot push the arm while it is carried
                self.cover.set_respondable(False)
                go('lift cover', self.cover_grasp + [0., 0., 0.12], down, ignore_collisions=True)
                aside = self.aside_point(self.cover_grasp + [0., 0., 0.12], 0.20)
                go('cover aside', aside, down, ignore_collisions=True)
                self.gripper.release()
                actuate(1.)
                # put away: the released static cover would stay around the open fingers
                self.remove_shape(self.cover)
                self.cover.remove()
                self.env.name2ids.pop('lid', None)   # semantic_lid: the exposed lid no longer exists
                log.append(dict(cover='removed from the scene after being carried aside'))
            start = 0
            if self.cfg['oracle_attached_from'] is not None:
                start = self.cfg['oracle_attached_from']
                if not self.attached():
                    target = self.shape(self.cfg['target'])
                    q_down = [down[3], down[0], down[1], down[2]]
                    for yaw in (0., np.pi / 4, np.pi / 2, 3 * np.pi / 4):
                        q = xyzw(qmult(axangle2quat([0, 0, 1], yaw), q_down))
                        c = target.get_position()
                        try:
                            actuate(1.)
                            go(f'above target yaw {yaw:.2f}', c + [0., 0., 0.12], q)
                            go('onto target', c, q, ignore_collisions=True)
                        except (ConfigurationPathError, ConfigurationError) as error:
                            log.append(dict(failed=repr(error), start_collisions=[
                                x.get_name() for x in self.scene_shapes_all() if x.is_collidable()
                                and self.arm.check_arm_collision(x)], ik_configs=self.ik_count(c + [0., 0., 0.12], q)))
                            continue
                        actuate(0.)
                        log.append(dict(grasped=self.gripper.grasp(target)))
                        go('lift target', c + [0., 0., 0.15], q, ignore_collisions=True)
                        break
            points = self.scene.task.get_waypoints()
            if self.task == 'TakeUmbrellaOutOfUmbrellaStand':
                # waypoint2 (lift) is attached to the task base and does not follow a moved stand: grasp with RLBench's
                # waypoints 0-1 (children of the umbrella) unless held, then lift straight up
                points = [] if self.attached() else points[:2]
            for i, point in enumerate(points[start:], start):
                point.start_of_path()
                grasped = self.gripper.get_grasped_objects()
                colliding = [s for s in self.scene_shapes_all() if s not in grasped and s.is_collidable()
                             and self.arm.check_arm_collision(s)]
                [s.set_collidable(False) for s in colliding]     # as RLBench get_demo
                try:
                    path = point.get_path()
                finally:
                    [s.set_collidable(True) for s in colliding]
                done = False
                while not done:
                    done = path.step()
                    step()
                point.end_of_path()
                ext = point.get_ext()
                if 'open_gripper(' in ext:
                    self.gripper.release()
                    actuate(1.)
                elif 'close_gripper(' in ext:
                    actuate(0.)
                    for g in self.scene.task.get_graspable_objects():
                        self.gripper.grasp(g)
                log.append(dict(waypoint=i, ext=ext, steps=steps[0],
                                tip_error_m=float(np.linalg.norm(self.arm.get_tip().get_position() - point._waypoint.get_position()))))
            if self.task == 'TakeUmbrellaOutOfUmbrellaStand':
                # collision-ignoring: the held umbrella starts inside the stand, so every planned start collides
                go('lift umbrella', self.arm.get_tip().get_position() + [0., 0., UMBRELLA_LIFT_M],
                   self.arm.get_tip().get_quaternion(), ignore_collisions=True)
                log.append(dict(umbrella_attached=self.attached()))
            for _ in range(10):
                step()
            return dict(success=bool(self.scene.task.success()[0]), error=None, steps=steps[0], log=log)
        except Exception as error:
            return dict(success=bool(self.scene.task.success()[0]), error=repr(error), steps=steps[0], log=log)

    def ik_count(self, position, quaternion):
        """Diagnostic: number of IK configurations with and without PyRep's collision filter."""
        from pyrep.errors import ConfigurationError
        counts = {}
        for ignore in (False, True):
            try:
                counts[f'ignore_collisions={ignore}'] = len(self.arm.get_configs_for_tip_pose(
                    position, quaternion=quaternion, ignore_collisions=ignore))
            except ConfigurationError:
                counts[f'ignore_collisions={ignore}'] = 0
        return counts

    def aside_point(self, start, distance):
        """start moved `distance` along +-x / +-y, the direction whose end point is farthest (xy) from every task
        object's AABB and stays on the workspace."""
        ws = world_aabb(Shape('workspace'))
        boxes = [world_aabb(self.shape(n)) for n in self.env.name2ids]

        def clearance(point):
            return min(float(np.linalg.norm(np.maximum(0., np.maximum(lo[:2] - point[:2], point[:2] - hi[:2]))))
                       for lo, hi in boxes)
        ends = [start + distance * np.array(d) for d in ([0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0])]
        ends = [e for e in ends if np.all(e[:2] >= ws[0][:2]) and np.all(e[:2] <= ws[1][:2])]
        return max(ends, key=clearance)

    def scene_shapes_all(self):
        from pyrep.const import ObjectType
        robot = {s.get_handle() for s in self.robot_shapes()}
        return [s for s in self.env.rlbench_env._pyrep.get_objects_in_tree(object_type=ObjectType.SHAPE)
                if s.get_handle() not in robot]
