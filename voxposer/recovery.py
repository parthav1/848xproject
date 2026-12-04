"""Recovery methods over the cached VoxPoser program: ours (H1 tiers T0-T5, decisions.md 8), the
boundary-only ablation, and the baselines B1, B2, B3 (ReKep-style), B4a (SPARK paper ladder),
B4b (SPARK code layered router), decisions.md 9 and scout/baselines.md.

Everything that is not the decision rule is shared: detector (`detect_events`), thresholds, effect
measurement, primitives (retract, acquire, open_gripper, re-query), the structured failure message
(`failure_query`) and the re-query budget. Each method only reads a subset of the detector events.

Logs one JSON line per detector check / decision / sub-task event to <output>/decisions.jsonl and the
program tree to <output>/program_trace.json.
"""
import json
import time

import numpy as np
from effect_model import TAU_POS, fmt, point_over
from interfaces import EE_ALIAS
from program_trace import ProgramTrace, SubTask, object_geometry, visible_change
from transforms3d.quaternions import quat2mat

K_WAYPOINTS = 5          # detector cadence (decisions.md 4)
MAX_REQUERIES = 2        # LLM re-queries per episode for B2, B4 and ours-T5 (scout/baselines.md 0.2)
MAX_T4_PER_EFFECT = 2    # plan.md H1 table: T5 when T4 failed twice
B4_ABORT_M = 0.10        # SPARK retarget_max_cm
B4_SELF_RADIUS_M = 0.12  # SPARK scene_diff_self_radius_cm
B4_RETRIES = 2           # SPARK tier 1, "up to 2 retries"
B4A_LADDER = ['same_plan', 'replan', 'replan']
B4B_ATTEMPTS = 3         # SPARK attribution max_attempts
B4B_MAX_LOCAL_RETRIES = 1
RETRACT_M = 0.10
OCCLUDED_COVERAGE = 0.5  # [choice] below this fraction of its reference pixels a read object is `occluded`
METHODS = ['b1', 'b2', 'b3', 'b4a', 'b4b', 'ours', 'ours_boundary']
OURS = ['ours', 'ours_boundary']
ACTS = dict(b1=[], b2=['start', 'mid', 'end'], b3=['mid'], b4a=['mid', 'end'], b4b=['mid', 'end'],
            ours=['start', 'mid', 'end', 'program_end'], ours_boundary=['start', 'end', 'program_end'])

class RecoveryInterrupt(BaseException):
    """BaseException so `except Exception` in generated code cannot swallow it."""

    def __init__(self, decision):
        super().__init__(decision['action'])
        self.decision = decision


class EpisodeSimLimit(BaseException):
    pass


class NoH2:
    """Interface to the H2 agent's whole-arm go/hold/evade decision (plan.md H2). Not available yet.
    assess(env, traj_world, i) -> None (no prediction) or dict(decision='go'|'hold'|'evade', ...).
    execute(assessment, env) performs the hold or the evasive motion from the current state."""

    def assess(self, env, traj_world, i):
        return None

    def execute(self, assessment, env):
        raise NotImplementedError('H2 hold/evade is not implemented yet')


def problem_line(event, subtasks):
    t = event['type']
    if t == 'moved':
        return f'{event["object"]} moved {100 * event["shift_m"]:.1f}cm'
    if t == 'unseen':
        return f'{event["object"]} is not visible'
    if t == 'occluded':
        return f'{event["object"]} is mostly hidden ({100 * event["coverage"]:.0f}% of its pixels visible)'
    if t == 'effect_false':
        return f'{fmt(event["effect"])} became false'
    if t == 'post_false':
        return f'{fmt(event["effect"])} is false after composer("{subtasks[event["by"]].text}")'
    if t == 'robot_displaced':
        return f'the gripper is {100 * event["shift_m"]:.1f}cm away from its planned waypoint'
    assert t == 'swept_contact'
    return 'the arm is predicted to collide on its remaining path'


def failure_query(instruction, executed, problems, keep=None):
    """The one structured failure message used by every LLM re-query (B2, B4 tier 3, ours T5).
    keep=None asks for a new program from the current state; otherwise only for the steps after `keep`."""
    calls = lambda texts: ', '.join(f'composer("{t}")' for t in texts)
    lines = [instruction,
             f'# Executed so far: {calls(executed) if executed else "nothing"}',
             f'# Problem: {"; ".join(problems)}']
    if keep is None:
        lines.append('# Write the composer calls that complete the task from the current state')
    else:
        lines.append(f'# Keep these steps: {calls(keep) if keep else "none"}')
        lines.append('# Write only the composer calls that come after the kept steps')
    return '\n'.join(lines)


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(type(value))


class Episode:
    def __init__(self, method, lmps, lmp_env, env, goal, instruction, output, clock, sim_limit_s, h2,
                 self_occlusion='target', program=None):
        """goal: the episode's goal literals, effect_model.goal(task, variation, corrected_object_names);
        ('not', effect) literals count for goal_met() but never make an effect protected."""
        assert method in METHODS, method
        self.method, self.lmps, self.lmp_env, self.env = method, lmps, lmp_env, env
        self.program = program   # given sub-task texts (e.g. a verify-repaired program): no initial planner call
        self.instruction, self.output, self.clock, self.sim_limit_s, self.h2 = instruction, output, clock, sim_limit_s, h2
        assert self_occlusion in ('target', 'radius'), self_occlusion
        self.self_occlusion = self_occlusion
        self.n_suppressed = 0
        self.goal = goal
        self.trace = ProgramTrace(lmps, lmp_env, env, clock)
        self.trace.cache_maps = method in OURS
        lmp_env._step_hook = self.step_hook
        self.ledger = {}        # established effect -> dict(by=sub-task index or None, ref=EE-frame offset (holding))
        self.j = 0              # next sub-task to run
        self.cur = None         # sub-task the current check refers to
        self.reentry = None     # T4: dict(need=set, until=index)
        self.completed = []     # completed sub-task texts in time order
        self.stop = None
        self.n_requeries = self.n_acquisitions = self.waypoints = self.attempts = self.local_retries = 0
        self.t4_count, self.retries, self.tiers = {}, {}, {}
        self.t0_sim, self.t0_wall = clock(), time.monotonic()
        self.log_file = open(output / 'decisions.jsonl', 'w')

    # ---------------- logging ----------------
    def log(self, kind, **fields):
        record = dict(kind=kind, method=self.method, t_sim=self.clock(),   # absolute, same clock as perturbations.json
                      t_wall=time.monotonic() - self.t0_wall, j=self.j, cur=self.cur, **fields)
        self.log_file.write(json.dumps(record, default=_json) + '\n')
        self.log_file.flush()

    def log_decision(self, phase, d, g):
        self.tiers[d['tier']] = self.tiers.get(d['tier'], 0) + 1
        completed = range(min(self.j, len(self.trace.subtasks)))
        self.log('decision', phase=phase, n_requeries=self.n_requeries, n_acquisitions=self.n_acquisitions,
                 valid_completed=[self.trace.subtasks[k].text for k in completed if self.valid(k, g)],
                 **{k: (sorted(v) if isinstance(v, set) else v) for k, v in d.items()
                    if k not in ('assessment',)})

    # ---------------- shared detector ----------------
    def geometry_cache(self):
        cache = {}

        def g(name):
            if name not in cache:
                cache[name] = object_geometry(self.env, name)
            return cache[name]
        return g

    def expected_self_occlusion(self, obj, geometry, ee):
        """decisions.md 25. 'target': obj is read by the current sub-task's affordance map (the object being
        approached / grasped); held objects never reach here (they are not compared). 'radius': SPARK's
        self-radius, obj centroid within B4_SELF_RADIUS_M of the gripper (sensitivity check)."""
        if self.self_occlusion == 'radius':
            return bool(np.linalg.norm(geometry['centroid'] - ee) <= B4_SELF_RADIUS_M)
        return any(obj in a.reads for a in self.trace.current_map_artifacts() if a.lmp == 'get_affordance_map')

    def occluder_ids(self):
        """Mask ids of the robot and of every object held now: they hide scene objects, they do not move them."""
        held = [e[1] for e in self.ledger if e[0] == 'holding']
        return list(self.env.robot_mask_ids) + [i for h in held for i in self.env.name2ids[h]]

    def ee_offset(self, point):
        return quat2mat(self.env.get_ee_quat()).T @ (point - self.env.get_ee_pos())

    def gripper_closed(self):
        value = self.env.get_last_gripper_action()
        assert value in (0.0, 1.0), value
        return value == 0.0

    def measure(self, effect, g):
        """True / False / None (object not visible, or the reference object of over() mostly hidden)."""
        if effect[0] == 'holding':
            entry = self.ledger.get(effect)
            if entry is None or entry['ref'] is None or not self.gripper_closed():
                return False
            x = g(effect[1])
            if x['n_points'] == 0:
                return None
            return bool(np.linalg.norm(self.ee_offset(x['centroid']) - entry['ref']) <= TAU_POS)
        x, y = g(effect[1]), g(effect[2])
        if x['n_points'] == 0 or y['n_points'] == 0:
            return None
        entry = self.ledger.get(effect)
        if entry is None:   # not established (validity of a sub-task outside the ledger): raw geometry
            return point_over(x['centroid'], y)
        # Y's box = its box when the establishing sub-task first read it, moved by the displacement of Y's
        # co-visible pixels (visibility-consistent); unknown if Y is mostly hidden
        coverage, delta = visible_change(self.env, effect[2], entry['ref']['obs'], self.env.latest_obs,
                                         self.occluder_ids())
        if coverage < OCCLUDED_COVERAGE or delta is None:
            return None
        return point_over(x['centroid'], dict(aabb_min=entry['ref']['aabb_min'] + delta,
                                              aabb_max=entry['ref']['aabb_max'] + delta))

    def valid(self, k, g):
        """A sub-task is valid if its established effects hold and its negated ones do not."""
        sub = self.trace.subtasks[k]
        return all(self.measure(e, g) is True for e in sub.establishes) and \
            all(self.measure(e, g) is not True for e in sub.negates)

    def protected(self, effect):
        return effect in self.goal or any(effect in s.requires for s in self.trace.subtasks[self.j:])

    def detect_events(self, phase, g, traj_world=None, i=None, assessment=None):
        events, needed, suppressed = [], set(), []   # needed: objects whose visibility is checked
        if phase == 'mid':
            movable = self.trace.current_movable()
            skip = {e[1] for e in self.ledger if e[0] == 'holding'} | {movable}
            ee = self.env.get_ee_pos()
            # Reference = the detector's own snapshot (first read in this sub-task run, re-based once a change
            # is reported), not the maps' last evaluation: VoxPoser's per-chunk refresh (B1-B4) would otherwise
            # absorb a change before the detector sees it, and the detector would differ between methods.
            # The comparison is visibility-consistent (visible_change): pixels hidden by the robot or a held
            # object in either observation are excluded; low coverage is `occluded`, not motion.
            reads = {}
            for art in self.trace.current_map_artifacts():
                for obj in art.reads:
                    if obj not in skip and obj.lower() not in EE_ALIAS:
                        reads.setdefault(obj, []).append(art.id)
            for obj, artifacts in reads.items():
                x = g(obj)
                if x['n_points'] == 0:
                    needed.add(obj)
                    continue
                coverage, delta = visible_change(self.env, obj, self.trace.reference[obj]['obs'],
                                                 self.env.latest_obs, self.occluder_ids())
                if coverage < OCCLUDED_COVERAGE or delta is None:
                    if self.expected_self_occlusion(obj, x, ee):   # decisions.md 25: not an event, logged
                        self.n_suppressed += 1
                        suppressed.append(dict(object=obj, coverage=coverage, rule=self.self_occlusion))
                    else:
                        events.append(dict(type='occluded', object=obj, coverage=coverage, artifacts=artifacts))
                    continue
                shift = float(np.linalg.norm(delta))
                if shift > TAU_POS:
                    events.append(dict(type='moved', object=obj, shift_m=shift, artifacts=artifacts,
                                       coverage=coverage, dist_to_ee=float(np.linalg.norm(x['centroid'] - ee))))
            if movable.lower() in EE_ALIAS:
                shift = float(np.linalg.norm(ee - traj_world[i][0]))
                if shift > TAU_POS:
                    events.append(dict(type='robot_displaced', shift_m=shift,
                                       artifacts=[a.id for a in self.trace.current_map_artifacts()
                                                  if any(o.lower() in EE_ALIAS for o in a.reads)]))
            if assessment is not None:   # H2 (assessed every waypoint in step_hook)
                events.append(dict(type='swept_contact', assessment=assessment))
        if phase == 'start':    # read-set of the next sub-task, known from its dry run
            for a in self.trace.subtasks[self.j].dry_artifacts:
                needed.update(o for o in self.trace.artifacts[a].reads if o.lower() not in EE_ALIAS)
        values = {}
        for effect, entry in self.ledger.items():
            value = self.measure(effect, g)
            values[fmt(effect)] = value
            if any(effect in s.establishes for s in self.trace.subtasks[self.j:]):
                continue    # pending: a sub-task still to run (re-)establishes it
            if value is None and self.protected(effect):
                needed.update(effect[1:])
            if value is False:
                kind = 'post_false' if phase == 'end' and entry['by'] == self.cur else 'effect_false'
                events.append(dict(type=kind, effect=effect, by=entry['by'], protected=self.protected(effect)))
        events.extend(dict(type='unseen', object=o) for o in sorted(needed) if g(o)['n_points'] == 0)
        return events, values, suppressed

    def check(self, phase, traj_world=None, i=None, reobserved=frozenset(), assessment=None):
        g = self.geometry_cache()
        events, values, suppressed = self.detect_events(phase, g, traj_world, i, assessment)
        self.log('check', phase=phase, events=[{k: v for k, v in e.items() if k != 'assessment'} for e in events],
                 effects=values, ee=self.env.get_ee_pos(), suppressed=suppressed)
        d = self.decide(events, phase, g, reobserved)
        for e in events:    # a change is reported once; the next check compares with the new geometry
            if e['type'] == 'moved':
                self.trace.reference[e['object']] = dict(g(e['object']), t_sim=self.clock(), obs=self.env.latest_obs)
        if events or d['tier'] != 'T0':
            self.log_decision(phase, d, g)
        if d['action'] == 'reobserve':   # T3: acquire, then decide again on the new evidence
            self.acquire()
            return self.check(phase, traj_world, i, reobserved=frozenset(d['objects']), assessment=assessment)
        return d

    # ---------------- decisions ----------------
    def t0(self, reason):
        return dict(tier='T0', action='continue', reason=reason)

    def decide(self, events, phase, g, reobserved):
        if phase not in ACTS[self.method]:
            return self.t0('method does not act in this phase')
        if self.method in OURS:
            return self.decide_ours(events, phase, g, reobserved)
        if self.method == 'b2':
            return self.decide_b2(events, phase)
        if self.method == 'b3':
            return self.decide_b3(g)
        return self.decide_b4(events, phase)

    def relevant(self, events, phase):
        """Events ours does not map to T0; B2 re-queries on exactly these."""
        return [e for e in events if e['type'] in ('swept_contact', 'unseen', 'occluded')
                or (e['type'] in ('effect_false', 'post_false') and e['protected'])
                or (phase == 'mid' and e['type'] in ('moved', 'robot_displaced'))]

    def t5(self, start, problems):
        if self.n_requeries >= MAX_REQUERIES:
            return self.t0('T5 needed but the re-query budget is exhausted') | dict(problems=problems)
        return dict(tier='T5', action='regenerate', start=start, problems=problems)

    def need_set(self, effect, g):
        """Sub-tasks to re-run so that `effect` is re-established: its establisher plus, recursively, the
        establishers of their required effects that do not hold now. None if one of them has no establisher
        in the current program (it came from a replaced program version)."""
        subs = self.trace.subtasks
        need, todo = set(), [self.ledger[effect]['by']]
        while todo:
            k = todo.pop()
            need.add(k)
            for r in subs[k].requires:
                if self.measure(r, g) is True:
                    continue
                if r in self.ledger:
                    k2 = self.ledger[r]['by']
                else:
                    k2 = max([i for i in range(k) if r in subs[i].establishes], default=None)
                if k2 is None:
                    return None
                if k2 not in need:
                    todo.append(k2)
        return need

    def decide_ours(self, events, phase, g, reobserved):
        subs = self.trace.subtasks
        swept = [e for e in events if e['type'] == 'swept_contact']
        if swept:
            return dict(tier='T2', action='h2', assessment=swept[0]['assessment'])
        unseen = [e['object'] for e in events if e['type'] == 'unseen']
        if unseen:
            if set(unseen) <= reobserved:
                return self.t5(self.j, [f'{o} is not visible after re-observation' for o in unseen])
            return dict(tier='T3', action='reobserve', objects=unseen)
        occluded = [e['object'] for e in events if e['type'] == 'occluded']
        if occluded and not set(occluded) <= reobserved:
            return dict(tier='T3', action='reobserve', objects=occluded)
        broken = [e for e in events if e['type'] in ('effect_false', 'post_false') and e['protected']]
        if broken:
            problems = [problem_line(e, subs) for e in broken]
            first = min(broken, key=lambda e: -1 if e['by'] is None else e['by'])
            if first['by'] is None:      # established by a program version that was replaced
                return self.t5(self.j, problems)
            need = self.need_set(first['effect'], g)
            if need is None:
                return self.t5(self.j, problems)
            if self.t4_count.get(first['effect'], 0) >= MAX_T4_PER_EFFECT:
                return self.t5(min(need), problems + [f're-running composer("{subs[min(need)].text}") '
                                                      f'{MAX_T4_PER_EFFECT} times did not restore it'])
            return dict(tier='T4', action='resume', effect=first['effect'], need=need, resume_at=min(need),
                        problems=problems)
        moved = [e for e in events if phase == 'mid' and e['type'] in ('moved', 'robot_displaced')]
        if moved:
            return dict(tier='T1', action='reevaluate', artifacts=sorted({a for e in moved for a in e['artifacts']}),
                        problems=[problem_line(e, subs) for e in moved])
        if occluded:   # still hidden after re-observation: not a change; keep the cached maps
            return self.t0('read objects still occluded after re-observation: ' + ', '.join(occluded))
        return self.t0('no protected effect broken, no change in the current read-set')

    def decide_b2(self, events, phase):
        relevant = self.relevant(events, phase)
        if not relevant:
            return self.t0('no anomaly')
        problems = [problem_line(e, self.trace.subtasks) for e in relevant]
        if self.n_requeries >= MAX_REQUERIES:
            return self.t0('anomaly but the re-query budget is exhausted') | dict(problems=problems)
        return dict(tier='T5', action='requery', problems=problems)

    def path_constraints(self, k):
        """B3: holding(X) for every X grasped before stage k and not released; grasp stages have none."""
        subs = self.trace.subtasks
        if any(e[0] == 'holding' for e in subs[k].establishes):
            return []
        held = []
        for s in subs[:k]:
            held = [e for e in held if e not in s.negates] + [e for e in s.establishes if e[0] == 'holding']
        return held

    def decide_b3(self, g):
        k = self.cur
        if k == 0:
            return self.t0('ReKep checks path constraints only after the first stage')
        violated = [e for e in self.path_constraints(k) if self.measure(e, g) is False]
        if not violated:
            return self.t0('path constraints hold')
        for jj in range(k - 1, -1, -1):
            constraints = self.path_constraints(jj)
            if not constraints or all(self.measure(e, g) is True for e in constraints):
                break
        grasp = any(e[0] == 'holding' for e in self.trace.subtasks[jj].establishes)
        return dict(tier='T4', action='backtrack', to=jj, open_gripper=grasp,
                    problems=[f'{fmt(e)} became false' for e in violated])

    def decide_b4(self, events, phase):
        lost = [e for e in events if e['type'] == 'effect_false' and e['effect'][0] == 'holding']
        big = [e for e in events if e['type'] == 'moved' and e['shift_m'] >= B4_ABORT_M
               and e['dist_to_ee'] > B4_SELF_RADIUS_M]
        if lost or big:
            return dict(tier='abort', action='abort_attempt',
                        problems=[problem_line(e, self.trace.subtasks) for e in lost + big])
        post = [e for e in events if e['type'] == 'post_false']
        if phase == 'end' and post:
            problems = [problem_line(e, self.trace.subtasks) for e in post]
            if self.retries.get(self.cur, 0) < B4_RETRIES:
                return dict(tier='T1', action='retry_subtask', problems=problems)
            return dict(tier='abort', action='abort_attempt', problems=problems)
        return self.t0('no failed post-condition, no scene diff >= 10cm, holding not lost')

    # ---------------- primitives ----------------
    def retract(self):
        pose = self.env.get_ee_pose().copy()
        pose[2] += RETRACT_M
        self.log('primitive', name='retract', target=pose)
        self.env.move_to_pose(pose)

    def acquire(self):
        """Re-render the default cameras (H3 replaces this with view selection)."""
        self.env.latest_obs = self.env._process_obs(self.env.task.get_observation())
        self.n_acquisitions += 1
        self.log('primitive', name='acquire')

    def open_gripper(self):
        self.log('primitive', name='open_gripper')
        self.env.open_gripper()
        for effect in [e for e in self.ledger if e[0] == 'holding']:
            del self.ledger[effect]

    def literal(self, lit, g):
        """True / False / None of one goal literal."""
        if lit[0] == 'not':
            value = self.measure(lit[1], g)
            return None if value is None else not value
        return self.measure(lit, g)

    def goal_met(self):
        g = self.geometry_cache()
        return bool(self.goal) and all(self.literal(lit, g) is True for lit in self.goal)

    def predicted_state(self):
        g = self.geometry_cache()
        return dict(held={e[1] for e in self.ledger if e[0] == 'holding' and self.measure(e, g) is True},
                    gripper=self.env.get_last_gripper_action(), ee=self.env.get_ee_pos().copy(),
                    over={e[1]: e[2] for e in self.ledger if e[0] == 'over' and self.measure(e, g) is True})

    def regenerate(self, start, problems, keep, resume_at):
        """LLM re-query with the structured failure message. keep=True keeps subtasks[:start] verbatim and asks
        only for the suffix (ours T5); keep=False asks for a whole new program (B2, B4)."""
        kept = self.trace.subtasks[:start] if keep else []
        query = failure_query(self.instruction, self.completed, problems, [s.text for s in kept] if keep else None)
        self.n_requeries += 1
        texts = self.trace.plan(query)
        self.log('requery', query=query, subtasks=texts, kept=[s.text for s in kept])
        self.trace.set_program(kept + [SubTask(0, t) for t in texts], reason=f'{self.method} re-query {self.n_requeries}')
        for entry in self.ledger.values():
            if entry['by'] is not None and entry['by'] >= len(kept):
                entry['by'] = None
        # dry-run from the next sub-task to execute: after a pre-execution T5 the kept prefix has not run yet,
        # so the new suffix must be inferred from the state the prefix produces, not from the current one
        self.trace.dry_run(resume_at, self.predicted_state())
        self.reentry = None
        self.j = resume_at

    # ---------------- B4 ladder ----------------
    def ladder(self):
        self.attempts += 1
        failed_targets = {o: snap for a in self.trace.current_map_artifacts() if a.lmp == 'get_affordance_map'
                          for o, snap in a.reads.items() if o.lower() not in EE_ALIAS}
        if self.method == 'b4a':
            if self.attempts > len(B4A_LADDER):
                self.stop = 'B4a ladder exhausted'
                return
            rung = B4A_LADDER[self.attempts - 1]
            self.retract()
            self.acquire()
            if self.goal_met():
                self.stop = 'goal met after retract'
                return
            tier = 'T5' if rung == 'replan' else 'T3'
        else:
            if self.attempts > B4B_ATTEMPTS:
                self.stop = 'B4b attempts exhausted'
                return
            self.retract()
            if self.goal_met():
                self.stop = 'goal met after retract'
                return
            self.acquire()
            g, ee = self.geometry_cache(), self.env.get_ee_pos()
            diff = {}
            for o, snap in failed_targets.items():
                x = g(o)
                if x['n_points'] == 0:
                    diff[o] = 'missing'
                    continue
                _, delta = visible_change(self.env, o, snap['obs'], self.env.latest_obs, self.occluder_ids())
                moved = delta is not None and np.linalg.norm(delta) > TAU_POS
                diff[o] = 'moved' if moved and np.linalg.norm(x['centroid'] - ee) > B4_SELF_RADIUS_M else 'stable'
            if self.local_retries >= B4B_MAX_LOCAL_RETRIES:
                rung = 'PLAN'
            elif any(v in ('moved', 'missing') for v in diff.values()):
                rung = 'PERCEPTION'
            else:
                rung = 'EXECUTION'
                self.local_retries += 1
            tier = 'T5' if rung == 'PLAN' else 'T3'
        self.log('ladder', rung=rung, tier=tier, attempt=self.attempts)
        self.tiers[tier] = self.tiers.get(tier, 0) + 1
        if tier == 'T5':
            if self.n_requeries >= MAX_REQUERIES:
                self.stop = 'B4 re-plan budget exhausted'
                return
            self.regenerate(0, self.last_problems, keep=False, resume_at=0)
        self.j, self.retries = 0, {}

    # ---------------- execution ----------------
    def check_sim_limit(self):
        # In the simulator run_voxposer's per-step SimTimeLimit (same limit) normally fires first; this check
        # bounds the loop at waypoints / sub-task starts (and in the box-world tests).
        if self.clock() - self.t0_sim > self.sim_limit_s:
            raise EpisodeSimLimit()

    def step_hook(self, plan_iter, i, traj_world, movable_obs):
        """Called by interfaces.execute after every executed waypoint."""
        self.check_sim_limit()
        self.waypoints += 1
        # H2 checks the remaining path of the current chunk after every waypoint: at the k-th waypoint the chunk
        # is usually over and the next one not planned yet. A predicted contact triggers a check out of cadence.
        assessment = self.h2.assess(self.env, traj_world, i)
        if assessment is None and self.waypoints % K_WAYPOINTS:
            return None
        d = self.check('mid', traj_world, i, assessment=assessment)
        if d['tier'] == 'T0':
            return None
        if d['action'] == 'reevaluate':
            self.trace.invalidate(d['artifacts'])
            return 'replan'
        if d['action'] == 'h2':
            self.h2.execute(d['assessment'], self.env)
            return 'replan'
        raise RecoveryInterrupt(d)

    def establish(self, k):
        sub = self.trace.subtasks[k]
        for e in sub.negates:
            self.ledger.pop(e, None)
        for e in sub.establishes:
            ref = None
            if e[0] == 'holding':
                x, ee = object_geometry(self.env, e[1]), self.env.get_ee_pos()
                at_object = x['n_points'] > 0 and np.all(ee >= x['aabb_min'] - TAU_POS) and \
                    np.all(ee <= x['aabb_max'] + TAU_POS)
                if self.gripper_closed() and at_object:
                    ref = self.ee_offset(x['centroid'])
            else:   # over(X, Y): Y as the detector first saw it in this sub-task run (see measure)
                ref = self.trace.reference[e[2]]
            self.ledger[e] = dict(by=k, ref=ref)

    def run_subtask(self):
        k = self.cur = self.j
        sub = self.trace.subtasks[k]
        self.check_sim_limit()
        if self.reentry is not None and k >= self.reentry['until']:
            self.reentry = None
        if self.reentry is not None and k not in self.reentry['need'] and self.valid(k, self.geometry_cache()):
            self.log('subtask_skip', index=k, text=sub.text)
            self.j = k + 1
            return
        for e in sub.establishes:   # about to be (re-)established
            self.ledger.pop(e, None)
        d = self.check('start')
        if d['tier'] != 'T0':
            raise RecoveryInterrupt(d)
        self.trace.begin_subtask(k)
        self.log('subtask_start', index=k, text=sub.text)
        self.trace.original['composer'](sub.text)   # the shared-dict entry: wrappers installed by the runner see it
        self.trace.end_subtask()
        self.establish(k)
        self.completed.append(sub.text)
        self.j = k + 1
        self.log('subtask_end', index=k, text=sub.text)
        d = self.check('end')
        if d['tier'] != 'T0':
            raise RecoveryInterrupt(d)

    def apply(self, d):
        action = d['action']
        self.last_problems = d.get('problems', [])
        if action == 'resume':                 # ours T4
            self.t4_count[d['effect']] = self.t4_count.get(d['effect'], 0) + 1
            self.reentry = dict(need=set(d['need']), until=self.j)
            self.j = d['resume_at']
        elif action == 'regenerate':           # ours T5: keep the valid prefix, regenerate the suffix
            self.regenerate(d['start'], d['problems'], keep=True, resume_at=d['start'])
        elif action == 'requery':              # B2: new program from the current state
            self.regenerate(0, d['problems'], keep=False, resume_at=0)
        elif action == 'backtrack':            # B3
            if d['open_gripper']:
                self.open_gripper()
            self.j = d['to']
        elif action == 'retry_subtask':        # B4 tier 1
            self.retries[self.cur] = self.retries.get(self.cur, 0) + 1
            self.j = self.cur
        else:
            assert action == 'abort_attempt', action
            self.ladder()

    def run(self):
        try:
            texts = self.trace.plan(self.instruction) if self.program is None else list(self.program)
            self.trace.set_program([SubTask(i, t) for i, t in enumerate(texts)],
                                   reason='initial' if self.program is None else 'given program')
            self.log('program', subtasks=texts, t0_sim=self.t0_sim)
            self.trace.dry_run(0, self.predicted_state())
            while self.stop is None:
                try:
                    if self.j < len(self.trace.subtasks):
                        self.run_subtask()
                        continue
                    self.cur = None
                    d = self.check('program_end')
                    if d['tier'] == 'T0':
                        break
                    raise RecoveryInterrupt(d)
                except RecoveryInterrupt as interrupt:
                    self.apply(interrupt.decision)
        except EpisodeSimLimit:
            self.stop = 'sim time limit'
        finally:
            self.log('episode_end', stop=self.stop)
            self.log_file.close()
            self.trace.dump(self.output / 'program_trace.json')
        return dict(method=self.method, stop=self.stop, sim_time_s=self.clock() - self.t0_sim,
                    self_occlusion=self.self_occlusion, suppressed_occlusions=self.n_suppressed,
                    n_requeries=self.n_requeries, n_acquisitions=self.n_acquisitions, tiers=self.tiers,
                    program_versions=len(self.trace.programs), final_program=[s.text for s in self.trace.subtasks])
