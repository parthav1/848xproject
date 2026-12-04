"""H1 (ours): program recorder and dependency trace over the cached VoxPoser program.

Per episode this records the program tree
    planner -> composer sub-tasks -> value-map lambdas / parse_query_obj -> detect(object)
with, for every artifact, the objects it read and a geometry snapshot of each object at the time of
the read (oracle-mask point cloud, the same source as VoxPoser's `detect`).

Effects of each sub-task (effect_model.py) are inferred on a *dry run* of the sub-task: the composer code
runs with `execute` / `reset_to_default_pose` replaced by recorders, and the recorded maps are evaluated on
the current observation (no motion).

The VoxPoser source is not edited: every hook replaces an entry of the shared `variable_vars` dict
that all LMPs read (scout/baselines.md 0.1), or wraps one LMP instance's `_cached_api_call`.
"""
import ast
import copy
import json
import re

import numpy as np
from effect_model import execute_effects, fmt
from interfaces import EE_ALIAS, TABLE_ALIAS
from utils import VoxelIndexingWrapper

MAP_LMPS = ['get_affordance_map', 'get_avoidance_map', 'get_rotation_map', 'get_velocity_map', 'get_gripper_map']
ROLES = ['affordance_map', 'avoidance_map', 'rotation_map', 'velocity_map', 'gripper_map']



def object_geometry(env, name):
    """Shared detector geometry of one object: centroid / AABB of its oracle-mask points over env.camera_names."""
    if name.lower() in EE_ALIAS:
        p = env.get_ee_pos()
        return dict(centroid=p, aabb_min=p, aabb_max=p, n_points=1)
    points = []
    for cam in env.camera_names:
        mask = getattr(env.latest_obs, f'{cam}_mask').reshape(-1)
        cloud = getattr(env.latest_obs, f'{cam}_point_cloud').reshape(-1, 3)
        points.append(cloud[np.isin(mask, env.name2ids[name])])
    points = np.concatenate(points)
    if len(points) == 0:
        return dict(centroid=None, aabb_min=None, aabb_max=None, n_points=0)
    return dict(centroid=points.mean(axis=0), aabb_min=points.min(axis=0), aabb_max=points.max(axis=0),
                n_points=len(points))




def _array(voxel_map):
    return voxel_map.array if isinstance(voxel_map, VoxelIndexingWrapper) else voxel_map


def _copy_map(voxel_map):
    # copy.deepcopy would return the bare array: VoxelIndexingWrapper forwards every attribute to it
    return VoxelIndexingWrapper(voxel_map.array.copy()) if isinstance(voxel_map, VoxelIndexingWrapper) \
        else voxel_map.copy()


def visible_change(env, name, ref_obs, cur_obs, occluder_ids):
    """Visibility-consistent comparison of one object between two observations (shared detector).
    Only static cameras (pixels correspond over time; not the wrist camera) and only pixels covered by no
    occluder (robot or held object) in either observation are compared.
    Returns (coverage, delta): coverage = object pixels now / object pixels in the reference (static cameras,
    any occlusion); delta = current minus reference centroid of the object's points on the compared pixels
    (None if either side has none)."""
    ids = env.name2ids[name]
    ref_points, cur_points, n_ref, n_cur = [], [], 0, 0
    for cam in env.camera_names:
        if cam == 'wrist':
            continue
        ref_mask = getattr(ref_obs, f'{cam}_mask').reshape(-1)
        cur_mask = getattr(cur_obs, f'{cam}_mask').reshape(-1)
        free = ~(np.isin(ref_mask, occluder_ids) | np.isin(cur_mask, occluder_ids))
        ref_obj, cur_obj = np.isin(ref_mask, ids), np.isin(cur_mask, ids)
        n_ref, n_cur = n_ref + int(ref_obj.sum()), n_cur + int(cur_obj.sum())
        ref_points.append(getattr(ref_obs, f'{cam}_point_cloud').reshape(-1, 3)[ref_obj & free])
        cur_points.append(getattr(cur_obs, f'{cam}_point_cloud').reshape(-1, 3)[cur_obj & free])
    ref_points, cur_points = np.concatenate(ref_points), np.concatenate(cur_points)
    delta = None if len(ref_points) == 0 or len(cur_points) == 0 else cur_points.mean(axis=0) - ref_points.mean(axis=0)
    return n_cur / n_ref, delta


class Artifact:
    """One LMP call made while a sub-task ran: a value-map lambda or a parse_query_obj result."""

    def __init__(self, id, subtask, lmp, query, parent, dry):
        self.id, self.subtask, self.lmp, self.query, self.parent, self.dry = id, subtask, lmp, query, parent, dry
        self.code = None
        self.reads = {}       # object -> geometry at its read during the last evaluation
        self.n_evals = 0
        self.valid = False    # map caching (ours): the cached value may be reused
        self.value = None

    def record(self):
        return dict(id=self.id, subtask=self.subtask, lmp=self.lmp, query=self.query, parent=self.parent,
                    dry=self.dry, code=self.code, n_evals=self.n_evals,
                    reads={o: dict(centroid=None if g['centroid'] is None else np.asarray(g['centroid']).tolist(),
                                   n_points=int(g['n_points']), t_sim=g['t_sim']) for o, g in self.reads.items()})


class SubTask:
    def __init__(self, index, text):
        self.index, self.text = index, text
        self.code = None
        self.calls = []            # execute / reset_to_default_pose calls of the last (dry or real) run
        self.establishes, self.negates, self.requires = [], [], []
        self.dry_artifacts, self.last_artifacts = [], []
        self.runs = 0

    def record(self):
        return dict(index=self.index, text=self.text, code=self.code,
                    calls=[dict(kind=c['kind'], roles=c.get('roles')) for c in self.calls],
                    establishes=[fmt(e) for e in self.establishes], negates=[fmt(e) for e in self.negates],
                    requires=[fmt(e) for e in self.requires], runs=self.runs,
                    dry_artifacts=self.dry_artifacts, last_artifacts=self.last_artifacts)


def is_linear(planner_code):
    """True if the planner code is only `objects = ...` and straight `composer("<text>")` calls."""
    for node in ast.parse(planner_code).body:
        if isinstance(node, ast.Assign) and [t.id for t in node.targets if isinstance(t, ast.Name)] == ['objects']:
            continue
        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name) and node.value.func.id == 'composer'
                and len(node.value.args) == 1 and isinstance(node.value.args[0], ast.Constant)):
            return False
    return True


class ProgramTrace:
    def __init__(self, lmps, lmp_env, env, clock):
        self.lmps, self.lmp_env, self.env, self.clock = lmps, lmp_env, env, clock
        self.vars = lmps['plan_ui']._variable_vars   # one dict shared by planner, composer and low-level LMPs
        self.original = {name: self.vars[name] for name in
                         MAP_LMPS + ['parse_query_obj', 'detect', 'execute', 'reset_to_default_pose', 'composer']}
        self.last_code = {}
        self.generated = []         # (lmp, code, sub-task index or None) of every LMP code request, in order (verify.py)
        for name in ['plan_ui', 'composer_ui', 'parse_query_obj'] + MAP_LMPS:
            self._capture_code(name, lmps[name])
        for name in MAP_LMPS + ['parse_query_obj']:
            self.vars[name] = self._wrap_lmp(name, self.original[name])
        self.vars['detect'] = self._detect
        self.vars['execute'] = self._execute
        self.vars['reset_to_default_pose'] = self._reset_to_default_pose
        self.mode = 'run'           # 'dry': execute/reset are recorded, not run
        self.cache_maps = False     # ours: reuse a map lambda's value until it is invalidated
        self.artifacts, self.stack, self.current_artifacts = [], [], []
        self.reference = {}         # detector reference: object -> geometry at its first read in this sub-task run
        self.current = None
        self.subtasks = []
        self.programs = []          # every program version: dict(reason, texts)
        self.planner_calls = []

    # ---------------- hooks ----------------
    def _capture_code(self, name, lmp):
        call = lmp._cached_api_call

        def captured(**kwargs):
            code = call(**kwargs)
            self.last_code[name] = code
            self.generated.append((name, code, None if self.current is None else self.current.index))
            return code
        lmp._cached_api_call = captured

    def _wrap_lmp(self, name, lmp):
        def call(query, **kwargs):
            art = Artifact(len(self.artifacts), -1 if self.current is None else self.current.index, name, query,
                           self.stack[-1].id if self.stack else None, self.mode == 'dry')
            self.artifacts.append(art)
            self.current_artifacts.append(art)
            self.stack.append(art)
            try:
                ret = lmp(query, **kwargs)
            finally:
                self.stack.pop()
            art.code = self.last_code[name]
            if name == 'parse_query_obj':   # DynamicObservation / IterableDynamicObservation; never cached
                ret.func = self._lambda(art, ret.func, cache=False)
                return ret
            return self._lambda(art, ret, cache=True)
        return call

    def _lambda(self, art, function, cache):
        def evaluate():
            if cache and self.cache_maps and art.valid:
                return _copy_map(art.value)
            art.reads = {}
            self.stack.append(art)
            try:
                value = function()
            finally:
                self.stack.pop()
            art.n_evals += 1
            if cache and self.cache_maps:
                art.value, art.valid = _copy_map(value), True
            return value
        evaluate.artifact = art
        return evaluate

    def _detect(self, obj_name):
        obs = self.original['detect'](obj_name)
        if obj_name.lower() not in TABLE_ALIAS:
            geo = dict(object_geometry(self.env, obj_name), t_sim=self.clock(), obs=self.env.latest_obs)
            for art in self.stack:
                art.reads[obj_name] = geo
            if self.mode == 'run' and obj_name not in self.reference:
                self.reference[obj_name] = geo
        return obs

    def _execute(self, movable_obs_func, affordance_map=None, avoidance_map=None, rotation_map=None,
                 velocity_map=None, gripper_map=None):
        fns = dict(movable=movable_obs_func.func, affordance_map=affordance_map, avoidance_map=avoidance_map,
                   rotation_map=rotation_map, velocity_map=velocity_map, gripper_map=gripper_map)
        roles = {role: fn.artifact.id for role, fn in fns.items() if fn is not None}
        self.current.calls.append(dict(kind='execute', roles=roles, fns=fns))
        if self.mode == 'dry':
            return None
        return self.original['execute'](movable_obs_func, affordance_map=affordance_map, avoidance_map=avoidance_map,
                                        rotation_map=rotation_map, velocity_map=velocity_map, gripper_map=gripper_map)

    def _reset_to_default_pose(self):
        self.current.calls.append(dict(kind='reset_to_default_pose'))
        if self.mode == 'dry':
            return None
        return self.original['reset_to_default_pose']()

    # ---------------- program ----------------
    def plan(self, query):
        """One planner LMP call with `composer` replaced by a recorder: returns the sub-task texts."""
        texts = []
        self.vars['composer'] = texts.append
        try:
            self.lmps['plan_ui'](query)
        finally:
            self.vars['composer'] = self.original['composer']
        code = self.last_code['plan_ui']
        self.planner_calls.append(dict(query=query, code=code, subtasks=list(texts), linear=is_linear(code)))
        return texts

    def set_program(self, subtasks, reason):
        for i, sub in enumerate(subtasks):
            sub.index = i
        self.subtasks = subtasks
        self.programs.append(dict(reason=reason, texts=[s.text for s in subtasks]))

    def dry_run(self, start, state):
        """Generate (cached) code for subtasks[start:] and infer their effects. `state` is the predicted
        state before subtasks[start]: dict(held=set of objects, gripper=0./1., ee=world xyz, over={X: Y})."""
        state = copy.deepcopy(state)
        for sub in self.subtasks[start:]:
            self.mode, self.current, self.current_artifacts = 'dry', sub, []
            sub.calls = []
            try:
                self.lmps['composer_ui'](sub.text)
                sub.code = self.last_code['composer_ui']
                sub.establishes, sub.negates, sub.requires = self._infer_effects(sub, state)
            finally:
                sub.dry_artifacts = [a.id for a in self.current_artifacts]
                self.mode, self.current, self.current_artifacts = 'run', None, []

    def _infer_effects(self, sub, state):
        est, neg, req = [], [], []
        for call in sub.calls:
            if call['kind'] == 'reset_to_default_pose':
                state['ee'] = self.env.init_obs.gripper_pose[:3].copy()
                continue
            fns = call['fns']
            movable = fns['movable']()['name']
            gripper_map = None if fns['gripper_map'] is None else fns['gripper_map']()
            targets, target = [], None
            if fns['affordance_map'] is not None:
                affordance = _array(fns['affordance_map']())
                art = fns['affordance_map'].artifact
                targets = [o for o in art.reads if o.lower() not in EE_ALIAS]
                voxel = np.argwhere(affordance > 0).mean(axis=0)
                target = self.lmp_env._voxel_to_world(voxel)
                if gripper_map is None:
                    gripper = state['gripper']
                else:   # VoxPoser's own last-waypoint gripper rule, incl. the "less common value" override
                    rotation = self.lmp_env._get_default_voxel_map('rotation')()
                    velocity = self.lmp_env._get_default_voxel_map('velocity')()
                    gripper = self.lmp_env._path2traj(voxel[None], rotation, velocity, gripper_map)[-1][3]
            else:       # execute() without affordance: gripper value at the (predicted) current ee voxel
                v = self.lmp_env._world_to_voxel(state['ee'])
                gripper = state['gripper'] if gripper_map is None else gripper_map[v[0], v[1], v[2]]
            opened = gripper_map is not None and bool(np.any(_array(gripper_map) == 1))
            call['effect_inputs'] = dict(movable=movable, targets=targets, target=target, gripper_end=float(gripper),
                                         opened=opened)   # kept for the static checks (verify.py)
            e, n, r = execute_effects(state, movable.lower() in EE_ALIAS, movable, targets, target,
                                      art.reads[targets[0]] if len(targets) == 1 else None, gripper, opened)
            est, neg, req = est + e, neg + n, req + r
            if movable.lower() in EE_ALIAS and target is not None:
                state['ee'] = target
        return est, neg, req

    # ---------------- runtime ----------------
    def begin_subtask(self, k):
        self.mode, self.current, self.current_artifacts = 'run', self.subtasks[k], []
        self.current.calls = []
        self.reference = {}

    def end_subtask(self):
        self.current.last_artifacts = [a.id for a in self.current_artifacts]
        self.current.runs += 1

    def current_map_artifacts(self):
        return [a for a in self.current_artifacts if a.lmp in MAP_LMPS]

    def current_movable(self):
        """Object name read by the movable of the running execute() call, or None."""
        calls = [c for c in self.current.calls if c['kind'] == 'execute']
        if not calls:
            return None
        return calls[-1]['fns']['movable']()['name']

    def invalidate(self, artifact_ids):
        for i in artifact_ids:
            self.artifacts[i].valid = False

    def dump(self, path):
        path.write_text(json.dumps(dict(planner_calls=self.planner_calls, programs=self.programs,
                                        subtasks=[s.record() for s in self.subtasks],
                                        artifacts=[a.record() for a in self.artifacts]), indent=1))


def load_recorded_calls(program_log):
    """(lmp name, query, code) for every '## "<lmp>" generated code' block in a run_voxposer program.log.
    The code is VoxPoser's post-processed code string (what was executed)."""
    text = re.sub(r'\x1b\[[0-9;]*m', '', program_log.read_text())
    calls = []
    for block in text.split('########################################\n## "')[1:]:
        name = block.split('"', 1)[0]
        body = block.split('########################################\n', 1)[1]
        lines = body.split('\n')
        if lines[0].startswith('objects = '):
            lines = lines[1:]
        query = lines[0][len('# Query: '):-1]
        code = []
        for line in lines[1:]:
            if line == '':
                break
            code.append(line)
        calls.append((name, query, '\n'.join(code)))
    return calls
