"""
LIBERO-PRO behavior-tree executor.

Owns the per-trial mutable state (``holding``, last pick label / position, label bindings) and
dispatches each BT leaf to a handler in ``libero_pro.primitives``. Handlers are free functions
``(executor, params)``. Binding and scene-diff logic lives in ``binding.BindingMixin``, the grasp close
and informative-moment captures in ``grasp_close.GraspCloseMixin``.
"""
from __future__ import annotations

import os
import time
from typing import Any, Optional

import mujoco
import numpy as np

from spark_core import skillset
from spark_bench.libero_pro.avoidance.path_planner import GOAL_OUTSIDE
from spark_bench.libero_pro.binding import BindingMixin, action_uses_keypoint
from spark_bench.libero_pro.conditions import TreeMixin
from spark_bench.libero_pro.grasp_close import GraspCloseMixin
from spark_bench.libero_pro.ik import compute_ik_6dof, get_q
from spark_bench.libero_pro.motion import (
    find_actuator_ids,
    find_ee_site,
    find_joint_ids,
    find_robot_base_world,
    gripper_action,
    gripper_action_hold,
    joint_move,
    sim_step,
    move_to,
    move_to_pose,
)
from spark_bench.libero_pro.perception import _drawer_part_of_cabinet, redetect_agentview
from spark_bench.libero_pro.primitives import drawer as _drawer
from spark_bench.libero_pro.primitives import keypoint as _keypoint
from spark_bench.libero_pro.primitives import knob as _knob
from spark_bench.libero_pro.primitives import push as _push
from spark_bench.libero_pro.primitives import simple as _simple

__all__ = ['LiberoExecutor', 'execute_on_libero']

SCENE_DIFF_FRESHNESS_S = 0.05


class TransitAborted(Exception):
    """A planned free-space move found no path (cfg.avoidance): the step stops here and the runner's recovery takes
    over (executor.abort / trial_meta['scene_abort'] are set before this is raised)."""


def _flatten_tree(tree: Any) -> list[dict]:
    """Depth-first flatten of a BT score into its leaf primitives.

    This open-loop executor has no per-subtree success signal: a ``retry`` inlines as one attempt
    (trial-level recovery supplies the re-attempts) and a ``fallback`` runs only its nominal branch.
    """
    actions: list[dict] = []

    def _walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        t = node.get('type')
        if t in ('sequence', 'selector', 'retry'):
            for c in node.get('children', []) or []:
                _walk(c)
        elif t == 'fallback':
            children = node.get('children', []) or []
            if children:
                _walk(children[0])
        else:
            actions.append(node)

    _walk(tree)
    return actions


def _handle_grasp_se3(executor, params: dict) -> None:
    """Compound pick: ``move_to_keypoint`` then ``grasp``."""
    _keypoint.handle(executor, {
        'keypoint_label': params.get('keypoint_label', ''),
        'offset_x': params.get('offset_x', 0.0),
        'offset_y': params.get('offset_y', 0.0),
        'offset_z': params.get('offset_z', 0.0),
    })
    _simple.handle_grasp(executor, {'force': params.get('force', 100)})


_HANDLERS = {
    'move_to_keypoint': _keypoint.handle,
    'grasp':            _simple.handle_grasp,
    'grasp_se3':        _handle_grasp_se3,
    'release':          _simple.handle_release,
    'move_relative':    _simple.handle_move_relative,
    'wait':             _simple.handle_wait,
    'turn_knob':        _knob.handle_turn_knob,
    'rotate':           _knob.handle_rotate,
    'screw':            _knob.handle_rotate,      # the planner emits 'screw' for knob turns
    'push_object':      _push.handle_push_object,
    'open_drawer':      _drawer.handle_open_drawer,
    'pull':             _drawer.handle_open_drawer,   # the recovery grammar's name for open_drawer
}


class LiberoExecutor(BindingMixin, GraspCloseMixin, TreeMixin):
    """Executes a behaviour tree against a LIBERO ``OffScreenRenderEnv``."""

    def __init__(self, env, cfg, det_map: dict, *,
                 sam3=None, depth: Optional[np.ndarray] = None,
                 cam_pos: Optional[np.ndarray] = None,
                 cam_mat: Optional[np.ndarray] = None,
                 cam_fovy: Optional[float] = None,
                 cam_w: int = 640, cam_h: int = 480,
                 instruction: str = '',
                 prompts_for_refresh: Optional[list] = None,
                 trial_meta: Optional[dict] = None,
                 wrist_depth: Optional[np.ndarray] = None,
                 wrist_cam=None):
        self.env = env
        self.cfg = cfg
        self.det_map = det_map
        self.det_map_plan = dict(det_map)   # plan-time detections; refreshes may rebind a label later
        self.sam3 = sam3
        self.depth = depth
        self.cam_pos = cam_pos
        self.cam_mat = cam_mat
        self.cam_fovy = cam_fovy
        self.cam_w = cam_w
        self.cam_h = cam_h
        # Wrist frame of the same perception call (cfg.avoidance builds its map from both views).
        self.wrist_depth = wrist_depth
        self.wrist_cam = wrist_cam
        self._avoid = None              # avoidance.executor_hook.AvoidanceContext, built on the first planned move
        self._cur_params: dict = {}     # params of the plan step being executed (avoid / margin / path slots)
        self._cur_step: Optional[int] = None
        self.instruction = instruction
        # Prompts the freshness gate re-detects with between primitives (no-op when empty).
        self.prompts_for_refresh = list(prompts_for_refresh or [])

        self.model = env.sim.model._model
        self.data = env.sim.data._data
        self.joint_ids = find_joint_ids(self.model)
        self.ee_site = find_ee_site(self.model)
        self.ndof = len(self.joint_ids)
        self.arm_actuator_ids, self.gripper_actuator_ids = find_actuator_ids(self.model, self.ndof)
        self.robot_base_world = find_robot_base_world(self.model, self.data)
        self._invalid = self.ee_site < 0 or self.ndof < 6

        # Per-trial state.
        self.holding: bool = False
        self.pick_failed: Optional[str] = None   # SPARK_MOTION_FIX: set by _common.fail_pick, ends the pick's sequence
        self.last_pick_label: Optional[str] = None
        self.last_pick_det_pos: Optional[np.ndarray] = None
        self.last_pick_shape: Optional[dict] = None   # keypoint._rim_shape of a rim-pinched pick (shape / ask arms)
        self.last_place_target: Optional[np.ndarray] = None
        # Set by open_drawer: interior of the pulled-out tray, for a follow-up place-into-drawer.
        self.last_drawer_tray_pos: Optional[np.ndarray] = None
        self.trial_meta: dict = trial_meta if trial_meta is not None else {}
        # Plan-time binding (label -> position_3d) for the scene diff; self-caused changes (retargets,
        # releases) re-bind their labels as they happen.
        self.plan_binding: dict[str, Optional[np.ndarray]] = {
            k: (np.asarray(d.position_3d, dtype=float).copy()
                if getattr(d, 'position_3d', None) is not None else None)
            for k, d in det_map.items()}
        # Set when the scene diff routes execution to the runner's recovery loop; run() stops then.
        self.abort: Optional[dict] = None
        self._finger_addrs: Optional[list[int]] = None
        self._pre_place_snapshot: Optional[dict] = None
        self._sticky_flags: dict[str, str] = {}
        # Same-source displacement reference: the agentview-only centroid each label was bound at.
        # Re-detections are agentview-only while the plan binding may be wrist-fused, and the cameras
        # disagree by a systematic 1-2 cm, so displacement is measured agentview vs agentview.
        self.agent_ref: dict[str, np.ndarray] = {}
        for k, d in det_map.items():
            p = getattr(d, 'position_agentview', None)
            if p is None:
                p = getattr(d, 'position_3d', None)
            if p is not None:
                self.agent_ref[k] = np.asarray(p, dtype=float).copy()
        # Per-capture fresh observations (reset by each sticky merge). Verdict paths read these, never
        # the retained det_map entries.
        self._fresh_dets: dict[str, Any] = {}
        self._fresh_out_of_gate: dict[str, Any] = {}
        self._fresh_groups: dict[str, list] = {}
        # Wall-clock time of the last perception (det_map was just computed by the caller).
        self._last_perception_t: float = self._perception_clock()

    def _perception_clock(self, wall: Optional[float] = None) -> float:
        """The freshness gate's clock: under cfg.freshness_steps the env step count (so a stamp of 0 is always
        stale), else wall time, which makes the gate's branch depend on machine speed."""
        if getattr(self.cfg, 'freshness_steps', 0):
            return float(getattr(self.env, 'env', self.env).timestep)
        return time.time() if wall is None else wall

    # Thin wrappers around motion/ik so handler bodies stay short.
    def _move_to(self, target, gripper_open, steps=200, **kw) -> float:
        return move_to(self.env, self.model, self.data, self.joint_ids, self.ee_site,
                       self.arm_actuator_ids, self.gripper_actuator_ids,
                       target, gripper_open, steps=steps, **kw)

    def _move_to_pose(self, target_pos, target_mat, gripper_open, steps: int = 200, **kw) -> tuple:
        """Position-and-orientation OSC move; see motion.move_to_pose."""
        return move_to_pose(self.env, self.model, self.data, self.joint_ids, self.ee_site,
                            self.arm_actuator_ids, self.gripper_actuator_ids,
                            target_pos, target_mat, gripper_open, steps=steps, **kw)

    def _joint_move(self, q_target, gripper_open, steps=200, kp=40.0, kd=12.0) -> None:
        joint_move(self.env, self.model, self.data, self.joint_ids, self.ee_site,
                   self.arm_actuator_ids, self.gripper_actuator_ids,
                   q_target, gripper_open, steps=steps, kp=kp, kd=kd)

    def _transit(self, target, gripper_open, steps: int = 200, *, label: Optional[str] = None,
                 monitored: bool = False, **kw) -> float:
        """Free-space move to the hover point of a pick or place.

        cfg.avoidance off (default), or the step says ``path: direct`` / ``avoid: none``: exactly the move the
        primitive made before (``_move_to_monitored`` when ``monitored``, else ``_move_to``). On: a path through
        the avoidance map, tracked waypoint by waypoint with the same controller, the last segment being the
        original move to ``target`` (so scene-diff monitoring and its retarget still act on the final segment).
        No path: abort to recovery (TransitAborted), or the direct move under cfg.avoidance_on_fail='direct'.
        """
        def direct():
            if monitored:
                return self._move_to_monitored(label or '', target, gripper_open, steps=steps)
            return self._move_to(target, gripper_open, steps=steps, **kw)

        if not getattr(self.cfg, 'avoidance', False):
            return direct()
        if self._avoid is None:
            from spark_bench.libero_pro.avoidance.executor_hook import AvoidanceContext
            self._avoid = AvoidanceContext(self)
        res = self._avoid.plan(target, label, self._cur_params or {})
        if res is None:
            return direct()
        if not res.path_found:
            # Outside the mapped box the map knows nothing, so it is no reason to abort (the move stays direct).
            if res.reason == GOAL_OUTSIDE or getattr(self.cfg, 'avoidance_on_fail', 'recover') == 'direct':
                return direct()
            self.abort = {'reason': 'no_path', 'detail': res.reason, 'label': label, 'context': 'transit',
                          't': time.time()}
            self.trial_meta['scene_abort'] = self.abort
            raise TransitAborted(res.reason)
        wps = np.asarray(res.waypoints, dtype=float)
        tgt = np.asarray(target, dtype=float)
        wps = [w for w in wps if np.linalg.norm(w - tgt) > 1e-4]   # the final segment is the original move
        wp_steps = int(getattr(self.cfg, 'avoidance_waypoint_steps', 60))
        for w in wps:
            self._move_to(w, gripper_open, steps=wp_steps, tol=0.015)   # pass-through: no need to settle
        return direct()

    def _gripper(self, open_gripper, steps=60) -> None:
        gripper_action(self.env, open_gripper, steps=steps)

    def _gripper_hold(self, open_gripper, steps=60) -> None:
        """Open/close while OSC regulates the EE to its current pose (drawer pull, knob turn)."""
        gripper_action_hold(self.env, self.model, self.data, self.ee_site, open_gripper, steps=steps)

    def _ik6(self, target_pos, target_quat) -> np.ndarray:
        return compute_ik_6dof(self.model, self.data, self.joint_ids, self.ee_site, target_pos, target_quat)

    def _ee(self) -> np.ndarray:
        mujoco.mj_forward(self.model, self.data)
        return self.data.site_xpos[self.ee_site].copy() if self.ee_site >= 0 else np.zeros(3)

    def _q_now(self) -> np.ndarray:
        return get_q(self.model, self.data, self.joint_ids)

    def _goal_satisfied(self) -> bool:
        """
        Best-effort BDDL goal check (False on any failure).

        SPARK_NO_ORACLE=1 (set by the protocol scripts) makes this always False: the pre-action
        short-circuit, the push stop-poll and the drawer pull poll then lose the simulator's success
        signal, which a real robot does not have. Episode-end scoring is unaffected.
        """
        if os.environ.get('SPARK_NO_ORACLE', '').strip() in ('1', 'true', 'yes'):
            return False
        try:
            return bool(self.env.check_success())
        except Exception:
            return False

    def run(self, score: dict) -> None:
        if self._invalid:
            return
        actions = _flatten_tree(score.get('tree', {}))
        trace = getattr(self.cfg, '_trace', None)  # dyn/trace.py, off unless asked for
        if trace is not None:
            trace.start_attempt(self)
        if self.cfg.verbose:
            print(f"[Plan] {len(actions)} actions: {[a.get('type', '?') for a in actions]}")
            for a in actions:
                if a.get('params', {}).get('keypoint_label'):
                    print(f"{a['type']}: keypoint_label={a['params']['keypoint_label']}")
        if getattr(self.cfg, 'post_conditions', False):
            self._run_tree(score)
            actions = []
        for idx, act in enumerate(actions):
            # Goal already satisfied: an extra push after the plate lands knocks it back out.
            if self._goal_satisfied():
                if self.cfg.verbose:
                    print(f"[Exec] goal already satisfied before action {idx} ({act.get('type')}); "
                          f"short-circuit")
                break
            if not self.dispatch_action(idx, act) or self.abort is not None or self.pick_failed:
                # Scene diff aborted: let the runner's recovery loop take over with a fresh detect.
                if self.cfg.verbose and self.abort is not None:
                    print(f"[SceneDiff] abort at action {idx}: {self.abort}")
                break
        if trace is not None:
            trace.end_attempt()
        # Publish the end-of-execution binding so the recovery loop's scene diff compares against the
        # end state (otherwise the just-placed object reads as an external 'moved' forever).
        try:
            self.trial_meta['final_binding'] = {
                k: ([float(x) for x in v] if v is not None else None)
                for k, v in self.plan_binding.items()}
        except Exception:
            pass

    def dispatch_action(self, act_idx: int, act: dict) -> bool:
        """Dispatch one leaf. False when the pre-primitive scene diff aborted into recovery."""
        atype = act.get('type')
        params = act.get('params', {}) or {}
        self._maybe_refresh_perception(act)
        if (atype == 'move_to_keypoint' and bool(getattr(self, 'holding', False))
                and getattr(self.cfg, 'verify_placed_mode', 'original') in ('geom_temporal', 'adaptive')):
            from spark_bench.libero_pro.perception.adaptive_verify import capture_pre_place_snapshot
            capture_pre_place_snapshot(self)
        if not self._pre_primitive_gate(act_idx, act):
            return False
        self._cur_params, self._cur_step = params, act_idx
        if self.cfg.verbose:
            ee = self._ee()
            print(f"[Exec {act_idx}] {atype} params={params} "
                  f"ee=({ee[0]:.3f},{ee[1]:.3f},{ee[2]:.3f}) holding={self.holding}")
        if skillset.is_withheld(atype):
            self.trial_meta.setdefault('skillset_skipped', []).append(atype)
            return self.abort is None
        handler = _HANDLERS.get(atype)
        trace = getattr(self.cfg, '_trace', None)
        if trace is not None:
            trace.enter_note(act_idx, atype, params.get('keypoint_label'))
        ev = {'i': act_idx, 'type': atype, 'label': params.get('keypoint_label'),
              't0': time.time(), 'step0': sim_step(getattr(self, 'env', None))}
        try:
            if handler is not None:
                handler(self, params)
        except TransitAborted:   # cfg.avoidance: no path; abort is set, the runner's recovery takes over
            pass
        finally:   # one record per executed step, also when the episode clock ends inside it
            ev.update(t1=time.time(), step1=sim_step(getattr(self, 'env', None)),
                      ok=self.abort is None and not getattr(self, 'pick_failed', None))
            self.trial_meta.setdefault('step_events', []).append(ev)
        return self.abort is None

    def _maybe_refresh_perception(self, act: dict) -> None:
        """Freshness gate: re-run SAM3 before a keypoint-referencing action when the detections are
        older than cfg.freshness_timeout_s (or, with cfg.scene_diff, older than 50 ms)."""
        timeout = getattr(self.cfg, 'freshness_timeout_s', None)
        scene_diff_on = bool(getattr(self.cfg, 'scene_diff', False))
        if timeout is None and not scene_diff_on:
            return
        if self.sam3 is None or not self.prompts_for_refresh or not action_uses_keypoint(act):
            return
        age = self._perception_clock() - self._last_perception_t
        limit = SCENE_DIFF_FRESHNESS_S if scene_diff_on else float(timeout)
        steps = getattr(self.cfg, 'freshness_steps', 0)
        if steps:  # freshness_steps env steps stand for the 50 ms; other timeouts scale from that
            limit = steps * limit / SCENE_DIFF_FRESHNESS_S
        if age < limit:
            return
        try:
            fresh = redetect_agentview(self.env, self.sam3, self.prompts_for_refresh, self.cfg,
                                       all_instances=self._sticky_enabled())
        except Exception as e:
            if self.cfg.verbose:
                print(f"[Freshness] redetect failed: {e}")
            return
        n_labels, n_updated = self._merge_fresh_detections(fresh)
        # The refresh map is built without the planning-time part-of rule: a fresh 'drawer' on the wine
        # rack overwrote the cabinet binding and the place went to the rack.
        _drawer_part_of_cabinet(self.det_map)
        self._last_perception_t = self._perception_clock()
        if self.cfg.verbose and n_labels:
            print(f"[Freshness] re-detected {n_labels} ({n_updated} updates, {n_labels-n_updated} new)")


def execute_on_libero(env, score: dict, det_map: dict, cfg, *,
                      sam3=None, depth=None,
                      cam_pos=None, cam_mat=None, cam_fovy=None,
                      cam_w: int = 640, cam_h: int = 480,
                      instruction: str = '',
                      prompts_for_refresh: Optional[list] = None,
                      trial_meta: Optional[dict] = None,
                      wrist_depth=None, wrist_cam=None) -> None:
    """
    Build a ``LiberoExecutor`` and run ``score`` against ``env``.

    ``prompts_for_refresh`` is the prompt list of the initial SAM3 call, used by the freshness gate and
    the captures. ``trial_meta`` receives the per-trial records: grasp_outcomes, capture_events,
    scene_diffs, retarget_events, scene_abort, track_*.
    """
    executor = LiberoExecutor(env, cfg, det_map, sam3=sam3, depth=depth,
                              cam_pos=cam_pos, cam_mat=cam_mat, cam_fovy=cam_fovy,
                              cam_w=cam_w, cam_h=cam_h, instruction=instruction,
                              prompts_for_refresh=prompts_for_refresh, trial_meta=trial_meta,
                              wrist_depth=wrist_depth, wrist_cam=wrist_cam)
    if executor._invalid:
        return
    executor.run(score)
