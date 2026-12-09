"""Executor integration of the avoidance map (spec sections 4.4, 5, 6).

``LiberoExecutor._transit`` calls ``AvoidanceContext.plan`` for the free-space move of a pick or place (the move to
the hover point above the target). The hover point is the pre-approach point: the skill's own straight descent
afterwards is the final approach, with avoidance off.

* Map: built lazily from the executor's perception frames (agentview depth + SAM3 masks of the plan-time detection
  map, wrist depth from the same perception call when available), once per executor, i.e. once per perception call
  (the runner makes a new executor after each recovery re-detect). Static during motion; not rebuilt by the
  freshness gate.
* Per move: the target label (and the held object while holding) is removed; r_hard grows by the held object's
  radius; the plan's optional ``avoid`` / ``margin`` / ``path`` slots apply.
* No path: ``no_path: goal_blocked | start_blocked | disconnected`` -> executor.abort (recovery), or a direct move
  under ``avoidance_on_fail = 'direct'``.

Needs MuJoCo (robot skeleton); the map and planner themselves do not.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

import mujoco
import numpy as np

from spark_bench.libero_pro.avoidance.config import AvoidanceConfig
from spark_bench.libero_pro.avoidance.map_builder import AvoidanceMapBuilder, CameraFrame, estimate_held_radius
from spark_bench.libero_pro.avoidance.path_planner import PathPlanner, PlanResult

__all__ = ['AvoidanceContext', 'robot_points', 'avoidance_config', 'resolve_label', 'DIRECT']

DIRECT = None   # plan() result meaning "move directly" (avoidance off for this move)


def robot_points(model, data) -> np.ndarray:
    """Points along the robot from its base to the fingers (body frames, linearly interpolated, forward kinematics).
    Includes robot0_base and robot0_link0: the LIBERO probe found the base at the workspace's back edge otherwise."""
    ids = [b for b in range(model.nbody)
           if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or '').startswith(
               ('robot0_base', 'robot0_link', 'robot0_right_hand', 'gripper0'))]
    if len(ids) < 2:
        return np.empty((0, 3))
    p = data.xpos[ids]
    t = np.linspace(0, 1, 8)[:, None, None]
    return ((1 - t) * p[:-1][None] + t * p[1:][None]).reshape(-1, 3)


def avoidance_config(cfg) -> AvoidanceConfig:
    """AvoidanceConfig from the runner's FairConfig fields (avoidance_*)."""
    res = int(getattr(cfg, 'avoidance_resolution', 100))
    return AvoidanceConfig(voxel_resolution=(res, res, res),
                           margin=float(getattr(cfg, 'avoidance_margin', 0.04)),
                           w_avoid=float(getattr(cfg, 'avoidance_w_avoid', 5.0)),
                           planner=getattr(cfg, 'avoidance_planner', 'astar'),
                           unknown_as_occupied=bool(getattr(cfg, 'avoidance_unknown_as_occupied', False)),
                           approach_dist=0.0)


def resolve_label(det_map: dict, label: Optional[str]) -> Optional[str]:
    """The det_map key a plan label refers to (exact, then SPARK's fuzzy match), or None."""
    if not label:
        return None
    if label in det_map:
        return label
    from spark_bench.libero_pro.primitives._common import fuzzy_get_det
    det = fuzzy_get_det(det_map, label)
    if det is None:
        return None
    for k, v in det_map.items():
        if v is det:
            return k
    return None


class AvoidanceContext:
    """One per executor (= per perception call): the fused cloud, and a plan per free-space move."""

    def __init__(self, executor):
        self.ex = executor
        self.cfg = avoidance_config(executor.cfg)
        self.planner = PathPlanner(self.cfg)
        self.builder: Optional[AvoidanceMapBuilder] = None
        self.build_error: Optional[str] = None
        self.fresh_agentview = None
        self.n = 0
        log_dir = getattr(executor.cfg, 'avoidance_log_dir', '') or ''
        self.log_dir = Path(log_dir) if log_dir else None

    # ---- map ---------------------------------------------------------------------------------------------------
    def refresh_from_agentview(self, fresh) -> None:
        """Rebuild on the next plan using synchronized depth and masks from one camera."""
        self.fresh_agentview = fresh
        self.builder = None
        self.build_error = None

    def _frames(self) -> list[CameraFrame]:
        if self.fresh_agentview is not None:
            fresh = self.fresh_agentview
            masks = {k: np.asarray(d.mask) > 0 for k, d in fresh.det_map.items()
                     if np.shape(getattr(d, 'mask', None)) == np.shape(fresh.depth)}
            return [CameraFrame(depth=fresh.depth, cam_pos=fresh.cam.pos, cam_mat=fresh.cam.mat,
                                fovy=fresh.cam.fovy, masks=masks, name='agentview_midplace')]
        ex = self.ex
        frames = []
        if ex.depth is not None and ex.cam_pos is not None:
            masks = {}
            for k, d in (getattr(ex, 'det_map_plan', None) or ex.det_map).items():
                m = getattr(d, 'mask', None)
                if m is not None and np.shape(m) == np.shape(ex.depth):
                    masks[k] = np.asarray(m) > 0
            frames.append(CameraFrame(depth=ex.depth, cam_pos=ex.cam_pos, cam_mat=ex.cam_mat, fovy=ex.cam_fovy,
                                      masks=masks, name='agentview'))
        wd, wc = getattr(ex, 'wrist_depth', None), getattr(ex, 'wrist_cam', None)
        if wd is not None and wc is not None:
            frames.append(CameraFrame(depth=wd, cam_pos=wc.pos, cam_mat=wc.mat, fovy=wc.fovy, masks={}, name='wrist'))
        return frames

    def _ensure_builder(self) -> Optional[AvoidanceMapBuilder]:
        if self.builder is None and self.build_error is None:
            try:
                frames = self._frames()
                if not frames:
                    raise ValueError('no depth frame')
                t0 = time.perf_counter()
                self.builder = AvoidanceMapBuilder(self.cfg).fuse(frames)
                self.ex.trial_meta.setdefault('avoidance_maps', []).append(
                    {'n_points': int(len(self.builder.points)), 'table_z': round(float(self.builder.table_z), 4),
                     'frames': [f.name for f in frames], 'labels': list(self.builder.labels),
                     'fuse_s': round(time.perf_counter() - t0, 3)})
            except Exception as e:  # noqa: BLE001 - a broken map falls back to direct moves, never breaks a trial
                self.build_error = repr(e)[:200]
                self.ex.trial_meta.setdefault('avoidance_maps', []).append({'error': self.build_error})
        return self.builder

    # ---- per move ----------------------------------------------------------------------------------------------
    def plan(self, target, label: Optional[str], params: dict) -> Optional[PlanResult]:
        """A plan to ``target`` for a move whose plan step has ``params``; DIRECT (None) when this move goes
        straight: path: direct, avoid: none, or no map."""
        if str(params.get('path', 'planned')).lower() == 'direct':
            return DIRECT
        avoid: Any = params.get('avoid', 'all')
        if avoid is None or (isinstance(avoid, str) and avoid.lower() == 'none'):
            return DIRECT
        b = self._ensure_builder()
        if b is None:
            return DIRECT
        ex = self.ex
        det_map = (self.fresh_agentview.det_map if self.fresh_agentview is not None
                   else getattr(ex, 'det_map_plan', None) or ex.det_map)
        if isinstance(avoid, (list, tuple)):
            avoid = [k for k in (resolve_label(det_map, a) for a in avoid) if k]
        elif not isinstance(avoid, str) or avoid.lower() != 'all':
            avoid = 'all'
        tgt = resolve_label(det_map, label)
        holding = bool(getattr(ex, 'holding', False))
        held = resolve_label(det_map, getattr(ex, 'last_pick_label', None)) if holding else None
        spheres = []
        for key, pos in ((tgt, target), (held, ex._ee() if held else None)):
            if key is not None and not b.has_label(key):
                d = det_map.get(key)
                c = getattr(d, 'position_3d', None) if key == tgt else pos
                if c is not None:
                    spheres.append((np.asarray(c, dtype=float), self.cfg.unmasked_target_radius))
        held_r = None
        if held is not None and b.has_label(held):
            held_r = estimate_held_radius(b.object_points(held))
        margin = params.get('margin')
        try:
            margin = None if margin is None else float(margin)
        except (TypeError, ValueError):
            margin = None
        t0 = time.perf_counter()
        amap = b.build(target_labels=[tgt] if tgt else [], held_label=held, avoid=avoid,
                       robot_points=robot_points(ex.model, ex.data), holding=holding, held_radius=held_r,
                       margin=margin, exclude_spheres=spheres)
        build_s = time.perf_counter() - t0
        start = ex._ee()
        res = self.planner.plan(start, np.asarray(target, dtype=float), amap, approach_dist=0.0)
        rec = {'i': self.n, 'step': getattr(ex, '_cur_step', None), 'label': label, 'target_key': tgt,
               'held': held, 'held_radius': None if held_r is None or not np.isfinite(held_r) else round(held_r, 4),
               'avoid': avoid, 'margin': margin, 'start': np.round(start, 4).tolist(),
               'target': np.round(np.asarray(target, float), 4).tolist(), 'build_s': round(build_s, 3),
               'start_clearance': None if not np.isfinite(amap.clearance(start)) else round(float(amap.clearance(start)), 4),
               **res.log(), 'map': amap.summary()}
        ex.trial_meta.setdefault('avoidance', []).append(rec)
        if self.log_dir is not None:
            self._save(amap, res, start, rec)
        self.n += 1
        return res

    def _save(self, amap, res, start, rec) -> None:
        try:
            from spark_bench.libero_pro.avoidance.viz import plot_avoidance, save_node_log
            tm = self.ex.trial_meta
            tag = f"trial{tm.get('trial', 'x')}_{id(self) % 10000:04d}_move{self.n}"
            save_node_log(str(self.log_dir / f'{tag}.npz'), amap, res, record=rec)
            plot_avoidance(amap, res.waypoints if res.path_found else None, start=start, goal=res.goal,
                           out=str(self.log_dir / f'{tag}.png'),
                           title=f"{rec['label']}: {res.reason or 'path found'} ({res.plan_time_s:.2f}s)")
        except Exception as e:  # noqa: BLE001 - logging only
            rec['log_error'] = repr(e)[:120]
