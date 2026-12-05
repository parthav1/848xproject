"""
Shared helpers used by multiple primitive handlers.

* ``fuzzy_get_det`` - exact / substring / word-overlap label match.
* ``approach_descend`` - three-stage descend (high -> mid -> at) used by
  bowl- and plate-rim picks.
* ``nudge_toward_base`` - small Cartesian shift toward the robot base
  when a grasp residual is too large.
* ``scene_front_axis`` - the scene's 'front' direction from the robot base.
* ``mask_points_3d`` - backprojected world points of a detection's mask.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from spark_bench.libero_pro.motion import MOTION_FIX, blocked_above


__all__ = [
    'fuzzy_get_det',
    'approach_descend',
    'nudge_toward_base',
    'scene_front_axis',
    'mask_points_3d',
    'observe_label_xy',
    'vlm_relation_reached',
]


def fuzzy_get_det(det_map: dict, label: str):
    """
    Return ``det_map[label]`` with substring / word-overlap fallback.
    """
    if not label:
        return None
    det = det_map.get(label)
    if det is not None and getattr(det, 'position_3d', None) is not None:
        return det
    label_lower = label.lower()
    label_words = set(label_lower.split())
    best_score, best_det = 0, None
    for dkey, dval in det_map.items():
        if getattr(dval, 'position_3d', None) is None:
            continue
        dkey_lower = dkey.lower()
        if label_lower in dkey_lower or dkey_lower in label_lower:
            return dval
        dkey_words = set(dkey_lower.split())
        overlap = len(label_words & dkey_words)
        if overlap > best_score:
            best_score = overlap
            best_det = dval
    return best_det


def transit(executor, target, gripper_open, steps: int = 200, *, label=None, monitored: bool = False, **kw):
    """Free-space move to a pick / place hover point: ``executor._transit`` (planned under cfg.avoidance), or the
    original straight move for executors without it (test doubles, other executors)."""
    if hasattr(executor, '_transit'):
        return executor._transit(target, gripper_open, steps=steps, label=label, monitored=monitored, **kw)
    if monitored:
        return executor._move_to_monitored(label or '', target, gripper_open, steps=steps)
    return executor._move_to(target, gripper_open, steps=steps, **kw)


def approach_descend(executor, target: np.ndarray, *,
                      hi: float = 0.10, mid: float = 0.02,
                      high_steps: int = 100, mid_steps: int = 100,
                      final_steps: int = 150) -> None:
    """
    Three-stage descend: high above -> just above -> at target.

    Used for bowl/plate rim approaches where a vertical drop catches the
    rim instead of the body.
    """
    high = target.copy()
    high[2] += hi
    just = target.copy()
    just[2] += mid
    for i, (waypoint, steps) in enumerate(((high, high_steps), (just, mid_steps), (target, final_steps))):
        if i == 0:   # cfg.avoidance: planned move to the high hover point
            transit(executor, waypoint, True, steps=steps, label=getattr(executor, 'last_pick_label', None))
        else:
            executor._move_to(waypoint, True, steps=steps)
        if MOTION_FIX and blocked_above(executor._ee(), waypoint):
            return   # blocked descent: the caller's reach check sees the short hand


def fail_pick(executor, reason: str, **kw) -> None:
    """SPARK_MOTION_FIX: the pick did not happen (``not_reached`` / ``empty_close``). The leaf that called this
    fails (conditions._leaf, executor.run), so nothing is lifted, carried or released with an empty hand."""
    executor.pick_failed = reason
    executor.holding = False
    pos = getattr(executor, 'last_pick_det_pos', None)
    if pos is not None:   # the retry stays on this instance (binding.keep_pick_binding)
        executor.trial_meta['pick_anchor'] = [round(float(x), 4) for x in pos]
    executor.trial_meta.setdefault('grasp_outcomes', []).append(
        {'outcome': reason, 'label': executor.last_pick_label, 'is_retry': False, 'motion_fix': True, **kw})


def nudge_toward_base(executor, target: np.ndarray, mag: float = 0.025) -> np.ndarray:
    """
    Shift the target a few cm toward the robot base and re-attempt move. Returns the shifted target.
    """
    robot_base_xy = np.array([-0.6, 0.0])
    to_base = robot_base_xy - target[:2]
    to_base /= (np.linalg.norm(to_base) + 1e-8)
    nudged = target.copy()
    nudged[:2] += to_base * mag
    executor._move_to(nudged, True, steps=150)
    return nudged


def scene_front_axis(executor) -> np.ndarray:
    """
    Unit XY direction of the scene's 'front': from the robot base toward the table centre, snapped to
    the dominant world axis. From the robot's own base pose; no scene model read, no task knowledge.
    """
    base = None
    if getattr(executor, 'robot_base_world', None) is not None:
        base = np.asarray(executor.robot_base_world, dtype=float)[:2]
    if base is None:
        base = np.array([-0.6, 0.0])
    v = -base
    if abs(v[0]) >= abs(v[1]):
        return np.array([np.sign(v[0]) or 1.0, 0.0])
    return np.array([0.0, np.sign(v[1]) or 1.0])


def mask_points_3d(executor, det) -> Optional[np.ndarray]:
    """
    Backproject a detection's mask into world points (same path as ``keypoint._do_pick``). None when
    mask, depth or SAM3 is absent, or the mask has 20 points or fewer.
    """
    mask = getattr(det, 'mask', None)
    if executor.sam3 is None or executor.depth is None or mask is None:
        return None
    try:
        pts = executor.sam3._backproject_mask(
            mask, executor.depth, executor.cam_pos, executor.cam_mat,
            executor.cam_fovy, executor.cam_w, executor.cam_h)
        if pts is not None and len(pts) > 20:
            return np.asarray(pts)
    except Exception:
        pass
    return None


def observe_label_xy(executor, label, ref_xy, top_band=None, max_dist=0.12) -> Optional[np.ndarray]:
    """xy centroid of the object `label` from a FRESH agentview detection (fresh depth, fixed camera): the mask of
    the picked label nearest ref_xy (several instances of a label can exist). Perception only. None when the
    label is not re-detected or its mask has <= 20 points."""
    from spark_bench.libero_pro.perception import redetect_agentview
    fresh = redetect_agentview(executor.env, executor.sam3, executor.prompts_for_refresh, executor.cfg,
                               all_instances=True)
    if fresh is None:
        return None
    key = label.lower()
    best = None
    for d in fresh.dets:
        if d.label.lower() != key or getattr(d, 'mask', None) is None:
            continue
        pts = executor.sam3._backproject_mask(d.mask, fresh.depth, executor.cam_pos, executor.cam_mat,
                                              executor.cam_fovy, executor.cam_w, executor.cam_h)
        if pts is None or len(pts) <= 20:
            continue
        if top_band is not None:   # top face only: the visible side faces bias the centroid toward the camera
            pts = pts[pts[:, 2] > pts[:, 2].max() - top_band]
        c = np.array([float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))])
        if np.linalg.norm(c - ref_xy) > max_dist:   # a look-alike latch (burner plate, another bowl), not the object
            continue
        if best is None or np.linalg.norm(c - ref_xy) < np.linalg.norm(best - ref_xy):
            best = c
    return best


_PRED_VLM = None


def vlm_relation_reached(executor, instruction: str, label: str, with_reason: bool = False, save_to=None):
    """Language-conditioned relation predicate from the local VLM (no geometry, no per-relation offsets): one
    agentview frame (rendered after a zero-action step) and the task instruction. Returns 'REACHED', 'NOT_YET' or
    'PAST' (the pushed object is already beyond the requested relation). Perception only."""
    global _PRED_VLM
    import json
    import re
    from PIL import Image
    from spark_core.llm import LLMClient
    from spark_bench.libero_pro.perception.detect import _flip_render
    if _PRED_VLM is None:
        _PRED_VLM = LLMClient(llm_backend='openai', temperature=0.0)
    obs, _, _, _ = executor.env.step(np.zeros(7))
    img = Image.fromarray(_flip_render(obs['agentview_image']))
    if save_to is not None:
        img.save(save_to)
    prompt = (f'A robot is pushing the "{label}" across a table. Task instruction: "{instruction}".\n'
              'The image is the current third-person camera view. Decide whether the pushed object is ALREADY in the '
              'spatial relation requested by the instruction (REACHED), has NOT YET got there and should be pushed '
              'further (NOT_YET), or has gone PAST the requested relation (PAST).\n'
              'Return strict JSON: {"status": "REACHED"|"NOT_YET"|"PAST", "reason": "short"}')
    raw = _PRED_VLM.generate([prompt, img], tag='push_predicate', temperature=0.0, json_only=True)
    m = re.search(r'\{.*\}', raw or '', flags=re.DOTALL)
    status = json.loads(m.group(0))['status'].strip().upper()
    assert status in ('REACHED', 'NOT_YET', 'PAST'), raw
    return (status, str(json.loads(m.group(0)).get('reason', ''))[:200]) if with_reason else status
