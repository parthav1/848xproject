"""Update the live placement waypoint from a destination observed across an interruption."""
from __future__ import annotations

from copy import copy
from typing import Callable

import cv2
import numpy as np

from spark_bench.libero_pro.perception.detect import _render_depth, get_camera_params
from spark_bench.libero_pro.primitives._common import fuzzy_get_det


def reference_pixel(mask: np.ndarray, depth: np.ndarray) -> tuple[int, int] | None:
    """Pick a visible landmark far from a mask boundary with valid depth."""
    valid = mask & np.isfinite(depth) & (depth > .01) & (depth < 10.)
    if valid.sum() < 20:
        return None
    distance = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(distance), distance.shape)
    return int(x), int(y)


def _appearance(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    return np.dstack((lab, np.minimum(cv2.magnitude(sx, sy), 1.)))


def track_pixel(before: np.ndarray, after: np.ndarray, mask: np.ndarray,
                pixel: tuple[int, int]) -> tuple[tuple[float, float] | None, dict]:
    """Find the original masked appearance at multiple scales in the full paused camera view."""
    y, x = np.nonzero(mask)
    if len(x) < 20:
        return None, {'reason': 'insufficient masked pixels'}
    l, t, w, h = cv2.boundingRect(np.column_stack((x, y)).astype(np.int32))
    src = _appearance(before)[t:t+h, l:l+w]
    dest = _appearance(after)
    crop = mask[t:t+h, l:l+w].astype(np.uint8)
    maps = []
    for scale in (.85, .925, 1., 1.075, 1.15):
        width, height = max(1, round(w*scale)), max(1, round(h*scale))
        if width > after.shape[1] or height > after.shape[0]:
            continue
        obj = cv2.resize(src, (width, height))
        support = cv2.resize(crop, (width, height), interpolation=cv2.INTER_NEAREST)
        scores = cv2.matchTemplate(dest, obj, cv2.TM_SQDIFF, mask=support)
        scores /= max(1, np.count_nonzero(support) * src.shape[2])
        local = np.array([(pixel[0]-l+.5)*width/w-.5, (pixel[1]-t+.5)*height/h-.5])
        score, _, corner, _ = cv2.minMaxLoc(scores)
        maps.append((max(0., score), np.asarray(corner) + local, scores, local, scale))
    if not maps:
        return None, {'reason': 'empty template search'}
    best, point, _, _, scale = min(maps, key=lambda item: item[0])
    runner_up = float('inf')
    # Suppress nearby translations of the same instance when testing uniqueness.
    radius = max(3, .45 * min(w, h))
    for _, _, scores, local, _ in maps:
        yy, xx = np.ogrid[:scores.shape[0], :scores.shape[1]]
        alternatives = (xx + local[0] - point[0])**2 + (yy + local[1] - point[1])**2 > radius**2
        if alternatives.any():
            runner_up = min(runner_up, float(np.min(scores[alternatives])))
    rms = np.sqrt(best)
    alt_rms = np.sqrt(max(0., runner_up))
    details = dict(rms=float(rms), runner_up_rms=float(alt_rms) if np.isfinite(alt_rms) else None,
                   scale=float(scale), reference_pixels=int(len(x)))
    if rms > .18 or alt_rms - rms < .005:
        return None, {**details, 'reason': 'weak or ambiguous template'}
    return (float(point[0]), float(point[1])), details


def horizontal_shift(before_pixel, after_pixel, depth, camera) -> np.ndarray | None:
    """Intersect the new camera ray with the old landmark's measured horizontal plane."""
    h, w = depth.shape
    f = h / (2*np.tan(np.deg2rad(camera.fovy)/2))
    def ray(p):
        return np.asarray(camera.mat) @ np.array([(p[0]-w/2)/f, -(p[1]-h/2)/f, -1.])
    if not np.all(np.isfinite(after_pixel)) or not (0 <= after_pixel[0] < w and 0 <= after_pixel[1] < h):
        return None
    old_ray, new_ray = ray(before_pixel), ray(after_pixel)
    if abs(new_ray[2]) < 1e-6:
        return None
    distance = float(depth[before_pixel[1], before_pixel[0]])
    next_distance = distance * old_ray[2] / new_ray[2]
    shift = new_ray * next_distance - old_ray * distance
    if next_distance <= 0 or not np.all(np.isfinite(shift)) or np.linalg.norm(shift[:2]) > .30:
        return None
    return np.r_[shift[:2], 0.]


def _camera(executor):
    cfg = executor.cfg
    rgb, depth = executor.env.sim.render(width=cfg.cam_width, height=cfg.cam_height,
                                          camera_name='agentview', depth=True)
    return np.ascontiguousarray(rgb[::-1]), _render_depth(executor.env, depth)


def interrupt_destination(executor, label: str, target: np.ndarray, *, arm: str,
                          perturb: Callable[[], None], record: dict, frontier: Callable | None = None) -> np.ndarray:
    """Run the benchmark interruption, then return a correction in the original controller's world frame."""
    if arm not in {'stale', 'native', 'track', 'frontier'}:
        raise ValueError(f'Unknown moving-destination arm {arm}')
    if record.get('interrupted'):
        return target
    record.update(interrupted=True, arm=arm, destination_label=label,
                  held_label=executor.last_pick_label, nominal_target_m=target.tolist())
    before, depth = _camera(executor)
    camera = get_camera_params(executor.env)
    det = fuzzy_get_det(executor.det_map, label)
    raw_mask = getattr(det, 'mask', None)
    mask = np.asarray(raw_mask, dtype=bool) if raw_mask is not None else None
    perturb()
    after, _ = _camera(executor)
    if arm == 'native':
        # Keep initial perception/pick identical and avoid mutating the runner's cfg across trials.
        # Its existing monitored transport handles refresh, rebind, abort and final waypoint updates.
        executor.cfg = copy(executor.cfg)
        executor.cfg.scene_diff = True
    if arm in {'stale', 'native'}:
        return target
    if mask is None or mask.shape != depth.shape:
        record['abstained'] = 'no bound external-camera mask'
        return target
    pixel = reference_pixel(mask, depth)
    if pixel is None:
        record['abstained'] = 'no valid reference pixel'
        return target
    record['before_pixel'] = list(pixel)
    if arm == 'track':
        new_pixel, diagnostics = track_pixel(before, after, mask, pixel)
        record['tracker'] = diagnostics
    else:
        if frontier is None:
            raise ValueError('The frontier arm requires an image replanner')
        new_pixel = frontier(before, after, mask, executor.instruction, label, before_pixel=pixel)
    shift = horizontal_shift(pixel, new_pixel, depth, camera) if new_pixel is not None else None
    if shift is None:
        record['abstained'] = 'no reliable destination translation'
        return target
    record.update(after_pixel=list(new_pixel), estimated_delta_m=shift.tolist())
    executor.last_place_target = executor.last_place_target + shift
    return target + shift
