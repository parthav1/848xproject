"""Locate the dark stove control on its light housing using calibrated RGB-D."""
from __future__ import annotations

import cv2
import numpy as np

from spark_bench.libero_pro.avoidance.map_builder import backproject_depth
from spark_bench.libero_pro.executor import LiberoExecutor
from spark_bench.libero_pro.perception.detect import _render_depth, get_camera_params
from spark_bench.libero_pro.primitives.knob import _KNOB_OFF_SPIN, _fin_off_angle, _spin_knob


def _parts(mask: np.ndarray, min_pixels: int) -> list[np.ndarray]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return [labels == i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= min_pixels]


def detect_fin(rgb: np.ndarray, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the fin center and long axis from near-planar housing and raised handle pixels."""
    colors = rgb.astype(np.int16)
    white = (colors.min(axis=2) > 160) & (np.ptp(colors, axis=2) < 25)
    dark = colors.max(axis=2) < 70
    scores = []
    for surface in _parts(white, 300):
        plane = xyz[surface]
        center = np.nanmedian(plane, axis=0)
        if np.nanpercentile(plane[:, 2], 90) - np.nanpercentile(plane[:, 2], 10) > 0.004:
            continue
        span = np.nanpercentile(plane[:, :2], 97, axis=0) - np.nanpercentile(plane[:, :2], 3, axis=0)
        if np.min(span) < 0.10 or np.max(span) > 0.35:
            continue
        distance = np.linalg.norm(xyz[:, :, :2] - center[:2], axis=2)
        height = xyz[:, :, 2] - center[2]
        region = dark & (distance < 0.24) & (height > 0.015) & (height < 0.065)
        for mask in _parts(region, 22):
            part = xyz[mask]
            top = np.percentile(part[:, 2], 98)
            cap = part[part[:, 2] > top - 0.003]
            if len(cap) < 12:
                continue
            xy = cap[:, :2]
            _, axes = np.linalg.eigh(np.cov(xy.T))
            projected = xy @ axes
            lo, hi = np.percentile(projected, [2, 98], axis=0)
            width, length = hi - lo
            if 0.007 < width < 0.045 and 0.033 < length < 0.105 and length > 1.6 * width:
                center_xy = axes @ ((lo + hi) / 2)
                scores.append((len(cap), np.r_[center_xy, top], axes[:, 1]))
    if not scores:
        return None
    _, center, axis = max(scores, key=lambda candidate: candidate[0])
    return center, axis


def _observe(env) -> tuple[np.ndarray, np.ndarray] | None:
    camera = get_camera_params(env, 'agentview')
    image, depth = env.sim.render(width=640, height=480, camera_name='agentview', depth=True)
    xyz, indices = backproject_depth(_render_depth(env, depth), camera.pos, camera.mat, camera.fovy)
    cloud = np.full((image.shape[0] * image.shape[1], 3), np.nan)
    cloud[indices] = xyz
    return detect_fin(image[::-1], cloud.reshape(*image.shape[:2], 3))


def run(env, observation, cfg, instruction: str, trial_meta: dict) -> None:
    """Turn the detected stove knob off with SPARK's existing grasp and turn."""
    if 'stove' not in instruction.lower() or 'off' not in instruction.lower():
        raise ValueError(f'Unexpected instruction for stove control: {instruction}')
    executor = LiberoExecutor(env, cfg, {}, instruction=instruction)
    fin = _observe(env)
    trial_meta['stove_fin_visible'] = fin is not None
    if fin is None:
        return
    center, axis = fin
    trial_meta['visual_fin_m'] = center.tolist()
    trial_meta['visual_axis'] = axis.tolist()
    # SPARK's calibrated front-back fin orientation corresponds to the mechanical
    # off stop. Allow wrist slip, but avoid a full turn against an almost aligned fin.
    angle = _fin_off_angle(executor, axis)
    spin = float(np.clip(angle + 0.25, 0.5, _KNOB_OFF_SPIN))
    trial_meta['observed_off_angle_rad'] = angle
    trial_meta['commanded_clockwise_rad'] = spin
    _spin_knob(executor, center, axis, -1., spin=spin)
