"""RGB-D placement of a blue cream-cheese carton onto a slatted wooden rack."""
from __future__ import annotations

import cv2
import numpy as np

from spark_bench.libero_pro.avoidance.map_builder import backproject_depth, table_height
from spark_bench.libero_pro.executor import LiberoExecutor
from spark_bench.libero_pro.perception.detect import _render_depth, get_camera_params


def _largest_color_region(mask: np.ndarray) -> np.ndarray:
    """Connect nearby fragments of a textured surface, then keep its original samples."""
    kernel = max(3, 2 * round(mask.shape[0] / 300) + 1)
    joined = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))
    count, labels, areas, _ = cv2.connectedComponentsWithStats(joined)
    if count < 2:
        raise ValueError("No matching color region")
    return mask & (labels == 1 + areas[1:, cv2.CC_STAT_AREA].argmax())


def _upper_shelf(points: np.ndarray) -> np.ndarray:
    """Fit the upper visible wood plane and aim for its middle, away from the edges."""
    # Two parallel slatted planes are visible. Their middle heights and footprint overlap.
    # Fit the upper plane using its highest half, then recover its full footprint.
    top = points[points[:, 2] >= np.median(points[:, 2])]
    design = np.column_stack((top[:, :2], np.ones(len(top))))
    plane = np.linalg.lstsq(design, top[:, 2], rcond=None)[0]
    for _ in range(4):
        errors = np.abs(design @ plane - top[:, 2])
        inliers = errors <= max(0.004, np.percentile(errors, 70))
        plane = np.linalg.lstsq(design[inliers], top[inliers, 2], rcond=None)[0]
    on_plane = np.abs(points[:, :2] @ plane[:2] + plane[2] - points[:, 2]) < 0.008
    surface = points[on_plane]
    if len(surface) < 30:
        raise ValueError("Could not identify a slatted support plane")
    low, high = np.percentile(surface[:, :2], [5, 95], axis=0)
    center = (low + high) / 2
    return np.r_[center, center @ plane[:2] + plane[2]]


def run(env, observation: dict, cfg, instruction: str, trial_meta: dict) -> None:
    """Find the carton and support in the initial RGB-D image and execute one pick-place."""
    rgb = observation['agentview_image'][::-1].copy()
    camera = get_camera_params(env, 'agentview')
    depth = _render_depth(env, observation['agentview_depth'])
    points, ids = backproject_depth(depth, camera.pos, camera.mat, camera.fovy)
    table = table_height(points)
    xyz = np.full((rgb.shape[0] * rgb.shape[1], 3), np.nan)
    xyz[ids] = points
    xyz = xyz.reshape(*rgb.shape[:2], 3)
    above = xyz[..., 2] - table
    hue, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    blue = (hue > 95) & (hue < 144) & (saturation > 40) & (value > 40)
    carton = xyz[_largest_color_region(blue & (above > 0.003) & (above < 0.10))]
    if len(carton) < 12:
        raise ValueError("Could not locate the blue carton on the table")
    wood = (hue > 6) & (hue < 25) & (saturation > 54) & (saturation < 185) & (value > 43)
    rack = xyz[_largest_color_region(wood & (above > 0.045) & (above < 0.50))]
    if len(rack) < 50:
        raise ValueError("Could not locate the elevated wooden rack")
    grasp = np.median(carton, axis=0)
    grasp[2] = table + 0.48 * (np.percentile(carton[:, 2], 90) - table)
    shelf = _upper_shelf(rack)
    release = shelf + [0., 0., grasp[2] - table + 0.010]
    carry_z = max(np.percentile(rack[:, 2], 99) + 0.115, grasp[2] + 0.18)
    ex = LiberoExecutor(env, cfg, {})
    moves = []
    def move(point, opened):
        moves.append(float(ex._move_to(np.asarray(point), opened, steps=180)))

    move(grasp + [0., 0., 0.09], True)
    move(grasp, True)
    ex._gripper_hold(False, steps=60)
    move([grasp[0], grasp[1], carry_z], False)
    move([shelf[0], shelf[1], carry_z], False)
    move(release, False)
    ex._gripper_hold(False, steps=16)
    ex._gripper_hold(True, steps=35)
    move(release + [0., 0., 0.08], True)
    trial_meta['rack_policy'] = dict(grasp=grasp.tolist(), support=shelf.tolist(), release=release.tolist(),
                                    move_errors_m=moves, carton_pixels=len(carton), wood_pixels=len(rack))
