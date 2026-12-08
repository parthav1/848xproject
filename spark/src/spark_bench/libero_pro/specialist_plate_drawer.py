"""Transfer a red-rimmed plate to a dark wooden drawer's top using RGB-D."""
from __future__ import annotations

import cv2
import numpy as np

from spark_bench.libero_pro.avoidance.map_builder import backproject_depth, table_height
from spark_bench.libero_pro.executor import LiberoExecutor
from spark_bench.libero_pro.perception.detect import _render_depth, get_camera_params


def _view(env) -> tuple[np.ndarray, ...]:
    name = 'agentview'
    raw, depth = env.sim.render(width=640, height=480, camera_name=name, depth=True)
    cam = get_camera_params(env, name)
    points, idx = backproject_depth(_render_depth(env, depth), cam.pos, cam.mat, cam.fovy)
    rgb = raw[::-1].reshape(-1, 3)[idx].astype(float)
    r, g, b = rgb.T
    return points, idx, r, g, b


def _landmarks(env) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    points, idx, r, g, b = _view(env)
    table = table_height(points)
    h = points[:, 2] - table
    # Fit to the red rings on the broad white plate near the tabletop.
    red = (r > g * 1.38) & (g < b + 20) & (r > b * 1.35) & (r > 80)
    red &= (h > -.006) & (h < .032)
    mask = np.zeros(480 * 640, dtype=np.uint8)
    mask[idx[red]] = 1
    mask = cv2.dilate(mask.reshape(480, 640), np.ones((3, 3), dtype=np.uint8))
    total, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if total < 2:
        raise ValueError('Plate rim unavailable')
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    plate = points[red & (labels.ravel()[idx] == label)]
    if len(plate) < 40:
        raise ValueError('Insufficient plate rim')
    rim_min, rim_max = np.percentile(plate[:, :2], [1, 99], axis=0)
    center = (rim_min + rim_max) / 2
    diameter = rim_max - rim_min
    if min(diameter) < .07:
        raise ValueError('Red rim too small to be a plate')

    # Wide flat dark-brown surfaces have a strong height mode. Drawer fronts
    # span many different heights; the cabinet top concentrates on one plane.
    wood = (r < 70) & (r > g + 2) & (g > b + 1) & (r < 1.5 * g)
    wood &= (h > .08) & (h < .45)
    candidates = points[wood]
    if len(candidates) < 80:
        raise ValueError('No wooden cabinet surface')
    top_z = table_height(candidates)
    face = candidates[np.abs(candidates[:, 2] - top_z) < .003]
    lower, upper = np.percentile(face[:, :2], [3, 97], axis=0)
    if np.min(upper - lower) < .085:
        raise ValueError('Cabinet top too small')
    return table, center, diameter, np.r_[(lower + upper) / 2, top_z]


def run(env, observation, cfg, instruction: str, trial_meta: dict) -> None:
    """Retry rim pinches until camera evidence supports transporting the plate."""
    if 'plate' not in instruction.lower() or 'drawer' not in instruction.lower():
        raise ValueError('Expected plate on drawer')
    ex = LiberoExecutor(env, cfg, {})
    motions = []

    def move(xy: np.ndarray, z: float, opened: bool) -> None:
        target = np.r_[xy, z]
        motions.append([*target.tolist(), ex._move_to(target, opened, steps=150)])

    for shoulder, height in [(0.38, .012), (.32, .012), (-.38, .012), (.38, .006)]:
        table, center, diameter, top = _landmarks(env)
        pinch = center + np.array([0., shoulder * diameter[1]])
        trial_meta.update(table=table, plate_center=center.tolist(), rim_diameter=diameter.tolist(),
                          drawer_top=top.tolist())
        move(pinch, table + .15, True)
        move(pinch, table + .033, True)
        move(pinch, table + height, True)
        ex._gripper_hold(False, steps=100)
        move(pinch, table + .09, False)
        move(pinch, top[2] + .13, False)

        points, _, r, g, b = _view(env)
        red = (r > g * 1.38) & (g < b + 20) & (r > b * 1.35) & (r > 80)
        hand = ex._ee()
        red &= (points[:, 2] > table + .10) & (np.linalg.norm(points - hand, axis=1) < .16)
        carried = points[red]
        trial_meta.setdefault('visible_raised_rim_points', []).append(len(carried))
        if len(carried) < 35:
            ex._gripper_hold(True, steps=12)
            continue
        bounds = np.percentile(carried, [2, 98], axis=0)
        offset = bounds.mean(axis=0)[:2] - hand[:2]
        dest_xy = top[:2] - offset
        move(dest_xy, top[2] + .13, False)
        move(dest_xy, top[2] + .069, False)
        ex._gripper_hold(True, steps=40)
        move(dest_xy, top[2] + .14, True)
        break

    trial_meta['motions'] = motions
