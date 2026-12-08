"""Camera-guided upright bottle transfer into a bowl for the tabletop benchmark."""
from __future__ import annotations

import numpy as np

from spark_bench.libero_pro.avoidance.map_builder import backproject_depth, table_height
from spark_bench.libero_pro.executor import LiberoExecutor
from spark_bench.libero_pro.perception.detect import _render_depth, get_camera_params


def _cloud(env, name: str) -> tuple[np.ndarray, np.ndarray]:
    raw, depth = env.sim.render(width=640, height=480, camera_name=name, depth=True)
    camera = get_camera_params(env, name)
    xyz, indices = backproject_depth(_render_depth(env, depth), camera.pos, camera.mat, camera.fovy)
    rgb = np.ascontiguousarray(raw[::-1]).reshape(-1, 3)[indices]
    return xyz, rgb


def _landmarks(views: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, np.ndarray, np.ndarray]:
    """Find the bottle neck and fit the yellow-toned bowl rim in RGB-D."""
    table = table_height(views[0][0])
    xyz = np.concatenate([view[0] for view in views])
    color = np.concatenate([view[1] for view in views])
    red, green, blue = color.astype(int).T
    height = xyz[:, 2] - table
    bottle = (green > red + 1) & (green > blue + 1) & (green < 24) & (height > .09) & (height < .22)
    if bottle.sum() < 15:
        raise ValueError('Green bottle neck was not visible')
    neck = np.median(xyz[bottle], axis=0)
    nearby = np.linalg.norm(xyz[:, :2] - neck[:2], axis=1) < .026
    # A cork must adjoin the top of the green glass. This rejects a similarly
    # colored surface of the hand above the bottle in an overlapping view.
    neck_top = np.percentile(xyz[bottle, 2], 98)
    cork = nearby & (red > green + 9) & (green > blue + 10)
    cork &= (xyz[:, 2] >= neck_top - .014) & (xyz[:, 2] <= neck_top + .026)
    if cork.sum() < 10:
        raise ValueError('Bottle cap was not visible')
    top = np.percentile(xyz[cork, 2], 95)
    cap = xyz[cork & (xyz[:, 2] >= top - .003), :2].mean(axis=0)

    # The circular rim has a narrow yellow edge; fit its world-plane circle
    # across both views rather than using the centroid of one visible arc.
    rim = (abs(red - green) <= 9) & (np.minimum(red, green) > blue + 22)
    points = xyz[rim & (height > .021) & (height < .08), :2]
    if len(points) < 24:
        raise ValueError('Bowl rim was not visible')
    rng = np.random.default_rng(931)
    best = None
    best_count = 0
    for _ in range(160):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        diff = np.stack([b - a, c - a])
        if abs(np.linalg.det(diff)) < .0002:
            continue
        center = a + np.linalg.solve(2 * diff, np.sum(diff * diff, axis=1))
        radius = np.linalg.norm(a - center)
        if not .030 < radius < .090:
            continue
        keep = abs(np.linalg.norm(points - center, axis=1) - radius) < .0025
        if keep.sum() > best_count:
            best, best_count = keep, int(keep.sum())
    if best is None or best_count < 20:
        raise ValueError('No sufficiently supported circular rim')
    points = points[best]
    design = np.c_[2 * points, np.ones(len(points))]
    coef = np.linalg.lstsq(design, np.sum(points**2, axis=1), rcond=None)[0]
    return table, np.r_[cap, top], coef[:2]


def run(env, observation, cfg, instruction: str, trial_meta: dict) -> None:
    """Grasp the upright bottle at the neck, lift, and lower it into the observed rim."""
    if 'bottle' not in instruction.lower() or 'bowl' not in instruction.lower():
        raise ValueError('Expected a bottle-to-bowl instruction')
    ex = LiberoExecutor(env, cfg, {})
    table, cap, center = _landmarks([_cloud(env, 'agentview'), _cloud(env, 'robot0_eye_in_hand')])
    grip_z = cap[2] - .027
    trial_meta.update(estimated_cap=cap.tolist(), estimated_bowl_xy=center.tolist(), table_z=table)
    events = []

    def move(xy: np.ndarray, z: float, opened: bool) -> None:
        target = np.r_[xy, z]
        err = ex._move_to(target, opened, steps=150)
        events.append([*target.tolist(), float(err)])

    cap_xy = cap[:2]
    move(cap_xy, cap[2] + .075, True)
    move(cap_xy, grip_z, True)
    ex._gripper_hold(False, steps=55)
    move(cap_xy, grip_z + .115, False)
    move(center, grip_z + .115, False)
    move(center, grip_z + .029, False)
    move(center, grip_z + .009, False)
    ex._gripper_hold(True, steps=40)
    move(center, grip_z + .12, True)
    trial_meta['motions'] = events
