"""RGB-D support estimates for rack and bowl placement."""
from typing import Optional

import numpy as np


def support_point(points: np.ndarray, anchor_z: float, label: str) -> Optional[np.ndarray]:
    """Estimate the support aim in world XYZ, or abstain on incomplete geometry."""
    points = points[np.isfinite(points).all(axis=1)]
    # See-through rack slats can put background/floor points in the mask.
    points = points[np.abs(points[:, 2] - anchor_z) < 0.15]
    if len(points) < 50:
        return None

    low, high = np.percentile(points[:, 2], [10, 90])
    if 'rack' in label:
        # Use the lower visible slats of a tilted rack, between the extreme
        # depths. The upper envelope used for normal placement sits uphill.
        if high - low < 0.025:
            return None
        slats = points[(points[:, 2] >= low) & (points[:, 2] <= (low + high) / 2)]
        return np.median(slats, axis=0) if len(slats) >= 20 else None

    if 'bowl' in label:
        rim = points[points[:, 2] >= high - 0.015, :2]
        if len(rim) < 20:
            return None
        origin = rim.mean(axis=0)
        xy = rim - origin
        # Fit a circle to the horizontal rim. A partial arc can imply an
        # implausibly large circle, so require angular coverage and a good fit.
        system = np.column_stack((2 * xy, np.ones(len(xy))))
        solution, _, rank, _ = np.linalg.lstsq(system, np.sum(xy**2, axis=1), rcond=None)
        centre = origin + solution[:2]
        radial = rim - centre
        distances = np.linalg.norm(radial, axis=1)
        radius = np.median(distances)
        if rank < 3 or not 0.025 <= radius <= 0.12:
            return None
        angles = np.sort(np.arctan2(radial[:, 1], radial[:, 0]))
        gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
        if gaps.max() > np.pi or np.percentile(np.abs(distances - radius), 80) > 0.012:
            return None
        interior = points[np.linalg.norm(points[:, :2] - centre, axis=1) < radius / 2]
        interior = interior[interior[:, 2] < high - 0.01]
        if len(interior) >= 15:
            return np.r_[centre, np.median(interior[:, 2])]
    return None


def lower_to_support(executor, target: np.ndarray) -> str:
    """Approach an estimated support height in small, closed-gripper steps."""
    hover = target + [0.0, 0.0, 0.025]
    executor._move_to(hover, False, steps=400)
    if np.linalg.norm(executor._ee() - hover) > 0.012:
        return 'hover_unreached'

    # Probe only the last 3 cm. An EE stall can be support or an obstruction;
    # stop descending in either case and let the normal tree handle release.
    for z in np.linspace(hover[2] - 0.006, target[2] - 0.005, 5):
        before = executor._ee().copy()
        waypoint = np.array([target[0], target[1], z])
        executor._move_to(waypoint, False, steps=40)
        after = executor._ee()
        if np.linalg.norm(after[:2] - target[:2]) > 0.012:
            return 'lateral_error'
        if after[2] - z > 0.004 and before[2] - after[2] < 0.002:
            return 'descent_stalled'
    return 'probe_complete'
