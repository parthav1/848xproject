"""Whole-arm candidate trajectories scored on a caller-supplied VoxPoser cost map."""
from contextlib import contextmanager
import numpy as np

JOINT_STEP = 0.025


@contextmanager
def planning_state(arm):
    """Restore joint positions after planning probes without advancing physics."""
    observed = arm.get_joint_positions()
    try:
        yield
    finally:
        arm.set_joint_positions(observed)


def dense(path, bound=JOINT_STEP):
    out = [path[0]]
    for q0, q1 in zip(path, path[1:]):
        count = max(1, int(np.ceil(np.max(np.abs(q1 - q0)) / bound)))
        out.extend(np.linspace(q0, q1, count + 1)[1:])
    return np.asarray(out)


def map_to_joints(arm, path, quaternion):
    """Follow a midpoint from the value-map route and its final target via IK."""
    points = [arm.get_joint_positions()]
    with planning_state(arm):
        for waypoint in (path[len(path)//2], path[-1]):
            segment = arm.get_linear_path(waypoint, quaternion=quaternion,
                                          steps=28, ignore_collisions=True)
            points.extend(segment._path_points.reshape(-1, 7))
            arm.set_joint_positions(points[-1])
    return dense(np.asarray(points))


def select_candidate(arm, ref, costs, to_voxel, seed, obstacle=None):
    """Return the lowest-scoring feasible joint trajectory and selection statistics.

    Probe the Panda collision collection against the full scene, restoring
    the observed state before any trajectory is executed.
    """
    _, intervals = arm.get_joint_intervals()
    lo = np.array(intervals)[:,0]
    hi = lo + np.array(intervals)[:,1]
    rng = np.random.default_rng(seed + 112)
    offsets = [np.zeros(7)]
    for mag in (.40, .85):
        for axis in (1, 3, 2, 0, 5, 4):
            offsets.extend(s * mag * np.eye(7)[axis] for s in (-1, 1))
    for _ in range(42):
        offsets.append(rng.uniform(-.8, .8, 7))
    best, best_cost = None, float("inf")
    envelope = np.sin(np.linspace(0, np.pi, len(ref)))[:,None]
    viable = 0
    with planning_state(arm):
        for offset in offsets:
            path = dense(ref + envelope * offset)
            if np.any((path < lo - .001) | (path > hi + .001)):
                continue
            tips = []
            for q in path:
                arm.set_joint_positions(q)
                if arm.check_arm_collision() or (obstacle is not None and arm.check_arm_collision(obstacle)):
                    break
                tips.append(arm.get_tip().get_position())
            else:
                viable += 1
                sampled_cost = costs[tuple(to_voxel(np.asarray(tips)).T)].mean()
                motion = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
                score = sampled_cost + .07 * motion
                if score < best_cost:
                    best, best_cost = path, score
    return best, dict(candidates=len(offsets), viable=viable, cost=float(best_cost) if best is not None else None)

