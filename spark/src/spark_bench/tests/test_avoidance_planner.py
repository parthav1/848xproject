"""PathPlanner on synthetic voxel grids (spec step 3): empty grid, wall with gap, blocked goal, blocked start,
disconnected, soft clearance, greedy local minimum, bounds. CPU only, no simulator."""
import time

import numpy as np
import pytest

from spark_bench.libero_pro.avoidance import AvoidanceConfig, AvoidanceMap, PathPlanner
from spark_bench.libero_pro.avoidance.path_planner import (DISCONNECTED, GOAL_BLOCKED, GOAL_OUTSIDE,
                                                           LOCAL_MINIMUM, START_BLOCKED)

N = 40
VS = 0.01            # 1 cm voxels over a 0.4 m cube at the origin
R_HARD = 0.03


def make_map(occ, r_hard=R_HARD, margin=0.04, sigma=0.02, floor_z=None):
    return AvoidanceMap(occ, origin=np.zeros(3), voxel_size=VS, r_hard=r_hard, margin=margin, sigma=sigma,
                        floor_z=floor_z)


def planner(**kw):
    base = dict(approach_dist=0.05, waypoint_spacing=0.02)
    base.update(kw)
    return PathPlanner(AvoidanceConfig(**base))


def assert_collision_free(amap, res, start):
    """Every voxel the planned part (start -> g_pre) passes through is free; the approach segment is exempt.
    Also checked with dense sampling, independent of the planner's own traversal."""
    pts = np.vstack([start, res.waypoints[:res.approach_index + 1]])
    np.testing.assert_allclose(pts[-1], res.pre_goal)
    for a, b in zip(pts[:-1], pts[1:]):
        assert not np.any(amap.is_blocked(PathPlanner._traversed(amap, a, b))), (a, b)
        s = a + np.linspace(0, 1, 200)[1:-1, None] * (b - a)
        assert np.all(amap.clearance(s) >= amap.r_hard - VS * np.sqrt(3) / 2), (a, b)


def wall(gap=True):
    occ = np.zeros((N, N, N), dtype=bool)
    occ[20, :, :] = True                         # plane x = 0.205
    if gap:
        occ[20, 28:36, 28:36] = False            # 8 cm square hole around y = z = 0.32
    return occ


# ---- empty grid ---------------------------------------------------------------------------------------------------
def test_empty_grid_straight_line():
    amap = make_map(np.zeros((N, N, N), dtype=bool))
    start, goal = np.array([0.05, 0.05, 0.10]), np.array([0.35, 0.30, 0.10])
    res = planner().plan(start, goal, amap)
    assert res.path_found and res.reason is None
    np.testing.assert_allclose(res.waypoints[-1], goal)
    np.testing.assert_allclose(res.pre_goal, goal + [0, 0, 0.05])
    # smoothing collapses the voxel staircase to the straight line start -> g_pre
    straight = np.linalg.norm(res.pre_goal - start) + 0.05
    assert res.length == pytest.approx(straight, rel=1e-6)
    assert np.isinf(res.min_clearance) and res.max_cost == 0.0
    # waypoint spacing respected
    steps = np.linalg.norm(np.diff(np.vstack([start, res.waypoints]), axis=0), axis=1)
    assert steps.max() <= 0.02 + 1e-9


def test_final_approach_is_straight_along_approach_dir():
    amap = make_map(np.zeros((N, N, N), dtype=bool))
    goal = np.array([0.2, 0.2, 0.1])
    res = planner().plan([0.05, 0.05, 0.3], goal, amap, approach_dir=(1, 0, 0), approach_dist=0.06)
    app = res.waypoints[res.approach_index:]
    np.testing.assert_allclose(app[0], goal + [0.06, 0, 0])
    np.testing.assert_allclose(app[:, 1:], np.tile(goal[1:], (len(app), 1)))   # only x changes
    assert np.all(np.diff(app[:, 0]) < 0)


# ---- wall with gap ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('w_avoid', [0.0, 5.0])
def test_wall_with_gap_goes_through_hole(w_avoid):
    amap = make_map(wall(gap=True))
    start, goal = np.array([0.05, 0.10, 0.10]), np.array([0.35, 0.10, 0.10])
    res = planner(w_avoid=w_avoid).plan(start, goal, amap)
    assert res.path_found
    assert_collision_free(amap, res, start)
    full = np.vstack([start, res.waypoints])
    cross = np.flatnonzero(np.diff(np.sign(full[:, 0] - 0.205)))[0]
    p = full[cross] + (full[cross + 1] - full[cross]) * (0.205 - full[cross, 0]) / (full[cross + 1, 0] - full[cross, 0])
    assert 0.28 <= p[1] <= 0.36 and 0.28 <= p[2] <= 0.36       # crossed through the hole
    assert res.min_clearance >= R_HARD - 1e-9


def test_wall_without_gap_is_disconnected():
    res = planner().plan([0.05, 0.1, 0.1], [0.35, 0.1, 0.1], make_map(wall(gap=False)))
    assert not res.path_found and res.reason == DISCONNECTED and len(res.waypoints) == 0


def test_soft_cost_buys_clearance():
    """A pillar beside the straight line: w_avoid > 0 detours to keep more clearance than w_avoid = 0."""
    occ = np.zeros((N, N, N), dtype=bool)
    occ[18:22, 14:18, :] = True                  # pillar just beside the y = 0.20 line
    amap = make_map(occ, margin=0.06)
    start, goal = np.array([0.05, 0.20, 0.15]), np.array([0.35, 0.20, 0.10])
    near = planner(w_avoid=0.0).plan(start, goal, amap)
    far = planner(w_avoid=20.0).plan(start, goal, amap)
    assert near.path_found and far.path_found
    assert far.min_clearance > near.min_clearance
    assert far.max_cost < near.max_cost


# ---- blocked goal --------------------------------------------------------------------------------------------------
def test_blocked_pre_goal_shifts_within_tolerance():
    occ = np.zeros((N, N, N), dtype=bool)
    occ[30, 20, 13] = True                       # obstacle 1 cm beside g_pre: inside r_hard
    amap = make_map(occ, r_hard=0.015)
    goal = np.array([0.315, 0.195, 0.085])       # g_pre = (0.315, 0.195, 0.135) -> voxel (31, 19, 13)
    assert amap.is_blocked(goal + [0, 0, 0.05])
    res = planner(goal_tolerance=0.03).plan([0.05, 0.05, 0.1], goal, amap)
    assert res.path_found
    assert not amap.is_blocked(res.pre_goal)
    assert np.linalg.norm(res.pre_goal - (goal + [0, 0, 0.05])) <= 0.03
    np.testing.assert_allclose(res.waypoints[-1], goal)


def test_goal_deep_in_obstacle_reports_goal_blocked():
    occ = np.zeros((N, N, N), dtype=bool)
    occ[25:38, 15:30, 5:25] = True
    res = planner(goal_tolerance=0.02).plan([0.05, 0.05, 0.1], [0.31, 0.22, 0.10], make_map(occ))
    assert not res.path_found and res.reason == GOAL_BLOCKED


def test_goal_outside_workspace():
    res = planner().plan([0.05, 0.05, 0.1], [0.5, 0.2, 0.1], make_map(np.zeros((N, N, N), dtype=bool)))
    assert not res.path_found and res.reason == GOAL_OUTSIDE


def test_start_above_workspace_is_clamped():
    amap = make_map(np.zeros((N, N, N), dtype=bool))
    start = np.array([0.1, 0.1, 0.55])           # 15 cm above the box: plans from the nearest edge voxel
    res = planner().plan(start, [0.3, 0.3, 0.1], amap)
    assert res.path_found
    assert np.all(amap.in_bounds(res.waypoints[res.approach_index:]))
    assert res.waypoints[:, 2].max() <= 0.55


# ---- blocked start ---------------------------------------------------------------------------------------------
def test_blocked_start_escapes_through_inflated_band():
    """Right after a grasp in clutter: the hand is 2 cm from a neighbour, r_hard is 5 cm. The planner leaves through
    the band (never through occupied voxels), then continues on free space."""
    occ = np.zeros((N, N, N), dtype=bool)
    occ[10:14, 10:30, 0:12] = True               # neighbour block, +x face at x = 0.14, top at z = 0.12
    amap = make_map(occ, r_hard=0.05)
    start = np.array([0.155, 0.2, 0.08])         # voxel 15: 2 voxels from the block
    v0 = tuple(amap.world_to_voxel(start))
    assert amap.blocked[v0] and not occ[v0]
    res = planner(escape_dist=0.05).plan(start, [0.35, 0.2, 0.1], amap)
    assert res.path_found and res.escape_used
    full = np.vstack([start, res.waypoints[:res.approach_index + 1]])
    for a, b in zip(full[:-1], full[1:]):
        v = amap.world_to_voxel(PathPlanner._traversed(amap, a, b))
        assert not np.any(occ[v[:, 0], v[:, 1], v[:, 2]])
    assert res.min_clearance >= 0.05 - 1e-9      # everything after the escape is clear


def test_blocked_start_without_escape_room():
    """Escape radius smaller than one voxel and a band 3 voxels deep: start_blocked."""
    occ = np.zeros((N, N, N), dtype=bool)
    occ[10:14, 10:30, 0:12] = True
    res = planner(escape_dist=0.005).plan([0.155, 0.2, 0.08], [0.35, 0.2, 0.1], make_map(occ, r_hard=0.05))
    assert not res.path_found and res.reason == START_BLOCKED


def test_floor_is_hard():
    amap = make_map(np.zeros((N, N, N), dtype=bool), floor_z=0.05)
    assert amap.is_blocked([0.2, 0.2, 0.03]) and not amap.is_blocked([0.2, 0.2, 0.07])
    res = planner().plan([0.05, 0.05, 0.1], [0.3, 0.3, 0.02], amap)   # g at 2 cm, g_pre at 7 cm: above the floor
    assert res.path_found
    assert np.all(res.waypoints[:res.approach_index + 1, 2] >= 0.05)


# ---- greedy ------------------------------------------------------------------------------------------------------
def cup():
    """A cup open away from the start: greedy descent enters it and stalls; A* goes around."""
    occ = np.zeros((N, N, N), dtype=bool)
    occ[22:24, 8:32, 2:30] = True                # back wall between start and goal
    occ[10:24, 8:10, 2:30] = True                # side walls toward the start
    occ[10:24, 30:32, 2:30] = True
    occ[10:24, 8:32, 2:4] = True                 # bottom
    return occ


def test_greedy_stalls_in_local_minimum_astar_does_not():
    amap = make_map(cup(), r_hard=0.015)
    start, goal = np.array([0.12, 0.20, 0.15]), np.array([0.35, 0.20, 0.10])
    g = planner(planner='greedy').plan(start, goal, amap)
    a = planner(planner='astar').plan(start, goal, amap)
    assert not g.path_found and g.reason == LOCAL_MINIMUM
    assert a.path_found
    assert_collision_free(amap, a, start)


def test_greedy_succeeds_on_empty_grid():
    res = planner(planner='greedy').plan([0.05, 0.05, 0.1], [0.3, 0.3, 0.1], make_map(np.zeros((N, N, N), bool)))
    assert res.path_found


# ---- scale ---------------------------------------------------------------------------------------------------------
def test_full_resolution_100_cubed_runtime():
    """The spec's 100^3 default: a wall with a gap across the whole workspace; report the planning time."""
    n = 100
    occ = np.zeros((n, n, n), dtype=bool)
    occ[50, :, :] = True
    occ[50, 70:85, 70:85] = False
    amap = AvoidanceMap(occ, origin=np.zeros(3), voxel_size=0.004, r_hard=0.02, margin=0.04, sigma=0.02)
    t = time.perf_counter()
    res = PathPlanner(AvoidanceConfig()).plan([0.05, 0.05, 0.05], [0.35, 0.05, 0.05], amap)
    dt = time.perf_counter() - t
    print(f"\n100^3 wall+gap: expanded {res.n_expanded} in {dt:.2f}s")
    assert res.path_found
    assert dt < 60
