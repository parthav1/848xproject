"""AvoidanceMapBuilder on ray-cast synthetic RGB-D frames (spec step 2): back-projection convention, table removal,
target-mask removal, self-filter, held object, avoid slot, unknown space, cost formula, multi-camera fusion, and an
end-to-end builder + planner run. CPU only; no simulator, no SAM3.

Scene (world frame as in LIBERO: z up): table plane z = 0.90, an obstacle box and a target box on it, seen by an
'agentview' camera in front/above looking back along -x and down, and a 'wrist' camera looking straight down.
"""
import numpy as np
import pytest

from spark_bench.libero_pro.avoidance import (AvoidanceConfig, AvoidanceMapBuilder, CameraFrame, PathPlanner,
                                              backproject_depth, estimate_held_radius)

TABLE_Z = 0.90
H, W, FOVY = 120, 160, 60.0
OBSTACLE = (np.array([-0.05, -0.05, TABLE_Z]), np.array([0.05, 0.05, TABLE_Z + 0.15]))     # 10 x 10 x 15 cm
TARGET = (np.array([0.10, -0.03, TABLE_Z]), np.array([0.16, 0.03, TABLE_Z + 0.06]))        # 6 x 6 x 6 cm
BOUNDS_MIN = np.array([-0.30, -0.30, TABLE_Z])
BOUNDS_MAX = np.array([0.30, 0.30, TABLE_Z + 0.40])


def look_at(pos, target):
    """OpenGL camera rotation (columns: camera x right, y up, z backward, in world coordinates)."""
    f = np.asarray(target, float) - pos
    f /= np.linalg.norm(f)
    up = np.array([0, 0, 1.0]) if abs(f[2]) < 0.99 else np.array([1.0, 0, 0])
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return np.stack([r, u, -f], axis=1)


AGENT_POS = np.array([0.70, 0.0, 1.45])
AGENT_MAT = look_at(AGENT_POS, [0.0, 0.0, TABLE_Z])
WRIST_POS = np.array([0.0, 0.0, 1.40])
WRIST_MAT = look_at(WRIST_POS, [0.0, 0.0, TABLE_Z])


def _ray_box(o, d, lo, hi):
    """Slab test, vectorised over rays: entry parameter t (inf when missed)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        t1 = (lo - o) / d
        t2 = (hi - o) / d
    tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
    hit = (tmax >= tmin) & (tmax > 0)
    return np.where(hit, np.maximum(tmin, 0), np.inf)


def render(pos, mat, boxes: dict, fovy=FOVY, h=H, w=W):
    """Depth image (camera-z distance, the convention SPARK back-projects) and per-box hit masks."""
    f = h / (2 * np.tan(np.deg2rad(fovy) / 2))
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(xs - w / 2) / f, -(ys - h / 2) / f, -np.ones_like(xs, float)], -1) @ mat.T
    # with camera z component -1, the ray parameter equals the depth
    t_tab = np.where(rays[..., 2] < 0, (TABLE_Z - pos[2]) / rays[..., 2], np.inf)
    ts = {name: _ray_box(pos, rays, lo, hi) for name, (lo, hi) in boxes.items()}
    depth = np.minimum.reduce([t_tab] + list(ts.values()))
    masks = {name: np.isfinite(t) & (t <= depth + 1e-9) for name, t in ts.items()}
    depth = np.where(np.isfinite(depth), depth, 0.0)
    return depth, masks


def frames(boxes=None, with_wrist=True, mask_names=None):
    boxes = {'box': OBSTACLE, 'mug': TARGET} if boxes is None else boxes
    out = []
    for name, pos, mat in [('agentview', AGENT_POS, AGENT_MAT)] + ([('wrist', WRIST_POS, WRIST_MAT)] if with_wrist else []):
        d, m = render(pos, mat, boxes)
        if mask_names is not None:
            m = {k: v for k, v in m.items() if k in mask_names}
        out.append(CameraFrame(depth=d, cam_pos=pos, cam_mat=mat, fovy=FOVY, masks=m, name=name))
    return out


def builder(cfg=None, **kw):
    cfg = cfg or AvoidanceConfig(voxel_resolution=(60, 60, 40), mask_dilate_px=1, **kw)
    return AvoidanceMapBuilder(cfg, bounds_min=BOUNDS_MIN, bounds_max=BOUNDS_MAX)


def occupied_in(amap, lo, hi, shrink=0.01):
    """Number of occupied voxels whose centre lies inside the (shrunk) box."""
    c = amap.voxel_to_world(np.argwhere(amap.occupancy))
    return int(np.all((c > lo + shrink) & (c < hi - shrink), axis=1).sum()) if len(c) else 0


def occupied_near(amap, lo, hi, pad=0.02):
    c = amap.voxel_to_world(np.argwhere(amap.occupancy))
    return int(np.all((c > lo - pad) & (c < hi + pad), axis=1).sum()) if len(c) else 0


# ---- geometry -------------------------------------------------------------------------------------------------
def test_backprojection_matches_spark_convention():
    """Same formula as spark_core.sim_detect.backproject_mask (copied here: spark_core is upstream-only)."""
    depth, masks = render(AGENT_POS, AGENT_MAT, {'box': OBSTACLE})
    pts, idx = backproject_depth(depth, AGENT_POS, AGENT_MAT, FOVY)
    m = masks['box']
    ys, xs = np.where(m)
    f = H / (2 * np.tan(np.deg2rad(FOVY) / 2))
    d = depth[m]
    ref = (AGENT_MAT @ np.stack([(xs - W / 2) * d / f, -(ys - H / 2) * d / f, -d], 1).T).T + AGENT_POS
    np.testing.assert_allclose(pts[m.reshape(-1)[idx]], ref)


def test_rendered_points_lie_on_the_scene():
    depth, _ = render(AGENT_POS, AGENT_MAT, {'box': OBSTACLE})
    pts, _ = backproject_depth(depth, AGENT_POS, AGENT_MAT, FOVY)
    on_table = np.abs(pts[:, 2] - TABLE_Z) < 1e-6
    lo, hi = OBSTACLE
    on_box = np.all((pts > lo - 1e-6) & (pts < hi + 1e-6), axis=1)
    assert np.all(on_table | on_box)


def test_table_plane_fit_and_removal():
    b = AvoidanceMapBuilder(AvoidanceConfig(voxel_resolution=(60, 60, 40)))
    b.fuse(frames(boxes={}))
    assert b.table_z == pytest.approx(TABLE_Z, abs=0.002)
    amap = b.build()
    assert amap.occupancy.sum() == 0                         # only the table: nothing is an obstacle
    assert amap.is_blocked([-0.2, 0.0, TABLE_Z + 0.005])      # the hard floor stays
    assert not amap.is_blocked([-0.2, 0.0, TABLE_Z + 0.05])


def test_obstacle_box_is_occupied_and_inflated():
    b = builder().fuse(frames())
    amap = b.build(target_labels=['mug'])
    assert occupied_in(amap, *OBSTACLE, shrink=-0.01) > 50
    top = np.array([0.0, 0.0, OBSTACLE[1][2]])
    assert amap.is_blocked(top + [0, 0, 0.02])                # within r_gripper (4 cm) of the top face
    assert not amap.is_blocked(top + [0, 0, 0.06])
    assert 0 < amap.A(top + [0, 0, 0.05]) < 1                 # soft band
    assert amap.A(top + [0, 0, 0.12]) == 0                    # beyond r_hard + margin
    # nothing occupied away from the two objects (table removed, no speckle)
    c = amap.voxel_to_world(np.argwhere(amap.occupancy))
    lo, hi = OBSTACLE
    assert np.all(np.all((c > lo - 0.02) & (c < hi + 0.02), axis=1))


def test_cost_formula():
    b = builder().fuse(frames())
    amap = b.build(target_labels=['mug'])
    d, r, cfg = amap.dist, amap.r_hard, b.cfg
    band = (d >= r) & (d < r + cfg.margin)
    np.testing.assert_allclose(amap.cost[band], np.exp(-(d[band] - r) / cfg.sigma))
    assert np.all(amap.cost[d >= r + cfg.margin] == 0)
    assert np.all(amap.blocked[d < r])


def test_target_mask_points_are_removed():
    b = builder().fuse(frames())
    with_target = b.build(target_labels=[])
    without = b.build(target_labels=['mug'])
    assert occupied_near(with_target, *TARGET) > 10
    assert occupied_near(without, *TARGET) == 0
    # 2 cm above the mug (inside r_gripper = 4 cm) is blocked only while the mug is an obstacle
    near_top = np.array([0.13, 0.0, TARGET[1][2] + 0.02])
    assert with_target.is_blocked(near_top) and not without.is_blocked(near_top)


def test_mask_dilation_catches_edge_points():
    """Mask edges miss boundary pixels in a real SAM3 mask; erode the mask by one pixel and check that the dilation
    restores full removal of the target."""
    from scipy.ndimage import binary_erosion
    fr = frames()
    for f in fr:
        f.masks['mug'] = binary_erosion(f.masks['mug'], iterations=1)
    tight = AvoidanceMapBuilder(AvoidanceConfig(voxel_resolution=(60, 60, 40), mask_dilate_px=0),
                                bounds_min=BOUNDS_MIN, bounds_max=BOUNDS_MAX).fuse(fr)
    dilated = AvoidanceMapBuilder(AvoidanceConfig(voxel_resolution=(60, 60, 40), mask_dilate_px=2),
                                  bounds_min=BOUNDS_MIN, bounds_max=BOUNDS_MAX).fuse(fr)
    assert occupied_near(tight.build(target_labels=['mug']), *TARGET) > 0
    assert occupied_near(dilated.build(target_labels=['mug']), *TARGET) == 0


def test_robot_self_filter():
    """Robot skeleton points passed in from forward kinematics remove the depth points around them."""
    b = builder(robot_filter_radius=0.12).fuse(frames())
    centre = 0.5 * (OBSTACLE[0] + OBSTACLE[1])
    skel = centre + np.linspace(-0.05, 0.05, 11)[:, None] * np.array([0, 0, 1.0])
    assert occupied_in(b.build(target_labels=['mug']), *OBSTACLE, shrink=-0.01) > 0
    assert occupied_in(b.build(target_labels=['mug'], robot_points=skel), *OBSTACLE, shrink=-0.01) == 0


def test_held_object_excluded_and_r_hard_inflated():
    b = builder().fuse(frames())
    free = b.build(target_labels=['box'])
    held = b.build(target_labels=['box'], held_label='mug', held_radius=0.035)
    assert occupied_near(held, *TARGET) == 0
    assert held.r_hard == pytest.approx(b.cfg.r_gripper + 0.035)
    assert free.r_hard == pytest.approx(b.cfg.r_gripper)
    # holding without a label (mask lost) still inflates with the config default
    assert b.build(holding=True).r_hard == pytest.approx(b.cfg.r_gripper + b.cfg.held_radius)


def test_estimate_held_radius():
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(-0.03, 0.03, 500), rng.uniform(-0.02, 0.02, 500), rng.uniform(0, 0.1, 500)]
    assert estimate_held_radius(pts) == pytest.approx(0.5 * np.hypot(0.06, 0.04), rel=0.1)
    assert np.isnan(estimate_held_radius(pts[:3]))


@pytest.mark.parametrize('avoid_unlabeled', [True, False])
def test_avoid_slot(avoid_unlabeled):
    third = (np.array([-0.20, 0.10, TABLE_Z]), np.array([-0.15, 0.15, TABLE_Z + 0.08]))
    boxes = {'box': OBSTACLE, 'mug': TARGET, 'can': third}
    fr = frames(boxes=boxes, mask_names={'box', 'mug'})      # 'can' has no mask: unlabeled
    b = builder(avoid_unlabeled=avoid_unlabeled).fuse(fr)
    only_box = b.build(target_labels=['mug'], avoid=['box'])
    assert occupied_near(only_box, *OBSTACLE) > 0
    assert (occupied_near(only_box, *third) > 0) == avoid_unlabeled
    every = b.build(target_labels=['mug'], avoid='all')
    assert occupied_near(every, *third) > 0 and occupied_near(every, *OBSTACLE) > 0
    none = b.build(avoid='none')
    assert none.occupancy.sum() == 0 and np.all(none.cost == 0)


def test_two_camera_fusion_adds_points():
    one = builder().fuse(frames(with_wrist=False))
    two = builder().fuse(frames(with_wrist=True))
    assert len(two.points) > len(one.points)
    assert occupied_in(two.build(target_labels=['mug']), *OBSTACLE, shrink=-0.01) >= \
        occupied_in(one.build(target_labels=['mug']), *OBSTACLE, shrink=-0.01)


def test_unknown_as_occupied():
    """Behind the obstacle (seen from the agentview only) is unobserved; free space in front of it is not."""
    cfg = AvoidanceConfig(voxel_resolution=(60, 60, 40), mask_dilate_px=1, unknown_as_occupied=True)
    b = AvoidanceMapBuilder(cfg, bounds_min=BOUNDS_MIN, bounds_max=BOUNDS_MAX).fuse(frames(with_wrist=False))
    amap = b.build(target_labels=['mug'])
    assert amap.unknown is not None
    shadow = np.array([-0.12, 0.0, TABLE_Z + 0.03])           # behind the box, low: hidden from the agentview
    front = np.array([0.25, 0.20, TABLE_Z + 0.20])            # open space in view
    assert amap.unknown[tuple(amap.world_to_voxel(shadow))]
    assert not amap.unknown[tuple(amap.world_to_voxel(front))]
    off = builder().fuse(frames(with_wrist=False)).build(target_labels=['mug'])
    assert off.unknown is None and amap.blocked.sum() > off.blocked.sum()


def test_fuse_crops_to_workspace():
    b = builder().fuse(frames())
    assert np.all(b.points >= BOUNDS_MIN) and np.all(b.points < BOUNDS_MAX)


def test_build_before_fuse_raises():
    with pytest.raises(RuntimeError):
        AvoidanceMapBuilder().build()


# ---- end to end ----------------------------------------------------------------------------------------------
def test_builder_plus_planner_goes_around_the_obstacle():
    """Hand behind the obstacle, goal on the mug in front of it: the straight line passes through the box; the
    planned path keeps r_hard everywhere and ends on the mug keypoint."""
    b = builder().fuse(frames())
    amap = b.build(target_labels=['mug'])
    start = np.array([-0.20, 0.0, TABLE_Z + 0.10])
    goal = np.array([0.13, 0.0, TARGET[1][2]])
    straight = start + np.linspace(0, 1, 50)[:, None] * (goal - start)
    assert np.any(amap.is_blocked(straight))
    res = PathPlanner(b.cfg).plan(start, goal, amap)
    assert res.path_found, res.reason
    assert res.min_clearance >= amap.r_hard - 1e-9
    np.testing.assert_allclose(res.waypoints[-1], goal)
    full = np.vstack([start, res.waypoints[:res.approach_index + 1]])
    for a, c in zip(full[:-1], full[1:]):
        assert not np.any(amap.is_blocked(PathPlanner._traversed(amap, a, c)))


def test_debug_figure_and_log(tmp_path):
    pytest.importorskip('matplotlib')
    from spark_bench.libero_pro.avoidance.viz import plot_avoidance, save_node_log
    b = builder().fuse(frames())
    amap = b.build(target_labels=['mug'])
    start, goal = np.array([-0.20, 0.0, TABLE_Z + 0.10]), np.array([0.13, 0.0, TARGET[1][2]])
    res = PathPlanner(b.cfg).plan(start, goal, amap)
    png = tmp_path / 'node.png'
    plot_avoidance(amap, res.waypoints, start=start, goal=goal,
                   points=b.obstacle_points(target_labels=['mug']), title='test', out=str(png))
    assert png.stat().st_size > 10_000
    npz = tmp_path / 'node.npz'
    save_node_log(str(npz), amap, res, node='move_to_keypoint mug')
    z = np.load(npz)
    assert z['occupancy'].shape == amap.shape and len(z['waypoints']) == len(res.waypoints)
