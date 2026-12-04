"""LIBERO adapter for VoxPoser: the object VoxPoser's LMP_interface / Controller call `env` (see CHOICES.md).

Observation: SAM3 mask + rendered depth of the agentview image, backprojected exactly as SPARK does
(spark_core.sim_detect). No simulator object poses, no success predicate. The only simulator state read is the
robot's own proprioception (end-effector pose, link positions).
"""
from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from spark_bench.libero_pro.motion import find_ee_site, gripper_action_hold, move_to_pose
from spark_bench.libero_pro.perception import LIBERO_TABLE_Z, _flip_render, _render_depth, get_camera_params
from spark_core import sim_detect

# World frame of LIBERO (robot looks along +x, agentview looks back along -x so +y is image-right, as VoxPoser's prompts
# assume: x back->front, y left->right, z up).
WORKSPACE_X = (-0.55, 0.20)
WORKSPACE_Y = (-0.40, 0.40)
WORKSPACE_Z_ABOVE_TABLE = (0.01, 0.40)   # [min, max] height above the table plane found at reset
OBJECT_VOXEL_M = 0.005                   # downsampling of an object's point cloud
SCENE_VOXEL_M = 0.01                     # downsampling of the collision cloud
ROBOT_RADIUS_M = 0.09                    # depth points within this distance of the arm/hand skeleton are the robot
WAYPOINT_STEPS = 30                      # control steps per waypoint, at most
WAYPOINT_TOL_M = 0.01
WAYPOINT_ROT_TOL = 0.3                   # rad; the OSC leaves a 0.15-0.25 rad steady-state rotation error (diagnosed), motion.move_to_pose's 0.08 never triggers
NORMAL_STRIDE = 5                        # normals on every 5th pixel (640 px -> 128 px, the RLBench camera resolution VoxPoser's normals were made at)
NORMAL_KNN = 30                          # open3d estimate_normals default
GRIPPER_STEPS = 60                       # same as SPARK's open (executor._gripper(True, steps=60))


class BudgetExhausted(Exception):
    """The episode's step budget (env horizon) is used up."""


def cloud_from_depth(depth, cam_pos, cam_mat, fovy):
    """(H, W, 3) world points of every pixel (OpenGL camera convention, same as sim_detect.backproject_mask);
    NaN where the depth is not in (0.01, 10) m."""
    h, w = depth.shape
    f = h / (2 * np.tan(np.deg2rad(fovy) / 2))
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    pts_cam = np.stack([(xs - w / 2) * depth / f, -(ys - h / 2) * depth / f, -depth], axis=-1)
    world = pts_cam @ cam_mat.T + cam_pos
    world[~((depth > 0.01) & (depth < 10))] = np.nan
    return world


def normals_from_cloud(cloud, cam_pos, stride=NORMAL_STRIDE, k=NORMAL_KNN):
    """(H, W, 3) unit surface normals turned toward the camera: PCA of the k nearest neighbours (3D) in the whole-scene cloud
    sub-sampled every `stride` pixels, as upstream (open3d `estimate_normals()` = 30 nearest neighbours on RLBench's 128 px
    camera clouds); each full-resolution pixel takes the normal of its grid cell. NaN where the depth is invalid."""
    sub = cloud[::stride, ::stride]
    ok = np.isfinite(sub[..., 0])
    P = sub[ok]
    nn = cKDTree(P).query(P, k=k)[1]
    q = P[nn] - P[nn].mean(axis=1, keepdims=True)
    n = np.linalg.eigh(np.einsum('nki,nkj->nij', q, q))[1][..., 0]     # eigenvector of the smallest eigenvalue
    n[np.sum(n * (cam_pos - P), axis=-1) < 0] *= -1
    grid = np.full(sub.shape, np.nan)
    grid[ok] = n
    full = np.repeat(np.repeat(grid, stride, axis=0), stride, axis=1)[:cloud.shape[0], :cloud.shape[1]]
    full[~np.isfinite(cloud[..., 0])] = np.nan
    return full


def voxel_downsample(points, size, *extra):
    """One point (and the matching rows of the arrays in `extra`) per `size` cube."""
    _, idx = np.unique(np.floor(points / size).astype(np.int64), axis=0, return_index=True)
    return (points[idx],) + tuple(e[idx] for e in extra)


def table_height(points):
    """Table plane: the z of the most populated 2 mm bin, refined by the median of the points within 5 mm of it."""
    z = points[:, 2]
    hist, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.002, 0.002))
    c = 0.5 * (edges[hist.argmax()] + edges[hist.argmax() + 1])
    return float(np.median(z[np.abs(z - c) < 0.005]))


def robot_skeleton(model, data):
    """Points along the arm and hand (link frames, linearly interpolated): the robot's own kinematics."""
    ids = [b for b in range(model.nbody)
           if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or '').startswith(('robot0_link', 'robot0_right_hand', 'gripper0'))
           and mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) != 'robot0_link0']
    if len(ids) < 5:
        raise RuntimeError(f"robot bodies not found (got {len(ids)})")
    p = data.xpos[ids]
    t = np.linspace(0, 1, 8)[:, None, None]
    return ((1 - t) * p[:-1][None] + t * p[1:][None]).reshape(-1, 3)


class LiberoVoxEnv:
    def __init__(self, env, sam3, cfg):
        self.env, self.sam3, self.cfg = env, sam3, cfg
        self.model, self.data = env.sim.model._model, env.sim.data._data
        self.ee_site = find_ee_site(self.model)
        if self.ee_site < 0:
            raise RuntimeError("grip_site not found")
        self.visualizer = None
        self._snap = {}      # env timestep -> snapshot (rgb, depth, cam, cloud, normals)
        self._det = {}       # name -> SAM3 detection in the current snapshot
        self._last = {}      # name -> (points, normals) of its last successful detection (occlusion reuse, counted in stats)
        self.stats = {'detect_miss_reused': 0, 'detect_miss_raised': 0}
        self.trace = []
        self.last_gripper = 1.0   # VoxPoser convention: 1 open, 0 closed; the episode starts open
        self.init_pose = np.concatenate([self.get_ee_pos(), self.get_ee_quat()])
        # workspace: fixed x/y box, z relative to the table plane read from the first depth frame
        s = self.snapshot()
        pts = s['cloud'][np.isfinite(s['cloud'][..., 0])]
        in_xy = (pts[:, 0] > WORKSPACE_X[0]) & (pts[:, 0] < WORKSPACE_X[1]) & (pts[:, 1] > WORKSPACE_Y[0]) & (pts[:, 1] < WORKSPACE_Y[1])
        self.table_z = table_height(pts[in_xy])
        self.workspace_bounds_min = np.array([WORKSPACE_X[0], WORKSPACE_Y[0], self.table_z + WORKSPACE_Z_ABOVE_TABLE[0]])
        self.workspace_bounds_max = np.array([WORKSPACE_X[1], WORKSPACE_Y[1], self.table_z + WORKSPACE_Z_ABOVE_TABLE[1]])

    # ---- budget / perception ---------------------------------------------------------------------------------
    def check_budget(self):
        if self.env.env.timestep >= self.env.env.horizon:
            raise BudgetExhausted()

    def snapshot(self):
        """Agentview RGB, rendered depth, camera and backprojected cloud of the current state (no env step)."""
        self.check_budget()
        t = self.env.env.timestep
        if t not in self._snap:
            rgb, raw = self.env.sim.render(width=self.cfg.cam_width, height=self.cfg.cam_height, camera_name='agentview', depth=True)
            mujoco.mj_forward(self.model, self.data)
            cam = get_camera_params(self.env)
            depth = _render_depth(self.env, raw)
            cloud = cloud_from_depth(depth, cam.pos, cam.mat, cam.fovy)
            self._det = {}
            self._snap = {t: dict(rgb=_flip_render(rgb), depth=depth, cam=cam, cloud=cloud, normals=normals_from_cloud(cloud, cam.pos))}
        return self._snap[t]

    def _detect(self, name):
        s = self.snapshot()
        key = name.lower()
        if key not in self._det:
            dets = sim_detect.detect_rendered(self.sam3, s['rgb'], s['depth'], [name], s['cam'].pos, s['cam'].mat, s['cam'].fovy,
                                              self.cfg.cam_width, self.cfg.cam_height, table_height=LIBERO_TABLE_Z)
            self._det[key] = dets[0] if dets else None
        return self._det[key]

    def get_3d_obs_by_name(self, query_name):
        """(points, normals) of the SAM3 mask of `query_name` in the current agentview image. When SAM3 misses it
        (the arm occludes the target during grasp/placement; the baseline has no wrist camera) the LAST successful
        cloud of that name is reused and counted in self.stats (reported per episode); with no earlier detection it raises."""
        key = query_name.lower()
        det = self._detect(query_name)
        pts = nrm = None
        if det is not None and getattr(det, 'mask', None) is not None:
            s = self.snapshot()
            sel = (np.asarray(det.mask).squeeze() > 0) & np.isfinite(s['cloud'][..., 0]) & np.isfinite(s['normals'][..., 0])
            pts, nrm = voxel_downsample(s['cloud'][sel], OBJECT_VOXEL_M, s['normals'][sel])   # not cropped: VoxPoser's voxelization clips to the workspace
        if pts is None or len(pts) < 20:
            if key not in self._last:
                self.stats['detect_miss_raised'] += 1
                raise ValueError(f"Object {query_name} not found in the scene (no earlier detection to reuse)")
            self.stats['detect_miss_reused'] += 1
            return self._last[key]
        self._last[key] = (pts, nrm)
        return pts, nrm

    def get_scene_3d_obs(self, ignore_robot=False, ignore_grasped_obj=False):
        """(points, colors) of every depth pixel inside the workspace. ignore_robot drops the points within
        ROBOT_RADIUS_M of the arm/hand skeleton (proprioception). ignore_grasped_obj has no perception source here
        and is not supported."""
        if ignore_grasped_obj:
            raise NotImplementedError("ignore_grasped_obj")
        s = self.snapshot()
        ok = np.isfinite(s['cloud'][..., 0])
        pts, col = s['cloud'][ok], s['rgb'][ok]
        inside = np.all((pts > self.workspace_bounds_min) & (pts < self.workspace_bounds_max), axis=1)
        pts, col = pts[inside], col[inside]
        if ignore_robot:
            near = cKDTree(robot_skeleton(self.model, self.data)).query(pts, distance_upper_bound=ROBOT_RADIUS_M)[0] < ROBOT_RADIUS_M
            pts, col = pts[~near], col[~near]
        return voxel_downsample(pts, SCENE_VOXEL_M, col)

    # ---- proprioception ----------------------------------------------------------------------------------------
    def get_ee_pose(self):
        mujoco.mj_forward(self.model, self.data)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self.ee_site].copy())
        return np.concatenate([self.data.site_xpos[self.ee_site].copy(), quat])   # quaternion wxyz

    def get_ee_pos(self):
        return self.get_ee_pose()[:3]

    def get_ee_quat(self):
        return self.get_ee_pose()[3:]

    def get_last_gripper_action(self):
        return self.last_gripper

    # ---- actions -----------------------------------------------------------------------------------------------
    def apply_action(self, action):
        """action = [x, y, z, qw, qx, qy, qz, gripper] (gripper 1 open, 0 close): OSC delta actions toward the pose
        (motion.move_to_pose), then the gripper command if it changed."""
        self.check_budget()
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.asarray(action[3:7], dtype=float))
        result = move_to_pose(self.env, self.model, self.data, None, self.ee_site, None, None, np.asarray(action[:3], dtype=float),
                              R.reshape(3, 3), self.last_gripper >= 0.5, steps=WAYPOINT_STEPS, pos_tol=WAYPOINT_TOL_M, rot_tol=WAYPOINT_ROT_TOL)
        g = float(action[7])
        if (g >= 0.5) != (self.last_gripper >= 0.5):
            gripper_action_hold(self.env, self.model, self.data, self.ee_site, g >= 0.5, steps=GRIPPER_STEPS)
        self.last_gripper = g
        self.trace.append({'t': int(self.env.env.timestep), 'target': np.round(action[:3], 3).tolist(), 'ee': np.round(self.get_ee_pos(), 3).tolist(),
                           'grip_cmd': g, 'result': str(result)[:60]})   # per-waypoint record (analysis only)
        return result

    def move_to_pose(self, pose, speed=None):
        return self.apply_action(np.concatenate([pose, [self.last_gripper]]))

    def open_gripper(self):
        return self.apply_action(np.concatenate([self.get_ee_pose(), [1.0]]))

    def close_gripper(self):
        return self.apply_action(np.concatenate([self.get_ee_pose(), [0.0]]))

    def reset_to_default_pose(self):
        return self.apply_action(np.concatenate([self.init_pose, [self.last_gripper]]))
