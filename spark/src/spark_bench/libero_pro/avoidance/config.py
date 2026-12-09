"""Configuration of the dense avoidance map and the path planner (spec section 7).

Defaults follow the spec. The workspace box matches our VoxPoser LIBERO port
(``voxposer_libero/env.py``: x in [-0.55, 0.20], y in [-0.40, 0.40], z in [table + 0.01, table + 0.40])
so the two methods see the same volume.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Sequence

import numpy as np

WORKSPACE_X = (-0.55, 0.20)
WORKSPACE_Y = (-0.40, 0.40)
WORKSPACE_Z_ABOVE_TABLE = (0.0, 0.60)   # 0.40 cut off place hovers above the wine rack (z = table + 0.49)


def default_workspace(table_z: float) -> tuple[np.ndarray, np.ndarray]:
    """(min, max) corners of the LIBERO workspace box for a table plane at ``table_z``."""
    lo = np.array([WORKSPACE_X[0], WORKSPACE_Y[0], table_z + WORKSPACE_Z_ABOVE_TABLE[0]])
    hi = np.array([WORKSPACE_X[1], WORKSPACE_Y[1], table_z + WORKSPACE_Z_ABOVE_TABLE[1]])
    return lo, hi


@dataclass
class AvoidanceConfig:
    # ---- map ---------------------------------------------------------------------------------------------------
    voxel_resolution: Sequence[int] = (100, 100, 100)
    """Voxels per axis over the workspace (VoxPoser's 100^3). Ignored when ``voxel_size`` is set."""
    voxel_size: Optional[float] = None
    """Fixed cubic voxel edge in metres; overrides ``voxel_resolution``."""
    r_gripper: float = 0.04
    """Hard radius of the end-effector around the grip site (Panda hand: fingers span about 8 cm when open)."""
    held_radius: float = 0.03
    """Default radius added to ``r_hard`` while an object is held (v1 fixed value; see estimate_held_radius)."""
    margin: float = 0.04
    """Soft clearance beyond ``r_hard`` in metres."""
    sigma: float = 0.02
    """Decay of the soft cost exp(-(d - r_hard) / sigma)."""
    table_clearance: float = 0.008
    """Points within this height of the table plane are the support surface and are removed."""
    floor_clearance: float = 0.01
    """Hard floor: voxels below table_z + floor_clearance are not traversable."""
    mask_dilate_px: int = 3
    """Dilation of SAM3 masks before removing target / held points (catches edge pixels)."""
    robot_filter_radius: float = 0.09
    """Points within this distance of the robot skeleton (forward kinematics) are the robot itself. 0.09 as the
    VoxPoser port; on LIBERO frames (avoidance_probe, job 8729740) 0.06 left ~2.8k of ~63k robot points (wrist view
    of the fingers), 0.09 left ~0.6k (the base at the workspace edge) and removed ~40 object points."""
    min_points_per_voxel: int = 1
    """Occupied voxel threshold; raise it to suppress depth speckle."""
    label_projection_depth: float = 0.10
    """Points of a frame without masks (the wrist view: SPARK keeps agentview masks only) take a label when they
    project inside that label's (dilated) mask in a masked frame, at or up to this far behind the surface seen there
    (the object's hidden faces). 0 disables."""
    label_propagation_radius: float = 0.01
    """Second pass for mask-less frames: take the labels of masked points within this distance. 0 disables."""
    unmasked_target_radius: float = 0.04
    """A target or held object with no mask is removed as a sphere of this radius around its keypoint."""
    avoid_unlabeled: bool = True
    """With ``avoid: [labels]``, points outside every mask are still obstacles."""
    unknown_as_occupied: bool = False
    """Voxels no camera has observed (projection test against the depth images) count as occupied."""
    unknown_depth_tol: float = 0.01
    # ---- planner -----------------------------------------------------------------------------------------------
    planner: Literal['astar', 'greedy'] = 'astar'
    w_avoid: float = 5.0
    w_aff: float = 1.0
    """Greedy mode only: weight of the distance-to-goal term."""
    approach_dist: float = 0.05
    """Length of the final straight segment g_pre -> g (avoidance off)."""
    goal_tolerance: float = 0.03
    """Radius of the nearest-free-voxel search around a blocked g_pre."""
    escape_dist: float = 0.05
    """Radius around a blocked start inside which the planner may cross the inflated band to escape."""
    escape_penalty: float = 10.0
    """Cost multiplier for steps inside the escape region."""
    waypoint_spacing: float = 0.04
    """Resampling spacing of the smoothed path."""
    max_expansions: int = 2_000_000
    greedy_max_steps: int = 2000
