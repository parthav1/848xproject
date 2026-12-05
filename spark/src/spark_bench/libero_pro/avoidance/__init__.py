"""Dense voxel avoidance maps for SPARK (spec: hybrid keypoint + voxel planning).

Keypoints define the goal; a VoxPoser-style voxel cost map built from the same RGB-D frames defines how to get there.

* ``config.AvoidanceConfig`` - map and planner settings (spec section 7).
* ``map_builder.AvoidanceMapBuilder`` - fused depth cloud -> occupancy -> distance transform -> cost / blocked.
* ``path_planner.PathPlanner`` - A* (default) or greedy descent to a keypoint, with pre-approach, blocked-goal and
  blocked-start handling, shortcut smoothing and resampling.
* ``viz`` - debug figure and per-node log.

Pure numpy / scipy (matplotlib for viz only); no MuJoCo or SAM3 imports.
"""
from spark_bench.libero_pro.avoidance.config import AvoidanceConfig, default_workspace
from spark_bench.libero_pro.avoidance.map_builder import (AvoidanceMap, AvoidanceMapBuilder, CameraFrame,
                                                          backproject_depth, estimate_held_radius, table_height)
from spark_bench.libero_pro.avoidance.path_planner import PathPlanner, PlanResult

__all__ = ['AvoidanceConfig', 'default_workspace', 'AvoidanceMap', 'AvoidanceMapBuilder', 'CameraFrame',
           'backproject_depth', 'estimate_held_radius', 'table_height', 'PathPlanner', 'PlanResult']
