# Exp 3: RoboStream memory without hidden-state leakage (offline)

**Experiment validity: CONDITIONAL** (one real scene, one occlusion event; scripted kinematic box motion, not a robot demo; instance masks/IDs privileged).
**Outcome: NEGATIVE for original RoboStream memory.** Once hidden positions are unavailable, the original STCM memory provides no position for an occluded object.

## Leakage audit (original code)
- `robostream_perception.py:730` `_cover_block_label_to_positions` -> `block.get_position()`. `_maybe_align_cover_gt_blocks` (l.736-788) writes it into `centroid` when `ROBOSTREAM_COVER_ALIGN_GT_BLOCKS=1`.
- `_add_relative_cover_stage_targets` (l.834, `plane.get_position()`), `_maybe_add_gt_task_anchors` (l.986 `target_object.get_position()`, l.1009 plane) add objects with `mask=None`, so they are not image-derived.
- `_get_robot_state` (l.1409 `obj.get_position()`) gives the policy simulator poses.
- `_collect_gt_objects` uses GT instance masks and the point cloud, so it only sees visible pixels. Leakage comes from the overrides and anchors above.
- `STCMMemory` (memory.py:301-382) stores only `history` (per-frame visible lists) and an `event_log`. On disappearance it logs only text (`DISAPPEAR ... Last seen near X`) and keeps no position for the hidden object.

## Setup
- Scene: RLBench `cover_bottom_block_with_box` (sprint-3 task), default reset, tower blue/green/red plus the box. The script moves the box kinematically, with no physics contact: rise, lower over the red cube, cover for t=29-49 (21 frames, 0 red pixels), lift, move aside. I checked the frames visually (media/rgb_depth_vismask_keyframes.png). This is static occlusion only: the red cube never moves.
- Rendering: CoppeliaSim with software GL under xvfb on the login node. No Slurm or GPU was used. Front camera is 128x128 (RLBench default).
- Perception, the same for all arms: object present if it has at least 1 pixel in the front instance mask. Its centroid is the mean of the masked `front_point_cloud` (depth back-projected with the sim camera intrinsics/extrinsics). No get_position/get_pose is used on the policy side. GT `get_position` goes only into `raw/gt_log.json` for evaluation.
- Arms:
  - (a) current observation only.
  - (b) original `STCMMemory.update`, reading what its latest history frame exposes.
  - (c) minimal last-seen memory: scan the STCM history for the most recent entry with this ID, with radius = half the visible extent. There is no motion model, and attachment motion was not needed because nothing moved.

## Results (red cube; raw/metrics.json, recomputed from raw/per_frame.json)
| | (a) obs | (b) STCM orig | (c) last-seen |
|---|---|---|---|
| availability while occluded (21 fr) | 0% | 0% | 100% |
| error while occluded | n/a | n/a | 2.83 cm |
| error, partially visible frames | 2.33 cm | 2.33 | 2.33 |
| error, first 5 frames after reappearance | 2.33 | 2.33 | 2.33 |
| error, fully visible (surface-centroid bias) | 1.66 | 1.66 | 1.66 |

- (b) produces only events: `T=29 DISAPPEAR "red cube(91) disappeared. Last seen near green cube(90)."` and `T=50 APPEAR`. It gives no coordinates.
- (c) stays within 2.8 cm of GT because the object is static. Its uncertainty radius (1.9 cm) comes from the last sliver of 6 pixels and does **not** contain the GT (0% within radius). The last-seen estimate is biased by partial occlusion just before full occlusion.
- Identity: IDs are instance-mask handles, so identity is consistent by construction. That is a privileged signal and says nothing about re-identification.

## Caveats
Single scene with n=1 event. The green cube is also partly occluded. Dynamic occlusion (object moved while hidden) was not tested. Visible-surface centroids are biased about 1.7 cm even when fully visible. The VLM/planner loop was not run.

## Files
`record_occlusion.py`, `analyze.py`, `env.sh`; `raw/` (frames.npz with RGB/depth/mask/pointcloud/intrinsics/extrinsics, gt_log.json, per_frame.json, metrics.json, stcm_event_log.json); `media/` plus `manifest.json`; `git_diff.patch` (branch `sprint-exp3`, worktree `robostream_wt/`, adds `sprint_exp3/` only, no change to existing code).
