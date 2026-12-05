# Avoidance-map probe on LIBERO frames (spec step 2)

`probe_frames.py` builds the dense avoidance map from SPARK's own agentview + wrist depth on real LIBERO-PRO frames and
scores every kept obstacle point against the simulator's geom segmentation. `probe.sbatch` runs it (UMD Nexus, account
`nexus`, partition `tron`; environment in `/fs/nexus-scratch/rchen989/spark_avoid`: upstream sparkbot @ 7940daa + our
patch + `libero_pro/avoidance`).

Masks are **ground truth**, not SAM3 (upper bound on mask quality); a second pass erodes them by 2 px to imitate looser
edges. No LLM: targets are the scene's objects in turn, start = home end-effector pose.

## Run 8729740 (2026-12-05): libero_goal, perturbation=task, tasks 0/3/5, development states 0-2, 100^3 voxels

9 frame sets, 36 (frame set, target) cases, 2 min 44 s on one RTX 2080 Ti.

| Check | Result |
|---|---|
| Segmentation aligned with SPARK depth | 99.8-99.9 % of table-labelled agentview pixels within 1 cm of the table plane |
| Table plane fit | 0.90088 m vs. true 0.90105 m (0.2 mm off) |
| Table points kept as obstacles | ~300-450 of ~73k (0.5 %) |
| Target removal, exact masks | 0 target points left in all 36 cases |
| Target removal, masks eroded 2 px (dilation 3 px) | 0-4 points left |
| Self-filter (robot points kept / ~63.5k) | r = 0: ~62.9k; 0.04: ~5.6k; 0.06: ~2.8k; 0.09: ~0.6k |
| Objects lost to the self-filter at 0.09 | ~40 of ~175k points |
| End-effector at home | never blocked; clearance 12-13 cm |
| Planning (A*, w_avoid 5) | path found 36/36; 0.04-0.56 s (median 0.16 s); min clearance >= 5.1 cm |
| Straight line start -> g_pre blocked | 0/36 |

## Findings

- Table removal, target removal and the segmentation/depth alignment work as intended on real frames.
- The wrist camera sees the gripper (~63k points). A 0.06 m self-filter leaves ~2.8k of them; **0.09 m** (the VoxPoser
  port's value) leaves ~0.6k and is now the default. Nearly all of the remainder is a strip at the back edge of the
  workspace (x about -0.55): the robot base / link0, which the skeleton leaves out. Add the base bodies to the
  skeleton at integration time.
- The plate's flat interior is removed with the table (within the 8 mm table clearance); its rim stays an obstacle.
- In these unmodified scenes the straight line from the home pose to every target is already free (0/36 blocked), so
  avoidance cannot help here; the benefit has to be measured with distractors placed in the way (spec step 8). These
  scenes are the no-regression check.
- Bug fixed after this run: the per-target cases ran with robot_filter_radius 0.09 instead of the 0.06 default (the
  sweep restored the radius from the config object it had changed). The sweep numbers are unaffected.
- Not covered: SAM3 masks (needs the gated facebook/sam3 weights), mid-episode frames (holding an object, hand near
  clutter), other tasks.

# Executor smoke test (`smoke_exec.py`, `smoke.sbatch`)

The real `LiberoExecutor` with avoidance off (`base`) vs on (`avoid`) on the same init states. No LLM: a scripted
plan (`move_to_keypoint` pick, `grasp`, lift 0.2 m, `move_to_keypoint` place +5 cm, `release`). Ground-truth masks and
detections from the simulator's segmentation, no SAM3. `--distractor` moves a free object (never the pick or place
target) to the midpoint of the hand's straight line to the pick target before the run. libero_goal, perturbation=task,
development states. Success = the BDDL goal. Contacts = steps with a robot-object contact other than the pick target.

## Run 1 (jobs 8730182 / 8730183): three bugs

| Scene | base | avoid |
|---|---|---|
| unmodified, tasks 1 2 8 9 x states 0-2 | 7/12 | 3/12 |
| distractor | 4/12 | 3/12 |

1. Task 9 (cream cheese on the rack): every place aborted with `no_path: goal_outside_workspace`. The hover above
   the rack is at table + 0.49 m and the map stopped at table + 0.40 m. Fixed: ceiling table + 0.60 m, and a goal
   outside the mapped box now takes the direct move (the map has no information there) instead of aborting.
2. Held-object radius 0.117 m for the wine bottle (true ~0.04 m): the estimate used the dilated mask plus the wrist
   points labelled by projection, both of which reach table points behind the silhouette. With a 0.157 m hard radius
   the start of the place move was blocked (`start_blocked`). Fixed: `AvoidanceMapBuilder.object_points` (undilated
   agentview mask, above the table) for the radius; removal still uses the dilated labels.
3. Two upstream tests broke (`test_monitor_shift`, `test_pick_reground`: test-double executors without `_transit`)
   and `test_fair_config` lists every config field. Fixed: `primitives._common.transit` falls back to the original
   move; contract updated.

Also fixed in the smoke script: the distractor could be the place target (the bowl in task 2).

## Run 2 (jobs 8730375 / 8730376 / 8730377), after the fixes

| Scene | Task | base | avoid |
|---|---|---|---|
| unmodified | 1 plate on stove, states 0-2 | 3/3 | 3/3 |
| | 2 wine bottle in bowl, states 0-9 | 1/10 | 0/10 |
| | 8 wine bottle on plate, states 0-9 | 0/10 | 1/10 |
| | 9 cream cheese on rack, states 0-2 | 3/3 | 3/3 |
| | **total** | **7/26** | **7/26** |
| distractor | 1 (wine bottle in the way) | 1/3 | **3/3** |
| | 2 (cream cheese in the way) | 0/3 | 0/3 |
| | 8 (bowl in the way) | 0/3 | 0/3 |
| | 9 (wine bottle in the way) | 3/3 | 3/3 |
| | **total** | **4/12** | **6/12** |

- 0 errors, 0 aborts, 0 contact steps in every episode of both arms. A path was found for every planned move
  (0.04-0.4 s per plan).
- Unmodified scenes: same total. The one-episode differences (task 2 state 1, task 8 state 6) are both at the
  wine-bottle grasp (slip / empty close), which fails in most episodes of both arms with this scripted plan.
- Distractor: the gain is task 1, where the bottle stands on the hand's line to the plate. The base arm's two failures
  have no counted contact, so the counter (robot geoms against non-target objects) misses whatever goes wrong there;
  look at the episode before claiming a mechanism.
- Tasks 2 and 8 fail at the wine-bottle grasp in both arms (scripted plan, no SPARK grasp recovery); they say
  nothing about avoidance.

## Test suite

Full `src/spark_bench/tests` on the cluster: the avoidance tree and a baseline tree (upstream + the patch without
avoidance) fail the same tests and nothing else: 5 `test_voxposer_libero` tests (`plotly` is not installed in this
environment) and, when the `SPARK_*` run variables are exported, 2 `test_recovery_options` tests.
