# Voxel avoidance in SPARK

SPARK picks *where* to act from keypoints, but it moves to them in a straight line. `--avoidance` adds a
VoxPoser-style voxel map built from the same depth frames SPARK already uses. The free-space move of each pick and
place then follows a path that keeps clear of obstacles. Keypoints still decide the goal. Everything is off unless
you pass `--avoidance`, and with the flag off a run is identical to the baseline, prompt included.

The standard benchmark uses the original LIBERO-PRO scenes. The development distractor test places an existing bottle in the approach to the plate on task 1. [GPT/SAM3 results, videos and costs](../../results/avoidance-gpt/README.md)

## Run the comparison

Set `SPARK_CHECKOUT` to the absolute path of the prepared runtime and configure the shared ledger before submitting jobs from the project root. [Simulator setup](../REPRODUCE.md#build-the-simulator-checkout), [API key and cost ledger](../REPRODUCE.md#configure-api-runs)

```bash
export SPARK_CHECKOUT=/absolute/path/to/spark-runtime
python3 spark/src/spark_bench/frontier_openai.py --costs
sbatch --array=1,2,8,9 spark/slurm/avoidance_ab.sbatch
sbatch --array=1 --export=ALL,SCENE=clutter,OFF=0,N=3 spark/slurm/avoidance_ab.sbatch
```

The standard comparison covers tasks 1, 2, 8 and 9 on states 0–4. The obstacle fixture covers task 1 on states 0–2. Both policies use the push servo and mask deduplication. The map policy also enables path planning and describes the path options in the GPT prompt. Each episode generates a fresh plan and is scored at the final state. The 250-episode Qwen benchmark used different states and prompts.

The avoidance jobs share a $3.75 cap. The project counted earlier frontier tests toward the original $5 budget. Scores and maps for new runs go under `runs/avoidance-gpt-v1/`. To change which policies run, the launcher accepts `ARMS` with `base`, `avoid`, and `avoid_np` (map enabled without the prompt change).

## What the flag changes

| | |
|---|---|
| Map | Agentview + wrist depth of the perception call, back-projected, cropped to the workspace (x -0.55..0.20, y -0.40..0.40, table to +0.60 m), 100^3 voxels. Removed: table, robot (forward-kinematics skeleton, 9 cm), the move's target object, the held object. Wrist points get object labels by projection into the agentview masks. Then distance transform, then a hard radius (4 cm + held object radius, from the object's undilated agentview mask) and a soft exponential band (`--avoidance-margin`, 4 cm). Built once per perception call (initial and each recovery re-detect); static during motion. |
| Planned moves | The move to the hover point above the target in every pick (top-down, bowl / plate / rim pinch, wrist re-ground) and every place (normal, drawer tray, relation place). A* on the voxel grid, shortcut-smoothed, tracked waypoint by waypoint with SPARK's own controller. The last segment is the original move, so scene-diff monitoring still applies to it. The descent to the object is unchanged. |
| Not planned | push_object, open_drawer / pull, turn_knob / rotate / screw, wipe targets, move_relative, lifts and descents. |
| Plan slots (optional) | `move_to_keypoint` / `grasp_se3` accept `avoid: all \| none \| [labels]`, `margin: <m>`, `path: planned \| direct`. The planner prompt documents them only with `--avoidance` (`--no-avoidance-prompt` to withhold). Missing slots use the defaults, so old plans stay valid. |
| No path | The attempt aborts like a scene-diff abort (`trial_meta.scene_aborts[-1].reason == 'no_path'`, `detail` = `goal_blocked` / `start_blocked` / `disconnected`). SPARK's recovery then retracts, re-detects (a new map), and replans. The replan request names the failure. `--avoidance-on-fail direct` moves straight instead. A target outside the mapped box always gets the direct move. |
| Logged | `trial_meta.avoidance`: one record per planned move (label, held object, path_found / reason, plan time, min clearance, path length, map summary). `trial_meta.avoidance_maps`: per map build. `--avoidance-log-dir`: per-move `.npz` + figure. |

Other flags: `--avoidance-resolution`, `--avoidance-w-avoid` (0 = shortest path that only keeps the hard radius),
`--avoidance-planner greedy` (VoxPoser-style descent, ablation), `--avoidance-unknown-as-occupied` (ablation),
`--avoidance-waypoint-steps`.

## Simulator checks

- Unit tests: 46 (A* on synthetic grids, map builder on ray-cast scenes, wrist labelling, prompt note, executor
  dispatch: off = original move, waypoints when on, abort / direct fallback on no path).
- Real LIBERO frames (`spark/html_experiments/avoidance_probe/NOTES.md`): table fit 0.2 mm off, target removal exact,
  self-filter at 9 cm leaves ~1 % of the robot's points, a path was found in 36/36 cases (0.04-0.56 s).
- Executor smoke test (`smoke_exec.py`, `smoke.sbatch`): the real executor with a scripted plan and ground-truth masks
  on tasks 1, 2, 8, 9, avoidance off vs on (`avoidance_probe/NOTES.md`):

  | Scene | off | on |
  |---|---|---|
  | unmodified (tasks 1 and 9 states 0-2, tasks 2 and 8 states 0-9) | 7/26 | 7/26 |
  | an object moved onto the hand's straight line to the pick target (states 0-2) | 4/12 | 6/12 |

  The gain is task 1 (1/3 -> 3/3, a wine bottle in front of the plate). No errors, aborts or robot-object contacts in
  either arm; every planned move found a path in 0.04-0.4 s. Tasks 2 and 8 fail at the wine-bottle grasp in both
  arms (scripted plan). The first run of this test found three bugs, all fixed (map ceiling below the wine-rack
  hover, held-object radius inflated by table points, two upstream tests using executor doubles).

## Known limits

- The planned path protects the hand (plus the held object as a sphere), not the arm.
- Faces no camera sees count as free space unless `--avoidance-unknown-as-occupied`.
- Mid-motion scene-diff monitoring covers only the last segment of a planned move.
- In the unmodified LIBERO-PRO scenes the straight line to the target was never blocked in the original 36-case probe.
  The native `--avoidance-distractor` fixture places the existing wine bottle along the hand-to-plate approach before the policy observes the scene. The bowl and plate occupy the midpoint in some states. A deterministic search for clear tabletop space placed the bottle 20% of the way along the projected approach in all three states, with lateral offsets of 0, 0 and −1 cm. It settled for 20 control steps. Simulator state sets up and measures the scene; SAM3 supplies the policy's object masks. Contact telemetry samples robot–bottle contact at control-step boundaries and can miss shorter contacts.
- The held object is a sphere around the hand; a long object (wine bottle) hangs below it.
- A plan takes 0.04-0.6 s on these scenes (pure-Python A*); a wall-like obstacle across the workspace can take ~7 s.
