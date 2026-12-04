# VoxPoser on LIBERO-PRO: low-level choices (please check)

Entry point: `python -m spark_bench.voxposer_libero.run` (tyro `FairConfig`: `--suite goal --perturbation task --only-task-id T
--trial-offset 25 --num-trials 25 --output-dir D`). Slurm: `runs/sprint16/r3_vox_smoke.sbatch` (1 episode, task 0, state 25),
`runs/sprint16/r3_base_voxposer.sbatch` (array 0-9, states 25-49, `results/round3/baseline_voxposer/task$T`), both through
`runs/sprint16/run_voxposer.sh` (starts the same vLLM planner as `run_arm.sh`).

## What is VoxPoser's own, what is mine
- `voxposer_src/` is a copy of `vox_research/voxposer_src` (upstream e3a4c9e + its Qwen routing changes): `interfaces.py` (LMP_interface:
  detect/execute/maps/replanning loop), `planners.py` (greedy planner), `controllers.py`, `dynamics_models.py`, `utils.py`, `LLM_cache.py`,
  `arguments.py`, `configs/rlbench_config.yaml`, all 8 prompts in `prompts/rlbench/` unchanged. Only `LMP.py` changed (see 1 below).
- `env.py`: the LIBERO adapter (the object VoxPoser calls `env`). `run.py`: the runner. Nothing else is mine.
- Not touched: configs, evaluator, `run_libero_pro.py`, `fair/*`, any existing file. I import `_load_checkpoint`/`_write` from `run_libero_pro`
  and `FairConfig` fields (`suite, perturbation, num_trials, trial_offset, only_task_id, output_dir, cam_width/height`); the SPARK-only fields
  (`dev_placements`, `phys_*`, noise, `views`) raise if set. Result JSON has the same layout as SPARK's (`goal.json`, `trial_meta[*].success`).

## Edits to the copied VoxPoser code (`LMP.py`, 4 changes)
1. openai 0.28 -> the `openai` 3.22 client (the SPARK venv): every query goes through `client.chat.completions.create(model, messages,
   temperature=0, max_tokens=512, stop=['# Query: ','objects ='])` with upstream's chat message construction (the old `ChatCompletion` call and the
   model-name test that picked chat vs completions are gone; Qwen3.8-27B is a chat model). Client = `OpenAI()` -> `OPENAI_BASE_URL`/`OPENAI_API_KEY`
   from `scripts/env.sh`, model = `SPARK_LLM_MODEL` (`MIRALABS/Qwen3.8-27B-W4A16-AutoRound`); thinking is off by the server's default chat-template kwargs.
2. The disk cache of LLM replies goes to `$VOXPOSER_CACHE_DIR` (= `<output_dir>/llm_calls/T<state>/`, one pickle per call: the audit log of the
   LLM calls) and is never loaded (`load_cache False`). Inside one episode a repeated identical query hits the in-process cache, which is how
   upstream's replanning re-evaluates the generated map functions on the latest observation without new LLM calls.
3. `import os`.
4. The stop strings are applied on the client: leading echo lines of the context/query (`objects = ...`, `# Query: ...`) are dropped from the chat reply, then the reply is cut at the first stop
   string (a server-side stop made the planner program empty when the chat model echoed the `objects =` line).
Docs read for the parameters I pass: `openai.resources.chat.completions.Completions.create` signature (`stop`, `max_tokens`, `temperature`, `model`, `messages`
as in the installed 3.22.0); `scipy.spatial.cKDTree.query` (`distance_upper_bound`: missing neighbours get distance `inf`, which is how I mark "no robot point
within 9 cm"); `mujoco.mju_mat2Quat` / `mju_quat2Mat` (wxyz quaternion <-> row-major 3x3, the convention VoxPoser uses); `numpy.unique(axis=0, return_index=True)`
(voxel downsample); `numpy.histogram` (table plane).

## Episode protocol (same as `run_libero_pro.run_trial`)
`env.seed(idx)`, `env.reset()`, `env.set_init_state(state idx)` (no reset after), 10 zero-action settle steps, policy, 20 zero-action settle
steps (only while budget remains), then ONE `env.check_success()`. idx = trial + trial_offset (states 25-49). Step budget = the env horizon 2000
(`make_env`), i.e. the same as SPARK: when `env.env.timestep >= horizon` the next action/observation raises `BudgetExhausted`, the episode is scored on the
state it left (`budget_exhausted` in trial_meta). A policy exception (e.g. the LLM program asks for an object SAM3 cannot find, upstream raises too)
is recorded in `trial_meta['policy_error']` and the episode is still scored on its final state (SPARK's runner also scores a failed trial's final state).
The runner refuses to start unless `SPARK_IGNORE_DONE=1` (so LIBERO's `done`, which is the success predicate, never ends a motion loop). The policy never calls
`check_success`; no object pose is read from the simulator. `np.random.seed(idx)` (pushing MPC samples with np.random).

## Perception (SAME observation as SPARK: agentview RGB + rendered depth + SAM3)
- `detect(name)` for any name the LLM writes: SAM3 text prompt `name` on the current agentview render (`sim_detect.detect_rendered`, top-1 mask, same call
  and `table_height=LIBERO_TABLE_Z` as `redetect_agentview`; the render is `env.sim.render(..., depth=True)` as `redetect_agentview(render_only=True)`, no
  env step). Object point cloud = mask pixels backprojected through the depth with the camera pose (`cloud_from_depth`, equal to
  `sim_detect.backproject_mask`; unit-tested), voxel-downsampled to 5 mm (not cropped; VoxPoser's voxelization clips to the workspace). Fewer than 20 points -> `ValueError` (upstream raises).
  Detections and the rendered frame are cached per env timestep.
- `normal` of an object = mean over its mask of normals from PCA of the 30 nearest neighbours in the whole-scene cloud sub-sampled every 5th pixel (640 -> 128 px,
  RLBench's camera size), turned toward the camera: the recipe of upstream's `estimate_normals()` (open3d is not in the SPARK venv). Per-pixel normals were tried first and
  were wrong for thin objects (a handle bar seen from above gave the top-surface normal, so 'face the handle' pointed the gripper down); see results/round3/voxposer_debug.md.
- Collision cloud (`get_scene_3d_obs(ignore_robot=True)`): all depth pixels inside the workspace, 1 cm voxels, minus points within 9 cm of the arm/hand
  skeleton (the robot's own link positions from MuJoCo, linearly interpolated: proprioception, no object information). `ignore_grasped_obj` raises (no source).
  Upstream then ignores everything within 15 voxels of the target and of the start (`interfaces._preprocess_avoidance_map`, unchanged).
- Object names/instruction the LLM sees: the instruction is the task's language from the LIBERO-PRO BDDL (as SPARK; `get_task_prompts_for_suite`, only
  `instruction` is used). The `objects = [...]` context of the planner/parse_query_obj LMPs (VoxPoser takes a curated name list per task) is the phrase list from
  `SPARKPlanner().generate_prompts(instruction, agentview image)` (SPARK's phase 1: the planner VLM names the objects it sees), no BDDL object names, no hints.
  Duplicates removed, order kept. `gripper`/`table`/... are VoxPoser's own aliases (`detect` handles them without perception; `table` is the workspace centre at z=0 as upstream).

## Maps, workspace, planner
- Map size 100^3 (upstream config), `target_map_weight 2`, `obstacle_map_weight 1`, `max_steps 300`, savgol, curvature, etc.: all upstream config values unchanged.
- Workspace (world frame, robot looks along +x, agentview looks back along -x so x = back->front, y = left->right in the image, z up, as the prompts assume):
  x in [-0.55, 0.20], y in [-0.40, 0.40] (covers the goal-suite object/cabinet/stove/rack regions of the BDDLs; these were chosen from the BDDL region ranges
  and the trace of an old run, NOT calibrated on a live episode: check `trial_meta['workspace']` in the smoke run);
  z in [table+0.01, table+0.40] where `table` is the most populated 2 mm height bin of the first depth frame (`table_height`), so the table surface is outside the
  collision map and the home end-effector pose (about table+0.27 m) is inside. Resolution about 7.5 mm (x), 8 mm (y), 3.9 mm (z).
- Closed loop: upstream's own mechanism in `interfaces.execute` (`num_waypoints_per_plan`, `max_plan_iter`). Upstream's default is OPEN loop
  (10000 waypoints, 1 iteration; its comment says "only open loop for sim"), which contradicts "closed-loop re-planning", so I set **K = 5 waypoints per plan,
  max 20 plans per `execute()`** (the values vox_research uses for its closed-loop runs, `run_voxposer.py --map-refresh-waypoints 5`). Every plan re-evaluates all
  map functions (new SAM3 detections), the start position and the collision cloud. K is the least-grounded number here: please confirm or give another.
  `test_replans_every_k_waypoints` checks 1 plan at K=10000 and >2 at K=5.
- Velocity map: evaluated, but not used by the controller (as in upstream's RLBench env, where `speed` is ignored).

## Actions (waypoint -> OSC delta actions)
- Waypoint = (xyz, quaternion wxyz, velocity, gripper) from upstream `_path2traj`. `apply_action` calls `motion.move_to_pose` (SPARK's own OSC mover:
  `action[:3] = clip(200*pos_err, -1, 1)`, `action[3:6] = clip(2*axis_angle_err)`) for at most 30 control steps per waypoint, tolerance 1 cm / 0.3 rad (the OSC leaves 0.15-0.25 rad of steady-state rotation error, so 0.08 never triggered), holding the
  current gripper command; waypoints are 1-2 cm apart so 30 steps is a cap, not a target. Upstream's RLBench env blocks until the pose is reached; stalling here just ends the
  waypoint after 30 steps (no IK/joint fallback).
- Rotation default = the current end-effector orientation (rotation map default of upstream, the `grip_site` frame; z points along the fingers as in RLBench's
  approach axis; verify in the smoke run's programs if an LLM-written rotation map is used).
- Gripper: VoxPoser's value 1 = open, 0 = close; initial 1. After the move of the waypoint whose gripper value differs from the current one,
  `motion.gripper_action_hold` runs 60 control steps (open and close, holding the pose; SPARK uses 60 for open and a 300-step closing with telemetry for grasps: I did not
  copy the 300). LIBERO's gripper action is -1 open / +1 close.
- `reset_to_default_pose` = the end-effector pose after the initial settle. Pushing (object-centric `movable`) uses upstream's MPC + `close_gripper`/`move_to_pose`/
  `reset_to_default_pose` through the same mover; the `speed` argument is ignored.

## Known gaps / untested
- Everything that needs the simulator or SAM3 (render, detection, OSC mover, closing the gripper) was NOT run before the first smoke episode (no CPU rendering on
  the login node). CPU tests (`src/spark_bench/tests/test_voxposer_libero.py`, 9 tests, incl. the object-centric push path): backprojection equals SPARK's, plane normals, table plane, `LiberoVoxEnv` on a fake MuJoCo scene (analytic depth render through robosuite's depth decode, camera, table calibration, object cloud and normals, robot skeleton, OSC mover, budget), upstream
  `execute()` on a stub env with K=5 vs open loop, and the whole LMP hierarchy (planner -> composer -> parse_query_obj/get_affordance_map -> execute) with a scripted
  LLM and the real prompts.
- LIBERO_TABLE_Z = -0.025 (SPARK's constant for the punch-through correction) is in a different frame than the 0.9 m table height of this world; I pass it unchanged
  like `redetect_agentview` (it makes that correction inert, same as SPARK).
- `transforms3d` and `plotly` (imported by upstream `utils.py`) are not in the SPARK venv; they are installed under
  `/fs/gamma-projects/FFD3D/Junhui/vox_research/pydeps_py312` (without numpy) and put on `PYTHONPATH` by `run_voxposer.sh`.
