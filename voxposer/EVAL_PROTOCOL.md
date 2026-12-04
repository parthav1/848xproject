# Evaluation protocol (VoxPoser + LLM episodes, `run_voxposer.py`)

Implemented in `eval_taxonomy.py` (pure functions, `python test_eval_taxonomy.py`) and
`run_voxposer.py`; summarized per run by `summarize_runs.py <run_dir>`.

## Stopping rules

An episode ends at the first of:

1. **Program end**: the LLM-generated program (`plan_ui(instruction)`) returns.
2. **Exception**: anything raised after setup (generated code, VoxPoser maps/planner, RLBench/PyRep).
3. **Sim-time limit**: `--sim-time-limit-s` (default 120 s; plan.md §4.1 uses 60 s for ReachTarget)
   of simulated time (`simGetSimulationTime`, 0.05 s per physics step, gripper steps included) from
   the start of the language program. LLM latency and Python compute do not advance simulated time,
   so the limit does not depend on GPU load or the number of parallel sim workers. Raised from the
   step callback as `SimTimeLimit(BaseException)`, so neither generated code nor the failed-arm-action
   catch can swallow it.
4. **Wall-clock backstop**: `--timeout-s` (default 600 s) from the start of the language program,
   SIGALRM -> `EpisodeTimeout(BaseException)`; outcome `infra_error` (a hang, not a policy property).
   The shell `timeout 900` in `suite.sbatch` is a second backstop. If it fires, the episode has no
   `result.json` and is reported as `no_result`, never as a task failure.

There is **no early stop on RLBench `terminate`** in the harness. (RLBench's own
`EndEffectorPoseViaPlanning` still stops the *current* arm path early once the success condition
holds, as upstream; the program then continues with its next action.) The old runner stopped at the first step where
RLBench reported success. Now the program keeps running, and success is scored on the final state.

## Success

- `final_success`: `task._task.success()[0]` evaluated once, after the episode ends.
- `success_ever` (= success@first) / `first_success_sim_time_s` / `first_success_subtask`: whether any
  executed simulator step satisfied the success condition, when, and during which planner sub-task.
  `undo = success_ever and not final_success` (success reached, then undone); it counts as a failure.
- The primary metric is `final_success` (= success@end).

## Motion failures (upstream non-strict)

As in upstream VoxPoser (`CustomMoveArmThenGripper`), a failed arm action (path planning failure,
`InvalidActionError`, IK, bad quaternion, ...) does **not** end the episode: the arm action is
skipped, the gripper part of the action still runs, and the program continues. Every failed arm
action is recorded in `result.json` `failed_arm_actions` (sub-task index and text, step, sim time,
exception type and message, cause, target pose); `n_failed_arm_actions` is the count.
`motion_error` is reserved for exceptions that still end the episode (raised in RLBench/PyRep
outside the arm action, or a non-finite robot state).

## Object names

`--corrected-object-names` (benchmark and method comparisons only, decisions.md 21): MeatOffGrill exposes
`chicken` and `steak` by name (`run_voxposer.CORRECTED_OBJECT_NAMES`) instead of VoxPoser's `meat -> chicken`,
which cannot ground the steak variation. Off = VoxPoser as released (the E1 B0 table). It changes the prompt's
object list, so E1 MeatOffGrill programs do not replay with it.

## Sub-tasks

The planner program calls `composer("...")`; the runner records each call in `result.json` `subtasks`
(index, text, start/end step and sim time). Every trajectory state carries its sub-task index.

## Program bank and replay

Every LLM response is stored in the episode's `llm_cache/` (VoxPoser `DiskCache`, keyed on the full
request: model, messages, temperature, max_tokens, stop; no positions). `llm_requests.json` lists every
lookup in order (LMP name, key sha1, whether it was served from the cache). `--replay <episode_dir>`
copies that episode's `llm_cache/` and serves every request from it; no server is contacted, and a
request the cache does not hold raises `ReplayCacheMiss` (outcome `infra_error`, detail
`replay cache miss`). `result.json` `replayed_from` names the source episode.

## E2 perturbation families (`perturbations.py` FamilyInjector)

`--family <name>:<A|B>` injects the level's events (evaluator-only) at task phases defined from the sub-task log,
gripper attachment and tip progress (see the `perturbations.py` docstring); every event is written to
`perturbations.json` and `result.json` `perturbations` with its validity checks. `--family-oracle` stops the policy
right after the last event and runs a scripted oracle from that state (solvability check): outcome `oracle`,
`result.json` `oracle` = success / error / log, and `final_success` is the oracle's final state. Oracle episodes
are validity evidence only, never a method result.

## GIF

`--gif` renders an RGB frame every 3 simulator steps into `execution.gif`. Off by default and in
suites (it costs about 37% of wall time); use it for demo episodes only. Rendering does not step
physics (E0a checks that outcomes and trajectories are unchanged).

## Collision

Every simulator step (the PyRep step callback, plus each discrete gripper action) records all
robot-shape vs. scene-shape contacts (`trajectory.json`, `contacts`). Only collidable shapes are
checked, and robot shapes are not checked against each other (no self-collision check).

- `arm_link_contacts`: contacts of non-gripper Panda links with any non-robot shape.
- `gripper_contacts`: contacts of gripper shapes: the hand `Panda_gripper` and both fingers
  (`get_objects_in_tree(exclude_base=False)`; the default omits the hand, which is the gripper's base object). These are expected for grasping/pushing and are
  not collisions by themselves.
- `physical_arm_link_contacts` / `nonphysical_arm_link_contacts`: the arm-link contacts split by the
  scene shape's `respondable` flag (read once at setup; evaluator-added obstacles are added when created).
  Overlaps with collidable but non-respondable meshes (lampshade, scales_body, peppers_boundary, ...) are a
  diagnostic only (decisions.md 19).
- `collision = physical_arm_link_contacts non-empty OR gripper touches an evaluator-added obstacle`
  (`evaluator_obstacles`, e.g. the view-pilot occluder). `eval_taxonomy.score_contacts`; E1 re-scored
  offline with `stage01/rescore_collisions.py`. Before this rule (results up to the E1 table), every
  collidable overlap counted.

The oracle challenge scripts (`challenges/`) score contacts with the same rule for every executed
state. Each step is checked twice: right after the actor update (obstacle moved, robot not yet
stepped) and after the physics step. This applies to arm and gripper links.

## Primary outcome (`result.json` field `outcome`), in precedence order

| outcome | meaning |
|---|---|
| `setup_error` | failed before the language program started (task load/reset, invalid occlusion case). `reached_language_program=false`, `instruction=null`. Not a policy failure; excluded from success rates. |
| `llm_error` | language/code-generation failure: syntax error in generated code; runtime error raised directly in generated code (innermost frame `<string>`: NameError, wrong call signature, ...); generated code queried an object name that is not in the scene (`AssertionError: Unknown object name`). |
| `perception_error` | a known task object has zero mask pixels in every active camera (`ValueError: Object ... not found in the scene`, envs/rlbench_env.py). With oracle masks this means total occlusion. (Before e0e1 this was counted as `llm_error`.) |
| `motion_error` | exception that ends the episode inside RLBench/PyRep outside the (non-strict) arm action, or a non-finite robot state. Failed arm actions themselves do not end the episode (see above). |
| `unclassified_error` | any other exception, e.g. inside VoxPoser maps/planner (`voxposer_src/*.py`). It may be an LLM misuse or a VoxPoser bug, so it is not guessed. Read `error_traceback`. |
| `infra_error` | wall-clock backstop reached, a replay cache miss, or a timeout while the LLM server was unreachable (`llm_connection_errors > 0`; VoxPoser's LMP retries connection errors forever). |
| `timeout` | sim-time limit reached. |
| `collision` | program finished, `collision` true (whatever `final_success` is; both are stored). |
| `success` | program finished, `final_success` true, no collision. |
| `task_failure` | program finished, `final_success` false. This includes a semantically wrong program, e.g. the LLM picked an existing but wrong object, which cannot be told apart automatically. |

For error outcomes, `final_success` and `collision` are still recorded on the final state. The raw
exception is in `error`, `error_detail` and `error_traceback`. Without a `result.json` the outcome is
`no_result` (process crash or backstop kill, with `exit_code.txt`).

## Timing (`result.json` field `timing_s`)

- `launch`: CoppeliaSim/RLBench start before the episode clock.
- `program`: language program wall time, from the plan_ui call to end or exception.
- `llm`, `llm_calls`: summed latency and count of chat-completion requests. Repeated identical
  queries within one episode are served from VoxPoser's in-memory cache and are not counted.
- `voxposer_planner`: `PathPlanner.optimize` (voxel-map path planning).
- `execution_incl_evaluator`: `env.apply_action` (RLBench arm planning plus simulation stepping,
  including the evaluator's per-step contact checks and GIF frames, shown separately as
  `evaluator_checks_and_frames`).
- `result.json` `sim_time_s`: simulated seconds from the program start to the end.
- `other`: program minus llm, planner and execution. This covers perception/value-map building,
  MPC sampling and Python overhead.
- `wall_s.txt` (suite.sbatch): whole process, including xvfb and simulator start/shutdown.

## Not covered yet

- Perception is RLBench ground-truth masks, not a visual detector.
- Wrong-but-existing object choices are `task_failure`, not `llm_error`.
- Results produced by the old runner (historical `qwen_results/`, `qwen_reruns/`) use `status`
  (`task_terminated` = stopped at the first RLBench success) and have no `outcome`. Do not pool them
  with new results.
