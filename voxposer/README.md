# vox_research

VoxPoser in dynamic RLBench scenes: interruption detection, re-observation, value-map and
constraint updates, replanning. RLBench + PyRep + CoppeliaSim 4.1, headless under Xvfb (software
rendering). The LLM is Qwen2.5-Coder-14B-Instruct, BF16, served by vLLM.

Imported from the Codex workdir
`/fs/nexus-projects/AD_dashrecon/world-model-phucnda-wm/robotics_dynamic_checkin` (commit 2617685,
unchanged). Read `EVAL_PROTOCOL.md` before interpreting any result.

## Layout

| path | content |
|---|---|
| `run_voxposer.py` | one VoxPoser + LLM episode; writes `result.json` (outcome taxonomy, timing, sub-tasks, failed arm actions), `trajectory.json`, `language_calls.json`, `llm_requests.json`, `llm_cache/` (program bank), `execution.gif` only with `--gif` |
| `stage01/` | Stage 0/1 tools: `compare_runs.py` (pairwise episode comparison of two run dirs), `list_paraphrases.py` (RLBench descriptions per task/seed), suite builders |
| `eval_taxonomy.py`, `EVAL_PROTOCOL.md` | stopping rules, success/collision definitions, outcome classes |
| `suite.sbatch`, `suites/*.txt` | vLLM server + a resumable list of episodes on one GPU |
| `summarize_runs.py` | outcome counts and per-episode timing for one run dir -> `summary.json` |
| `voxposer_src/` | VoxPoser `src/` (upstream e3a4c9e) with small changes: Qwen chat routing, map refresh/event/frozen-map options, wrist re-observation hook |
| `program_trace.py`, `recovery.py` | H1: program recorder + dependency trace + dry-run effect inference + map caching; recovery methods `--method ours / ours_boundary / b1 / b2 / b3 / b4a / b4b` (needs `--map-refresh-waypoints 5`), writes `decisions.jsonl`, `program_trace.json` |
| `perturbations.py`, `recovery_metrics.py` | evaluator-only after-grasp events (`--perturb slip`, `--perturb move:<obj>:<dx>:<dy>[:<scene obj>...]`); per-episode recovery metrics (`python recovery_metrics.py <run_dir>`) |
| `h2_decision.py`, `test_h2_decision.py`, `test_h2_sim.py` | H2: whole-arm, time-aware go / hold / evade with hold risk (ghost-robot swept volume vs constant-velocity forecast of oracle boxes, OMPL evade candidates). `H2` implements recovery.NoH2's assess/execute contract for the T2 tier; challenges/h2 (branch h2) uses the same `decide` in E4a |
| `effect_model.py` | effect vocabulary and rules (holding / over), task goals, reference static undo check; shared by H1 and program verification |
| `verify.py`, `test_verify.py` | pre-execution verification (decisions.md 23): dry run of the whole program on the initial observation, checks syntax / api / dry_run / undo / goal / ground, repair and self-refine loops; `run_voxposer.py --verify check|abort|repair|selfrefine` (+ `--replay-live-misses`); offline table `stage01/verify_offline.py`, paired conditions `stage01/verify_conditions.py`, `stage01/verify_breakdown.py`, suites `stage01/make_verify_suite.py` |
| `fake_voxposer.py`, `test_program_trace.py`, `test_recovery.py` | offline tests: recorded programs through the real LMPs in a box world (plain python) |
| `perturbations.py` (FamilyInjector), `stage02/` | E2 paired perturbation families (`--family <name>:<A|B>`, `--family-oracle`), chained into the step callback and before each gripper action; suite builder `make_e2_suite.py`, table/validity/retention `e2_table.py`, CPU sim job `sim.sbatch` |
| `path_adapter.py`, `event_map.py`, `recovery_policy.py` | duplicate-waypoint path fix, event-triggered target map, rule-based recovery selector |
| `challenges/` | oracle-geometry dynamic-obstacle banks and policies (no LLM): `v2/` moving obstacle, `v3/` repair, retreat/timing/hold banks, feasible-case construction, `online_initial_route.py` |
| `research/` | diagnostics (visibility, lid/camera alignment, fiducial, attachment, proprioception) and HTML notes |
| `test_*.py` | `test_eval_taxonomy.py`, `test_path_adapter.py`, `test_recovery_policy.py` (plain python); `test_rgb_new_object.py`, `test_contact_after_obstacle_update.py` (need the simulator, see below) |
| `monitor.py`, `collect_status.py`, `advance_experiments.py`, `reconcile_pilot.py`, `audit_qwen_results.py` | legacy. They scan the old layout (`qwen_results/<job>/...`), not `runs/` |
| `runs/` (gitignored) | all new outputs: `runs/<date>_<name>[_<jobid>]/`, Slurm logs in `runs/slurm/` |

## Historical results (not copied, read-only)

These are under the Codex workdir above: `qwen_results/`, `qwen_reruns/`, `challenges/*results*`,
`challenges/v2/results`, `challenges/v3/results`, `research/*results*`, and `experiment_status.json`
plus `model_results.html`. They were produced by the old runner, which stopped at the first RLBench
success and has no `outcome` field. Some sbatch files read inputs from there through `$HIST`: the
moving-obstacle `scene.json` (`challenges/v2/results/8575481`), and the path and feasible banks
(`challenges/native_path_results/8578662`, `challenges/feasible_results/8578785`). Do not write
anything to `/fs/nexus-projects` (99% full) or `/path/to/scratch` (full).

## Environments

- Sim/VoxPoser (python 3.10, RLBench 1.2.0, PyRep 4.1.0.3, openai 0.28.1):
  `/fs/gamma-projects/FFD3D/Junhui/.pixi/envs/default/bin/python`. Every sim command needs:
  ```bash
  export COPPELIASIM_ROOT=/fs/gamma-projects/FFD3D/Junhui/CoppeliaSim
  export LD_LIBRARY_PATH="$COPPELIASIM_ROOT:${LD_LIBRARY_PATH:-}"
  export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT"
  xvfb-run -a -s '-screen 0 1280x1024x24' <python> ...
  ```
  `pixi shell` in `/fs/gamma-projects/FFD3D/Junhui` sets the same variables. Setup notes:
  `/fs/gamma-projects/FFD3D/Junhui/README.md`.
- vLLM: `/fs/gamma-projects/FFD3D/Junhui/vllm/.pixi/envs/default/bin/vllm`. Weights: `HF_HOME=` the
  Codex `model_cache/` (Qwen/Qwen2.5-Coder-14B-Instruct, revision aedcc2d4), with `HF_HUB_OFFLINE=1`.
  Do not download a second copy. BF16 14B needs about 30 GB: L40S, A6000 or B200 (not A5000).
- Sim-only jobs need no GPU: a CPU job on `gamma` (2-4 CPUs, 8-16 GB) is enough.

## Run one episode

The LLM endpoint must be up (see `suite.sbatch` for the serve command):

```bash
mkdir -p runs/20261126_try && cd runs/20261126_try
xvfb-run -a -s '-screen 0 1280x1024x24' $PY -u ../../run_voxposer.py --task SlideBlockToTarget --seed 0 \
  --endpoint http://127.0.0.1:<port>/v1 --output SlideBlockToTarget_seed0
```

Dynamic case: `--task ReachTarget --instruction "touch the target sphere with the gripper"
--map-refresh-waypoints 5 --target-drift`. The target moves 10 cm along y once the tip has
progressed 5 cm. This is an evaluator-only event that the LLM is not told about. Other options:
`--stale-target-map`, `--event-target-map`, `--view-pilot front|switch`, `--timeout-s`.

## Run a suite

```bash
mkdir -p runs/slurm
RUN=$PWD/runs/$(date +%Y%m%d)_mysuite
for g in gpu:l40s:1 gpu:rtxa6000:1 gpu:b200:1; do sbatch --gres=$g suite.sbatch $RUN suites/e2e_small.txt; done
```

Optional third argument: number of parallel sim workers sharing the one vLLM server. Replay
(program-bank) suites need no GPU: `LLM=none sbatch --gres=none --partition=gamma ... suite.sbatch $RUN list.txt 4`
with `--replay <live episode dir>` in every line. `REPO=<worktree>` runs another worktree's HEAD.

The first job to start cancels its pending copies (same job name). Each job copies the committed code
to `$RUN/code_<jobid>` (`git archive HEAD`, plus `git_state.txt`), so commit before submitting. Editing
the repo does not affect running jobs. Episodes that already have `result.json` are skipped: resubmit
with the same `$RUN` to continue a suite that hit the 1 h limit. Per episode it writes
`<name>/{result.json, program.log, exit_code.txt, wall_s.txt}`. Per job it writes
`server_<job>.log`, `models_<job>.json` and `server_dtype_<job>.txt`, which hold the model id and dtype
as logged by vLLM. At the end it writes `summary.json` and `summary.txt`
(`python summarize_runs.py $RUN`).
