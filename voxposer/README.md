# VoxPoser on RLBench

VoxPoser turns a task instruction into Python programs that select objects, construct voxel maps and move the arm. We used RLBench's object masks and CoppeliaSim to study what happens when an object moves, a grasp slips or a later instruction undoes a successful action. We score each episode at the end of the program and also record whether it reached the goal earlier. [Evaluation protocol](EVAL_PROTOCOL.md)

| Experiment | Code and results |
|---|---|
| Open-weight and OpenAI programs, clutter and whole-arm replanning | [Pilot results, recordings and launchers](rlbench_pilot/README.md) |
| Same scenes and motion planner with different generated programs | [Qwen and Claude replays](../planner_study/README.md) |
| Recovery after a dropped or displaced object | [Perturbations](perturbations.py), [recovery policies](recovery.py), [paired evaluations](stage02/) |
| Program verification and repair | [Verifier](verify.py), [comparison scripts](stage01/) |
| Hold or evade a moving obstacle | [Whole-arm collision forecast](h2_decision.py) |

## Run one episode

From the repository root, use the [RLBench pilot setup](rlbench_pilot/README.md#run-on-the-cluster) to install the simulator and Python dependencies. To try a single task with a local model, start its OpenAI-compatible endpoint and run the following on the same host. This example assumes Qwen2.5-Coder-14B-Instruct is served on port 8000 under that name.

```bash
source voxposer/rlbench_pilot/tools/simulator_env.sh
export SIM_PYTHON="$PWD/voxposer/rlbench_pilot/.venv-client/bin/python"
xvfb-run -a -s '-screen 0 1280x1024x24' "$SIM_PYTHON" voxposer/run_voxposer.py \
  --task SlideBlockToTarget --seed 0 --endpoint http://127.0.0.1:8000/v1 \
  --output runs/slide-seed0 --gif
```

For a moving target, use `--task ReachTarget --instruction "touch the target sphere with the gripper" --target-drift --map-refresh-waypoints 5`. The evaluator moves the target 10 cm after the arm travels 5 cm. Add `--stale-target-map` to freeze the first target map for each motion.

The output directory contains the final RLBench condition and any earlier success in `result.json`, the state history in `trajectory.json`, model requests in `llm_requests.json` and, with `--gif`, a recording in `execution.gif`. To execute the saved programs again, pass the absolute episode directory to `--replay`, set `--endpoint none` and choose a new output directory.

## Run a suite on Slurm

The smoke suite runs four tasks on three seeds. The launcher starts vLLM on one GPU and uses committed simulator code. Point `HF_HOME` at a cache containing the pinned 14B weights, or export `HF_HUB_OFFLINE=0` to allow the initial download. `SIM_PYTHON`, `COPPELIASIM_ROOT` and `VLLM_BIN` can point at an existing installation.

```bash
mkdir -p runs/vox-smoke
sbatch --output="$PWD/runs/vox-smoke/slurm-%j.log" voxposer/suite.sbatch \
  "$PWD/runs/vox-smoke" "$PWD/voxposer/suites/e0_smoke.txt"
```

Reusing the same output directory skips finished episodes. The launcher writes the per-episode outcomes to `summary.json` and `summary.txt`.
