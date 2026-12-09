# Qwen and Claude planner replay

We selected 12 RLBench episodes from nine tasks, half successes and half failures with Qwen2.5-Coder-14B-Instruct. Claude Sonnet wrote a second set of programs from the same task instructions, object names and VoxPoser prompt templates. It received one attempt and no simulator feedback. We replayed both sets on the same task seeds and scored the last state of each episode. The 12 cases were deliberately balanced, so the scores apply to this comparison. [Cases](instances.json), [planner brief](PLANNER_BRIEF.md), [prompts](prompts/)

| Programs | Final successes | Episodes that reached the goal and then lost it |
|---|---:|---:|
| [Original Qwen](runs/original_replay/exp2_results.json) | 6/12 | 3 |
| [Claude Sonnet](runs/sonnet/exp2_results.json) | 8/12 | 2 |

Claude gained one lamp, one button and one umbrella episode, and lost the wine-bottle episode. Both programs undid the goal on the saucepan lid and sliding block. In the paired images the top row shows Qwen and the bottom row shows Claude. [Lamp](comparisons/LampOff_seed0_p0/keyframes_top_original_bottom_sonnet.png), [wine bottle](comparisons/OpenWineBottle_seed0_p2/keyframes_top_original_bottom_sonnet.png), [programs for the four changed cases](comparisons/)

## Replay the saved programs

Run from the repository root after setting up [VoxPoser and RLBench](../voxposer/README.md#run-one-episode). Each command submits one CPU job that executes all 12 cases on four simulator workers. The programs are already cached. Replaying them uses no model server or API credits. Use a fresh run directory for each submission.

```bash
export SIM_PYTHON="$PWD/voxposer/rlbench_pilot/.venv-client/bin/python"
bash planner_study/scripts/run_batch.sh planner_study/original "$PWD/runs/planner-qwen" 4
bash planner_study/scripts/run_batch.sh planner_study/sonnet_programs "$PWD/runs/planner-sonnet" 4
```

After Slurm finishes, collect the per-episode scores. Each invocation writes `exp2_results.json` to its run directory.

```bash
python3 planner_study/scripts/collect.py runs/planner-qwen
python3 planner_study/scripts/collect.py runs/planner-sonnet
```

The [longer-horizon task screen](h1_long_horizon_screen/REPORT.md) was a separate analysis of 215 Qwen episodes. Only the short rubbish-bin task met the success and phase requirements for a recovery trial.
