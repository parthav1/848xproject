#!/usr/bin/env bash
#SBATCH --job-name=r3-base-voxposer
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-49
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r3-base-voxposer-%A_%a.log
# Round 3 baseline: VoxPoser (LLM value maps + greedy planner + closed-loop re-planning) ONCE on the official states 25-49,
# all 10 libero_goal tasks (perturbation=task), same planner LLM and perception as r3_base_spark.sbatch.
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
I=$SLURM_ARRAY_TASK_ID; T=$((I/5)); C=$((I%5)); OFF=$((25+5*C))   # 10 tasks x 5 chunks of 5 states (a timeout loses at most 5 episodes)
bash /fs/gamma-projects/FFD3D/Junhui/spark_research/runs/sprint16/run_voxposer.sh $T $OFF 5 results/round3/baseline_voxposer/task${T}_c$C $((9300+I))
