#!/usr/bin/env bash
#SBATCH --job-name=s14-b0all
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-4
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/s14-b0all-%A_%a.log
# B0 (official SPARK, Strict) on dev placements 1000-1003, all 10 libero_goal tasks; records selected_prompts per trial.
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
for T in $((2*SLURM_ARRAY_TASK_ID)) $((2*SLURM_ARRAY_TASK_ID+1)); do
  bash runs/sprint14/run_arm.sh B0 original $T 1000 4 results/sprint14_b0all/task$T $((8430+T)) --dev-placements
done
echo DONE
