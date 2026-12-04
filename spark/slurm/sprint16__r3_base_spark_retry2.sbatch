#!/usr/bin/env bash
#SBATCH --job-name=r3-base-spark2
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r3-base-spark2-%A_%a.log
# Round 3 baseline: SPARK (B0 = official SPARK strict, no flags) ONCE on the unseen official states 25-49, all 10 libero_goal tasks (perturbation=task). Only counts are read until the final comparison (no failure inspection, design must not depend on these states).
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
T=$SLURM_ARRAY_TASK_ID
bash runs/sprint14/run_arm.sh B0 original $T 25 25 results/round3/baseline_spark/task$T $((9500+T))
