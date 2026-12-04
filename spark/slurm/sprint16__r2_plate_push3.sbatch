#!/usr/bin/env bash
#SBATCH --job-name=r2-plate-push3
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r2-plate-push3-%j.log
# Cross-object push test: libero_goal position-swap t5 = "Push the plate to the front of the stove" (plate drag branch), fresh official states 5-14.
set -euo pipefail
export UV_CACHE_DIR=/fs/gamma-projects/FFD3D/Junhui/.cache/uv
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
SUITE=goal PERT=position bash runs/sprint16/run_arm_pert.sh push3 original 5 5 10 results/round2/plate/push3 9700 --push-servo
