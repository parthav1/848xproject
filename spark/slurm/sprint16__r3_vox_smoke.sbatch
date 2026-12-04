#!/usr/bin/env bash
#SBATCH --job-name=r3-vox-smoke
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r3-vox-smoke-%j.log
# Smoke test of the VoxPoser baseline: ONE episode, task 0, official state 25 (not a result).
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
bash /fs/gamma-projects/FFD3D/Junhui/spark_research/runs/sprint16/run_voxposer.sh 0 25 1 results/round3/baseline_voxposer_smoke/task0 9190
