#!/usr/bin/env bash
#SBATCH --job-name=r2-deviou
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r2-deviou-%j.log
# Round 2: does the round-1 iou t0 gain reproduce on fresh dev states 1010-1015?
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
bash runs/sprint14/run_arm.sh B0  original 0 1010 6 results/round2/dev_iou/b0/task0  8860 --dev-placements
bash runs/sprint14/run_arm.sh iou original 0 1010 6 results/round2/dev_iou/iou/task0 8861 --dev-placements --iou-dedupe
