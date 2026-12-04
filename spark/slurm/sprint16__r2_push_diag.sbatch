#!/usr/bin/env bash
#SBATCH --job-name=r2-pushdiag
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r2-pushdiag-%j.log
# Round 2 push diagnostic: B0 t5, verbose, dev states 1010-1015 (see [push] aim/tgt lines + GT final cheese xy in terminal_state).
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
bash runs/sprint14/run_arm.sh B0 original 5 1010 6 results/round2/push_diag/b0 8855 --dev-placements --verbose
