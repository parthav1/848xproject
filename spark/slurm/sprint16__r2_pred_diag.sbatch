#!/usr/bin/env bash
#SBATCH --job-name=r2-preddiag
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r2-preddiag-%j.log
# Predicate-quality diagnostic: B0 push (open loop, unchanged actions) + logging of geom/VLM/sim predicates every 5 cm, t5 dev states 1010-1015.
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
bash runs/sprint14/run_arm.sh diag original 5 1010 6 results/round2/pred_diag2/b0 8873 --dev-placements --push-pred-diag
