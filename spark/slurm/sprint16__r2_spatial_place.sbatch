#!/usr/bin/env bash
#SBATCH --job-name=r2-spplace
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-1
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r2-spplace-%A_%a.log
# Mini cross-dataset test: spatial t5 (bowl-from-cookie-box onto plate; full sequence runs but fails = relation/placement failure) with B0 vs --relation-place, dev states 1000-1005.
# Prediction (stated before running): if the release-height effect found on goal generalises to a flat container (plate), place > B0 here; if it only helps goal t4/t8, no change. Reject 'generalises' if place <= B0.
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
export SUITE=spatial
if [ $SLURM_ARRAY_TASK_ID = 0 ]; then
  bash runs/sprint14/run_arm_suite.sh B0 original 5 1000 6 results/round2/spatial_place/b0 8960 --dev-placements
else
  bash runs/sprint14/run_arm_suite.sh place original 5 1000 6 results/round2/spatial_place/place 8961 --dev-placements --relation-place
fi
