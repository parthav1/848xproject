#!/usr/bin/env bash
#SBATCH --job-name=r2-suiteb0
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-9
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r2-suiteb0-%A_%a.log
# Round 2 mini survey: B0 (official SPARK strict) on suites spatial and object, perturbation 'task', 3 dev states (1000-1002) x all 10 tasks.
# Purpose: find where relation/placement/termination failures live outside libero_goal, to pick a second skill/dataset honestly.
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
I=$SLURM_ARRAY_TASK_ID
SUITES=(spatial object); export SUITE=${SUITES[$((I/5))]}
for T in $((2*(I%5))) $((2*(I%5)+1)); do
  bash runs/sprint14/run_arm_suite.sh B0 original $T 1000 3 results/round2/survey/$SUITE/b0/task$T $((9500+100*(I/5)+T)) --dev-placements
done
echo DONE
