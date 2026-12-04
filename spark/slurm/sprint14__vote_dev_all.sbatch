#!/usr/bin/env bash
#SBATCH --job-name=s14-vote
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-4
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/s14-vote-%A_%a.log
# arm: no adaptive prompts + vote-places (phrase consensus binding of the place object)
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
for T in $((2*SLURM_ARRAY_TASK_ID)) $((2*SLURM_ARRAY_TASK_ID+1)); do
  bash runs/sprint14/run_arm.sh vote original $T 1000 4 results/sprint14_vote/task$T $((8490+T)) --dev-placements --no-adaptive-prompts --vote-places
done
echo DONE
