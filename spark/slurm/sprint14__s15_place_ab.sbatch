#!/usr/bin/env bash
#SBATCH --job-name=s15-relp
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-3
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/s15-relp-%A_%a.log
# Sprint 15 dev eval: the --relation-place arm on every PLACE task, dev seeds 1000-1003. The B0 baseline
# for the SAME seeds/config already exists in results/sprint14_b0all (B0, --dev-placements), so this runs
# only the relp arm and the comparison is against that (identical placements). Place tasks:
#   t1 plate-on-stove (B0 4/4), t2/t6 bottle-on-bowl (0/8), t3 drawer-inside (4/4), t4 plate-on-drawer (3/4),
#   t8 bottle-on-plate (3/4), t9 cream-cheese-on-rack (0/4). t1,t3,t8,t4 are the no-regression guards.
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
TASKS=(1 2 3 4 6 8 9)
I=$SLURM_ARRAY_TASK_ID
for K in $((2*I)) $((2*I+1)); do
  [ $K -lt ${#TASKS[@]} ] || continue
  T=${TASKS[$K]}
  bash runs/sprint14/run_arm.sh relp original $T 1000 4 results/sprint15_ab/relp/task$T $((8520+T)) --dev-placements --relation-place
done
echo DONE
