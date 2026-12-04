#!/usr/bin/env bash
#SBATCH --job-name=r2-devplace
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-5
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r2-devplace-%A_%a.log
# Round 2 dev A/B on FRESH dev states 1010-1015 (never used before): B0 / ee-servo (--relation-place) / object-servo
# (--relation-place --object-servo), place tasks t1 t2 t4 t6 t8 t9. Same states+config per arm; only flags differ.
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
TASKS=(1 2 4 6 8 9)
T=${TASKS[$SLURM_ARRAY_TASK_ID]}
P=$((8800 + 10*T))
O=results/round2/dev_place
bash runs/sprint14/run_arm.sh B0  original $T 1010 6 $O/b0/task$T  $((P+0)) --dev-placements
bash runs/sprint14/run_arm.sh ee  original $T 1010 6 $O/ee/task$T  $((P+1)) --dev-placements --relation-place
bash runs/sprint14/run_arm.sh obj original $T 1010 6 $O/obj/task$T $((P+2)) --dev-placements --relation-place --object-servo
echo DONE_$T
