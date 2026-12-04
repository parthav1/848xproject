#!/usr/bin/env bash
#SBATCH --job-name=r2-pvol
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-5
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r2-pvol-%A_%a.log
# Round 2 place-centre test on FRESH official states 15-24 (never used for tuning; push_control used only t5): b0 vs relation_place vs relation_place+place_centre_volume.
# Pre-registered: t9 improves over 'place'; flat targets (t1,t4,t8) and bowls (t2,t6) do not regress. One run, no re-tuning.
set -euo pipefail
export UV_CACHE_DIR=/fs/gamma-projects/FFD3D/Junhui/.cache/uv
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
TASKS=(9 4 8 1 2 6); T=${TASKS[$SLURM_ARRAY_TASK_ID]}
O=results/round2/pvol; P=$((9800 + 10*T))
bash runs/sprint14/run_arm.sh b0    original $T 15 10 $O/b0/task$T    $((P+0))
bash runs/sprint14/run_arm.sh place original $T 15 10 $O/place/task$T $((P+1)) --relation-place
bash runs/sprint14/run_arm.sh pvol  original $T 15 10 $O/pvol/task$T  $((P+2)) --relation-place --place-centre-volume
echo PVOL_DONE_$T
