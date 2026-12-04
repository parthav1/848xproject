#!/usr/bin/env bash
#SBATCH --job-name=r3-drawer
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-2
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r3-drawer-%A_%a.log
# Round 3: drawer action-effect stress. t0 (open the middle drawer), iou arm, dev states 1010-1017, joint damping added: 0 / 50 / 200 N s/m.
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
O=results/round3/drawer
case $SLURM_ARRAY_TASK_ID in
 0) bash runs/sprint14/run_arm.sh d0   original 0 1010 8 $O/damp0   8900 --dev-placements --iou-dedupe --verbose ;;
 1) bash runs/sprint14/run_arm.sh d50  original 0 1010 8 $O/damp50  8901 --dev-placements --iou-dedupe --verbose --phys-drawer-damping 50 ;;
 2) bash runs/sprint14/run_arm.sh d200 original 0 1010 8 $O/damp200 8902 --dev-placements --iou-dedupe --verbose --phys-drawer-damping 200 ;;
esac
