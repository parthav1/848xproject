#!/usr/bin/env bash
#SBATCH --job-name=r3-physmore
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-2
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r3-physmore-%A_%a.log
# Round 3: more n for the x0.3 comparison (fresh dev states 1018-1025) and the missing open-loop x1 control (1010-1017).
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
O=results/round3/phys_push
case $SLURM_ARRAY_TASK_ID in
 0) bash runs/sprint14/run_arm.sh ox_f1     original 5 1010 8 $O/open_f1          8910 --dev-placements --push-open-exact ;;
 1) bash runs/sprint14/run_arm.sh ox_f03b   original 5 1018 8 $O/open_f0.3_b      8911 --dev-placements --push-open-exact --phys-friction 0.3 ;;
 2) bash runs/sprint14/run_arm.sh sv_f03b   original 5 1018 8 $O/servo_f0.3_b     8912 --dev-placements --push-servo --phys-friction 0.3 ;;
esac
