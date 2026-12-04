#!/usr/bin/env bash
#SBATCH --job-name=s14a-dev
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-1
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/s14a-dev-%A_%a.log
# Sprint 14a dev A/B on t0 (open the bottom drawer): dev placements, seeds 1000-1009.
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then ARM=B0; FLAGS=(--dev-placements); else ARM=band; FLAGS=(--dev-placements --drawer-band-fallback); fi
OUT=results/sprint14a_dev/$ARM
bash runs/sprint14/run_arm.sh $ARM original 0 1000 10 "$OUT" $((8400+SLURM_ARRAY_TASK_ID)) "${FLAGS[@]}"
echo DEV_DONE
