#!/usr/bin/env bash
#SBATCH --job-name=s14-pinspect
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/s14-pinspect-%j.log
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
OUT=results/sprint14_pinspect2
rm -rf "$OUT"
# B0 (no fallback), failing dev placement seed 1002: log the adaptive-prompt selection
bash runs/sprint14/run_arm.sh B0 original 0 1002 2 "$OUT" 8421 --dev-placements --verbose
echo DONE
