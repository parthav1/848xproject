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
# Protocol: inspect ONE dev episode of the dominant PLACEMENT failure (task2, put wine bottle on bowl,
# 0/4 in b0all; bottle ends ~8 cm -x of the correctly-bound bowl). B0, verbose, dev placement seed 1000.
# Read-only diagnostic: no code change. Looking for the place-target xy vs where the bottle base lands.
OUT=results/sprint14_place_inspect/task2_seed1000
rm -rf "$OUT"
bash runs/sprint14/run_arm.sh B0 original 2 1000 1 "$OUT" 8460 --dev-placements --verbose
echo INSPECT_DONE
