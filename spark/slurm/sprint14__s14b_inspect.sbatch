#!/usr/bin/env bash
#SBATCH --job-name=s14b-inspect
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/s14b-inspect-%j.log
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
# Protocol: inspect ONE dev episode before the 14b batch. Seed 1002 was a no-handle FALLBACK trial that
# in 14a reached only bottom_level=-0.125 (short of the -0.14 open threshold). Fallback ON, verbose.
# Expectation: the hook now seats on the bar and the bottom joint passes -0.14 (success).
OUT=results/sprint14b_inspect/t0_seed1002
rm -rf "$OUT"
bash runs/sprint14/run_arm.sh band original 0 1002 1 "$OUT" 8412 --dev-placements --drawer-band-fallback --verbose
echo INSPECT_DONE
