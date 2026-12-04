#!/usr/bin/env bash
#SBATCH --job-name=s14a-inspect
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/s14a-inspect-%j.log
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
OUT=results/sprint14a_inspect/t0_on
rm -rf "$OUT"
# Protocol: inspect ONE dev episode before the batch. Fallback ON, verbose so the [open_drawer] band/
# cluster line and the terminal drawer-joint state are logged. Uses the canonical run_arm.sh.
bash runs/sprint14/run_arm.sh band original 0 1000 1 "$OUT" 8410 --dev-placements --drawer-band-fallback --verbose
echo INSPECT_DONE
