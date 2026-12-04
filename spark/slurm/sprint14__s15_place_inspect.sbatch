#!/usr/bin/env bash
#SBATCH --job-name=s15-inspect
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/s15-inspect-%j.log
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
# Protocol: ONE verbose dev episode with the Sprint 15 placement controller before any batch.
# task2 (put wine bottle on bowl), dev seed 1000 -- the Entry 7 case that landed the bottle ~4 cm short.
# Expect: [relation_place] logs the bowl support centre + centring loop; the bottle lands within the bowl.
OUT=results/sprint15_inspect/task2_seed1000
rm -rf "$OUT"
bash runs/sprint14/run_arm.sh relp original 2 1000 1 "$OUT" 8470 --dev-placements --relation-place --verbose
echo INSPECT_DONE
