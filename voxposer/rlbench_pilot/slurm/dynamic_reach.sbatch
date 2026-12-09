#!/usr/bin/env bash
#SBATCH --job-name=reach-recovery
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --output=dynamic-reach-%j.log
set -eu
cd "${SLURM_SUBMIT_DIR:?}"
out="${1:-results/dynamic-${SLURM_JOB_ID}}"
exec .venv-client/bin/python tools/dynamic_suite.py --output "$out" \
   --workers 2 --seeds 101 102 103 104 105 106 --frame-seeds 101 --scene-attempts 16
