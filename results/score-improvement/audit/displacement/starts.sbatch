#!/bin/bash
#SBATCH --job-name=rgbd-starts
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --array=2,4,6,7,9
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=results/score-improvement/audit/displacement/%A_%a.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from repository root}"
source .cache/spark-avoidance-env.sh
export PYTHONPATH="$PWD/.cache/score-improvement-overlay/src:$PYTHONPATH"
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python results/score-improvement/audit/displacement/measure.py --task "$SLURM_ARRAY_TASK_ID"
