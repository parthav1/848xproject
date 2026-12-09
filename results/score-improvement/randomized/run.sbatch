#!/bin/bash
#SBATCH --job-name=rgbd-randomized
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --array=2,6,7,9
#SBATCH --cpus-per-task=3
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=results/score-improvement/randomized/%A_%a.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the project root}"
task=${SLURM_ARRAY_TASK_ID:?}
source .cache/spark-avoidance-env.sh
export PYTHONPATH="$PWD/.cache/score-improvement-overlay/src:$PYTHONPATH"
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out="results/score-improvement/randomized/task$task"
mkdir -p "$out"
python -m spark_bench.run_libero_pro --suite goal --perturbation task \
  --only-task-id "$task" --visual-skills bowl rack stove --push-servo --iou-dedupe \
  --dev-placements --trial-offset 3100 --num-trials 5 \
  --trace-dir "$out/trace" --output-dir "$out"
