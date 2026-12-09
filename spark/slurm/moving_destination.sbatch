#!/usr/bin/env bash
#SBATCH --job-name=spark-moving
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=38G
#SBATCH --time=02:00:00
#SBATCH --output=runs/moving-destination/%A_%a.log
set -euo pipefail
project=${SLURM_SUBMIT_DIR:?submit from the moving-destination checkout}
base=${SPARK_MOVING_RUNTIME:-$project/../848x}
source "$base/.cache/spark-avoidance-env.sh"
export SPARK_LLM_BACKEND=openai_frontier SPARK_LLM_MODEL=gpt-6.2-sol SPARK_FRONTIER_BUDGET=moving
export SPARK_FRONTIER_PROJECT="$base" SPARK_NO_ORACLE=1 SPARK_REQUIRE_PLANNER=1
export SPARK_FOLLOW_RETARGET=1 SPARK_IGNORE_DONE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cd "$project"
if [[ " $* " == *" --split confirm "* ]]; then
    sha256sum --quiet -c results/moving-destination/frozen-source.sha256
fi
runtime=$(mktemp -d "${TMPDIR:-/tmp}/moving-src-XXXXXXXX")
cp -a "$base/.cache/spark-score-141/src" "$runtime/src"
cp -a "$project/spark/src/." "$runtime/src/"
export PYTHONPATH="$runtime/src:$base/.cache/spark-upstream/third_party/sam3:$base/.cache/spark-upstream/third_party/LIBERO"
cd "$project"
exec python -u spark/scripts/moving_destination.py "$@" --case-index "${SLURM_ARRAY_TASK_ID:-0}"
