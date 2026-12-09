#!/bin/bash
#SBATCH --job-name=spark-rgbd
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --array=0-4
#SBATCH --cpus-per-task=3
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=runs/visual-skill-logs/%A_%a.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the project root}"
source .cache/spark-avoidance-env.sh
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ ${1:-} == --native-suite ]]; then
    # Run the same four skills through SPARK's standard benchmark entry point.
    # Select the five matching benchmark task IDs with --array=2,4,6,7,9.
    task=$SLURM_ARRAY_TASK_ID
    case "$task" in 2|4|6|7|9) ;; *) echo "No registered skill for task $task" >&2; exit 2;; esac
    export PYTHONPATH="${SPARK_EVAL_SRC:-$PWD/.cache/score-improvement-overlay/src}:$PYTHONPATH"
    export OPENAI_BASE_URL=http://127.0.0.1:1/v1 OPENAI_API_KEY=EMPTY
    exec python -m spark_bench.run_libero_pro --suite goal --perturbation task --num-trials 25 \
        --trial-offset 25 --only-task-id "$task" --no-bddl-hints --adaptive-prompts --wrist-verify \
        --relation-bind --post-conditions --verify-placed-mode original --push-servo --iou-dedupe \
        --visual-skills bowl plate_drawer stove rack --output-dir "${2:?output directory}/task$task"
fi
if [[ ${1:-} == --manifest ]]; then
    # With --array=0-24, each row of the manifest gets five disjoint state shards.
    row=$((SLURM_ARRAY_TASK_ID / 5 + 1))
    read -r task policy_sha < <(sed -n "${row}p" "${2:?frozen task and fingerprint manifest}")
    shard=$((SLURM_ARRAY_TASK_ID % 5))
else
    task=${1:?LIBERO task number}
    policy_sha=${2:?frozen fingerprint}
    shard=$SLURM_ARRAY_TASK_ID
fi
out=${3:?episode output directory}
first=$((25 + 5 * shard))
states=("$first" "$((first+1))" "$((first+2))" "$((first+3))" "$((first+4))")
python spark/scripts/eval_visual_skill.py --task "$task" --states "${states[@]}" \
    --output "$out" --expected-sha "$policy_sha" --frames 25
