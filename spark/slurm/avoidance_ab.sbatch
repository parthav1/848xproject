#!/usr/bin/env bash
# Avoidance A/B: SPARK (final-comparison flags) with vs without --avoidance, planner = OpenAI GPT, LIBERO-PRO Goal
# (perturbation=task), one array index per task, both arms on the SAME states. Development states 0-4 by default
# (OFF/N to change; keep the held-out 25-49 for the final comparison).
#
#   sbatch --array=1,2,8,9 spark/slurm/avoidance_ab.sbatch
#
# Run from the project root. The prepared checkout and shared GPT ledger are described in docs/AVOIDANCE.md.
#SBATCH --job-name=avoid-ab
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=avoid-ab-%A_%a.log
set -euo pipefail
project=$(cd "${SPARK_FRONTIER_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)
if [[ -n ${SPARK_CHECKOUT:-} ]]; then
    cd "$SPARK_CHECKOUT"
    source scripts/env.sh
else
    source "$project/.cache/spark-avoidance-env.sh"
    cd "$SPARK_ROOT"
fi
export SPARK_FRONTIER_PROJECT="$project" SPARK_FRONTIER_BUDGET=avoidance
export SPARK_LLM_MODEL=gpt-6.2-sol SPARK_LLM_BACKEND=openai_frontier SPARK_REQUIRE_PLANNER=1
export SPARK_NO_ORACLE=1 SPARK_FAST_CLOSE=0 SPARK_IGNORE_DONE=1
export SPARK_PER_STATE_OUTPUT=1 SPARK_TRACE_STRIDE=${SPARK_TRACE_STRIDE:-5}
export SPARK_AVOIDANCE_SCENE=${SCENE:-standard}
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
unset SPARK_ORACLE_RETRY SPARK_PICK_REGROUND SPARK_SKILLSET SPARK_PICK_INSTANCE_CHECK SPARK_PROMPT
task=${SLURM_ARRAY_TASK_ID:?supply one array index per LIBERO task}
off=${OFF:-0}
n=${N:-5}
[[ $off =~ ^[0-9]+$ && $n =~ ^[1-9][0-9]*$ ]] && ((off+n <= 50)) || { echo 'Expected a valid LIBERO state range' >&2; exit 2; }
case "$SPARK_AVOIDANCE_SCENE" in
    standard) ;;
    clutter) [[ "$task" == 1 ]] || { echo 'Clutter fixture requires task 1' >&2; exit 2; } ;;
    *) echo 'SCENE must be standard or clutter' >&2; exit 2 ;;
esac
out=${OUT_ROOT:-$project/runs/avoidance-gpt-v1/$SPARK_AVOIDANCE_SCENE}
python -m spark_bench.frontier_openai --costs
# Keep a private copy so an edit on the shared filesystem cannot change a running bash loop.
wrapper=$(mktemp "${TMPDIR:-/tmp}/spark-avoidance-${SLURM_JOB_ID:-local}-XXXXXXXX")
trap 'rm -f "$wrapper"' EXIT
cp "$project/spark/scripts/run_avoidance.sh" "$wrapper"
for ((state=off; state<off+n; state++)); do
    bash "$wrapper" "$task" "$state" 1 "${ARMS:-base avoid}" "$out"
done
