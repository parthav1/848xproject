#!/usr/bin/env bash
#SBATCH --job-name=spark-frontier
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=spark-frontier-%j.log
# One task, one state, both controllers. Only SAM3 and simulation run here.
set -euo pipefail
project=$(cd "${SPARK_FRONTIER_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}" && pwd)
checkout=${SPARK_CHECKOUT:-$project/.cache/spark-upstream}
cd "$checkout"
# The prepared checkout ships this environment setup at scripts/env.sh.
if [[ -f "$project/.cache/spark-env.sh" && "$checkout" == "$project/.cache/spark-upstream" ]]; then
    source "$project/.cache/spark-env.sh"
else
    source scripts/env.sh
fi
py=${SPARK_PYTHON:-python}
export SPARK_LLM_BACKEND=openai_frontier SPARK_LLM_MODEL=gpt-6.2-sol
export SPARK_FRONTIER_PROJECT="$project" SPARK_REQUIRE_PLANNER=1 SPARK_NO_ORACLE=1
export SPARK_PHRASES_V2=1 SPARK_PICK_REGROUND_GATE_M=0.05 SPARK_MOTION_FIX=1
export SPARK_FAST_CLOSE=0 SPARK_IGNORE_DONE=1
unset SPARK_ORACLE_RETRY SPARK_PICK_REGROUND SPARK_SKILLSET SPARK_PICK_INSTANCE_CHECK SPARK_PROMPT
export PYTHONPATH="$checkout/src${PYTHONPATH:+:$PYTHONPATH}"
task=${1:-5}
state=${2:-0}
[[ "$task" =~ ^[0-9]$ && "$state" =~ ^([0-9]|[1-4][0-9])$ ]] || { echo "Expected task 0–9 and state 0–49" >&2; exit 2; }
label="frontier-${SLURM_JOB_ID:-$(date +%s)}-task$task-state$state"
dest="$project/runs/$label"
mkdir -p "$project/runs"
mkdir "$dest"
# Catch missing overlay, simulator dependencies, and inaccessible ledger before inference.
"$py" - <<'PY'
from spark_core.llm import DEFAULT_MODELS
from spark_bench import run_libero_pro
from spark_bench.frontier_openai import MODEL, spend_summary
assert DEFAULT_MODELS.get("openai_frontier") == MODEL
print("Before pilot:", spend_summary(), flush=True)
PY
for arm in stock adapted; do
    export SPARK_FRONTIER_RUN="$label/$arm"
    flags=()
    if [[ "$arm" == adapted ]]; then flags=(--iou-dedupe --push-servo); fi
    "$py" -m spark_bench.run_libero_pro --suite goal --perturbation task \
        --only-task-id "$task" --trial-offset "$state" --num-trials 1 \
        --no-bddl-hints --adaptive-prompts --wrist-verify --relation-bind \
        --post-conditions --verify-placed-mode original "${flags[@]}" \
        --trace-dir "$dest/$arm/trace" --trace-frames 2 \
        --output-dir "$dest/$arm" > "$dest/$arm.log" 2>&1
    "$py" - "$dest/$arm/goal.json" <<'PY'
import json, sys
from spark_bench.frontier_openai import spend_summary
with open(sys.argv[1]) as fp:
    rows = json.load(fp)["perturbations"]["task"]["task_details"]
trials = rows[0].get("trial_meta", []) if len(rows) == 1 else []
if len(trials) != 1 or trials[0].get("planner") != "openai_frontier:gpt-6.2-sol":
    raise SystemExit("No confirmed frontier plan for this trial. See the recorded run before spending more.")
print("Task success:", trials[0]["success"], "usage:", spend_summary(), flush=True)
PY
done
echo "Results: $dest"
