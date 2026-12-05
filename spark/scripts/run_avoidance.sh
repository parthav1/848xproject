#!/usr/bin/env bash
# SPARK with / without the dense avoidance map on LIBERO-PRO Goal (perturbation=task), planner = OpenAI GPT.
#
#   export OPENAI_API_KEY=...            # required
#   export SPARK_LLM_MODEL=...           # required: a GPT model that accepts image input and temperature=0
#   bash scripts/run_avoidance.sh TASK [TRIAL_OFFSET] [NUM_TRIALS] [ARMS] [OUT_ROOT]
#
#   TASK          libero_goal task id 0-9 (pick/place tasks: 1 2 3 4 6 8 9)
#   TRIAL_OFFSET  first init state (default 0; development states are 0-24, held-out 25-49)
#   NUM_TRIALS    states to run (default 5)
#   ARMS          space-separated, default "base avoid":
#                   base        SPARK as in the final comparison (--push-servo --iou-dedupe), avoidance off
#                   avoid       base + --avoidance
#                   avoid_np    base + --avoidance --no-avoidance-prompt (planner not told about the slots)
#   OUT_ROOT      default results/avoidance
#
# Run from the root of a SPARK tree that has spark_changes_vs_upstream.patch applied (see docs/AVOIDANCE.md).
# Each arm writes OUT_ROOT/<arm>/task<TASK>/ (the runner's JSON, with trial_meta.avoidance per planned move) and
# OUT_ROOT/<arm>/task<TASK>/maps/ (per-move map + path figures, avoid arms only).
set -euo pipefail
TASK=${1:?task id}
OFF=${2:-0}
N=${3:-5}
ARMS=${4:-base avoid}
OUT_ROOT=${5:-results/avoidance}

source scripts/env.sh
# OpenAI instead of the local vLLM server that env.sh points at.
export SPARK_LLM_BACKEND=openai
export OPENAI_BASE_URL=${SPARK_OPENAI_BASE_URL:-https://api.openai.com/v1}
: "${OPENAI_API_KEY:?set OPENAI_API_KEY}"
: "${SPARK_LLM_MODEL:?set SPARK_LLM_MODEL to the GPT model to plan with}"
# Strict protocol and the motion settings of the final comparison.
export SPARK_NO_ORACLE=1 SPARK_PHRASES_V2=1 SPARK_PICK_REGROUND_GATE_M=0.05 SPARK_MOTION_FIX=1

BASE_FLAGS=(--suite goal --perturbation task --only-task-id "$TASK" --trial-offset "$OFF" --num-trials "$N"
            --push-servo --iou-dedupe)
for arm in $ARMS; do
  out="$OUT_ROOT/$arm/task$TASK"
  mkdir -p "$out"
  case "$arm" in
    base)     extra=() ;;
    avoid)    extra=(--avoidance --avoidance-log-dir "$out/maps") ;;
    avoid_np) extra=(--avoidance --no-avoidance-prompt --avoidance-log-dir "$out/maps") ;;
    *) echo "unknown arm $arm" >&2; exit 2 ;;
  esac
  echo "[run_avoidance] task $TASK states $OFF..$((OFF + N - 1)) arm $arm model $SPARK_LLM_MODEL -> $out"
  python -m spark_bench.run_libero_pro "${BASE_FLAGS[@]}" "${extra[@]}" --output-dir "$out" 2>&1 | tee "$out/log.txt"
done
