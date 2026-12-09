#!/usr/bin/env bash
#SBATCH --job-name=spark-placement
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
set -euo pipefail

PHASE=${1:?use baseline, placement, or dynamic}
RUNTIME=${SPARK_RUNTIME:?set SPARK_RUNTIME to the prepared upstream SPARK checkout}
OUT_ROOT=${OUT_ROOT:-"$SLURM_SUBMIT_DIR/results/placement_eval"}
OFF=${OFF:-25}
N=${N:-25}
MOVE_CM=${MOVE_CM:-6}
I=${SLURM_ARRAY_TASK_ID:?submit as a Slurm array}
TASKS=(2 6 9)
PLACEMENT=(geometry controlled)
case "$PHASE" in
  baseline)
    (( I >= 0 && I < 20 )) || exit 2
    ARMS=(spark ours)
    ARM=${ARMS[I / 10]}
    TASK=$(( I % 10 ))
    MODE=original
    EXTRA=()
    ;;
  placement)
    (( I >= 0 && I < 6 )) || exit 2
    MODE=${PLACEMENT[I / 3]}
    ARM=$MODE
    TASK=${TASKS[I % 3]}
    EXTRA=()
    ;;
  dynamic)
    (( I >= 0 && I < 16 )) || exit 2
    MODE=controlled
    ARMS=(frozen_direct retarget_direct retarget_cached_map retarget_fresh_map)
    ARM=${ARMS[I / 4]}
    TASK=${TASKS[I % 2]}
    SHIFT=0
    CONDITION=static
    if (( (I / 2) % 2 )); then
      SHIFT=$MOVE_CM
      CONDITION=moving
    fi
    EXTRA=(--bowl-shift-cm "$SHIFT")
    case "$ARM" in
      retarget_direct) EXTRA+=(--bowl-retarget) ;;
      retarget_cached_map) EXTRA+=(--bowl-retarget --avoidance --no-avoidance-prompt) ;;
      retarget_fresh_map) EXTRA+=(--bowl-retarget --avoidance --no-avoidance-prompt --avoidance-refresh-at-midplace) ;;
    esac
    ARM="$CONDITION/$ARM"
    ;;
  *) echo "Unknown phase: $PHASE" >&2; exit 2 ;;
esac

if [[ "$ARM" != spark ]]; then
  EXTRA+=(--push-servo --iou-dedupe)
fi
OUT="$OUT_ROOT/$PHASE/$ARM/task$TASK"
FLAGS=(--suite goal --perturbation task --only-task-id "$TASK" --trial-offset "$OFF" --num-trials "$N"
       --no-bddl-hints --adaptive-prompts --wrist-verify --relation-bind --post-conditions
       --verify-placed-mode original --placement-mode "$MODE" --output-dir "$OUT" "${EXTRA[@]}")
if [[ ${DRY_RUN:-0} == 1 ]]; then
  printf '%s\n' "${FLAGS[@]}"
  exit 0
fi

mkdir -p "$OUT"
cd "$RUNTIME"
# If no external endpoint is supplied, start the same pinned local planner as the original runs.
START_PLANNER=0
if [[ -z ${OPENAI_BASE_URL:-} ]]; then
  START_PLANNER=1
  PORT=${PORT:-$(( 10000 + SLURM_JOB_ID % 50000 ))}
  export PORT OPENAI_BASE_URL="http://127.0.0.1:$PORT/v1"
fi
source scripts/env.sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export SPARK_NO_ORACLE=1 SPARK_PHRASES_V2=1 SPARK_PICK_REGROUND_GATE_M=0.05 SPARK_MOTION_FIX=1
unset SPARK_ORACLE_RETRY SPARK_PICK_REGROUND SPARK_SKILLSET SPARK_PICK_INSTANCE_CHECK SPARK_PROMPT
if (( START_PLANNER )); then
  VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_MEM=0.62 MAX_SEQS=4 \
    bash scripts/serve_planner.sh > "$OUT/vllm.log" 2>&1 &
  PLANNER_PID=$!
  trap 'kill "$PLANNER_PID" 2>/dev/null || true' EXIT
  for (( attempt = 0; attempt < 80; attempt++ )); do
    if curl -fsS --max-time 5 "$OPENAI_BASE_URL/models" 2>/dev/null | grep -qF 'Qwen3.8-27B'; then
      break
    fi
    if ! kill -0 "$PLANNER_PID" 2>/dev/null; then
      tail -n 50 "$OUT/vllm.log"
      exit 1
    fi
    sleep 5
  done
  if (( attempt == 80 )); then
    echo "Timed out waiting for local Qwen planner" >&2
    exit 1
  fi
fi
ARGUMENTS=$(printf '%q ' "${FLAGS[@]}")
if [[ -f "$OUT/arguments.txt" && "$(cat "$OUT/arguments.txt")" != "$ARGUMENTS" ]]; then
  echo "Run arguments changed for $OUT; use a separate OUT_ROOT" >&2
  exit 1
fi
printf '%s\n' "$ARGUMENTS" > "$OUT/arguments.txt"
python -m spark_bench.run_libero_pro "${FLAGS[@]}" 2>&1 | tee "$OUT/run.log"
