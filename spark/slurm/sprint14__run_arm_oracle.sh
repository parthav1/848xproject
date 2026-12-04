#!/usr/bin/env bash
set -euo pipefail

ARM_NAME=${1:?arm_name (B0|B1|B2|Ours)}
VP_MODE=${2:?verify_placed_mode (original|vlm|geom_temporal|adaptive)}
TASK_ID=${3:?task_id}
TRIAL_OFFSET=${4:?trial_offset}
NUM_TRIALS=${5:?num_trials}
OUT_DIR=${6:?output_dir}
PORT_NUM=${7:-8200}
shift 7
EXTRA=("$@")   # extra runner flags, e.g. --drawer-band-fallback --dev-placements

export PATH=/fs/gamma-projects/FFD3D/Junhui/.local/bin:$PATH
export HF_HOME=/fs/gamma-projects/FFD3D/Junhui/.cache/huggingface
export UV_CACHE_DIR=/tmp/spark_uv_${USER}_${SLURM_JOB_ID:-$$}_${PORT_NUM}
mkdir -p "$UV_CACHE_DIR"

export PORT="$PORT_NUM"
export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"

cd /fs/gamma-projects/FFD3D/Junhui/spark_research
source scripts/env.sh

# Explicit Sprint 12 safety & baseline parity flags:
export SPARK_NO_ORACLE=0  # ORACLE UPPER BOUND ONLY (non-strict): _goal_satisfied active
unset SPARK_ORACLE_RETRY SPARK_PICK_REGROUND SPARK_SKILLSET SPARK_PICK_INSTANCE_CHECK SPARK_PROMPT || true
export SPARK_PHRASES_V2=1
export SPARK_PICK_REGROUND_GATE_M=0.05
export SPARK_MOTION_FIX=1

mkdir -p "$OUT_DIR"

# Start local vLLM planner/VLM server on dedicated port
VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_MEM=0.62 MAX_SEQS=4 \
  bash scripts/serve_planner.sh > "${OUT_DIR}/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true; rm -rf "$UV_CACHE_DIR"' EXIT

READY=0
for _ in $(seq 80); do
  if curl -sf --max-time 5 "http://127.0.0.1:${PORT}/v1/models" | grep -qF 'Qwen3.8-27B'; then
    READY=1
    break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "ERROR: vLLM process died prematurely" >&2
    tail -n 50 "${OUT_DIR}/vllm.log" >&2 || true
    exit 1
  fi
  sleep 5
done
if [ "$READY" != "1" ]; then
  echo "ERROR: vLLM readiness timed out" >&2
  tail -n 50 "${OUT_DIR}/vllm.log" >&2 || true
  exit 1
fi

# Save exact resolved config & runtime environment
python - "$ARM_NAME" "$VP_MODE" "$TASK_ID" "$TRIAL_OFFSET" "$NUM_TRIALS" "$OUT_DIR" "${EXTRA[@]}" > "${OUT_DIR}/resolved_config.json" <<'PY'
import json, os, sys, dataclasses
import tyro
from spark_bench.fair.config import FairConfig
arm, mode, tid, toff, ntr, out_dir = sys.argv[1:7]
argv = [
    '--suite', 'goal',
    '--perturbation', 'task',
    '--only-task-id', tid,
    '--trial-offset', toff,
    '--num-trials', ntr,
    '--no-bddl-hints',
    '--adaptive-prompts',
    '--wrist-verify',
    '--relation-bind',
    '--post-conditions',
    '--verify-placed-mode', mode,
    '--trace-dir', f'{out_dir}/trace',
    '--trace-frames', '2',
    '--output-dir', out_dir,
] + sys.argv[7:]
cfg = tyro.cli(FairConfig, args=argv)
env_vars = {
    k: os.environ.get(k)
    for k in [
        'SPARK_NO_ORACLE', 'SPARK_ORACLE_RETRY', 'SPARK_PHRASES_V2',
        'SPARK_PICK_REGROUND', 'SPARK_PICK_REGROUND_GATE_M', 'SPARK_MOTION_FIX',
        'SPARK_SKILLSET', 'SPARK_PICK_INSTANCE_CHECK', 'SPARK_PROMPT',
        'SPARK_FAST_CLOSE', 'SPARK_IGNORE_DONE', 'SPARK_LLM_BACKEND', 'SPARK_LLM_MODEL',
        'QWEN_MODEL', 'QWEN_REVISION', 'SAM3_CKPT_REVISION', 'SAM3_CODE_REVISION',
    ]
}
print(json.dumps({
    'arm': arm,
    'cli_args': argv,
    'fair_config': dataclasses.asdict(cfg),
    'env': env_vars,
    'host': os.uname().nodename,
    'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
}, indent=2))
PY

bash src/spark_bench/run_headline_libero_pro.sh goal task "$NUM_TRIALS" \
  --only-task-id "$TASK_ID" \
  --trial-offset "$TRIAL_OFFSET" \
  --post-conditions \
  --verify-placed-mode "$VP_MODE" \
  --trace-dir "${OUT_DIR}/trace" \
  --trace-frames 2 \
  --output-dir "$OUT_DIR" "${EXTRA[@]}" > "${OUT_DIR}/run.log" 2>&1

echo "[pilot] completed $ARM_NAME ($VP_MODE) task=$TASK_ID off=$TRIAL_OFFSET n=$NUM_TRIALS"
