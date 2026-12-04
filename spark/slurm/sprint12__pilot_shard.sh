#!/usr/bin/env bash
set -euo pipefail

IDX=${1:?array_idx (0..7)}
ARMS=(B0 B0 B1 B1 B2 B2 Ours Ours)
MODES=(original original vlm vlm geom_temporal geom_temporal adaptive adaptive)
TASK_LISTS=("1 2 3 4" "6 8 9" "1 2 3 4" "6 8 9" "1 2 3 4" "6 8 9" "1 2 3 4" "6 8 9")

ARM=${ARMS[$IDX]}
VP_MODE=${MODES[$IDX]}
TASKS=${TASK_LISTS[$IDX]}
PORT_NUM=$((8210 + IDX))

export PATH=/fs/gamma-projects/FFD3D/Junhui/.local/bin:$PATH
export HF_HOME=/fs/gamma-projects/FFD3D/Junhui/.cache/huggingface
export TMPDIR=/tmp/spark_tmp_${SLURM_JOB_ID:-$$}_${IDX}
export UV_CACHE_DIR=/tmp/spark_uv_${USER}_${SLURM_JOB_ID:-$$}_${IDX}
mkdir -p "$TMPDIR" "$UV_CACHE_DIR"

export PORT="$PORT_NUM"
export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"

cd /fs/gamma-projects/FFD3D/Junhui/spark_research
source scripts/env.sh

export SPARK_NO_ORACLE=1
unset SPARK_ORACLE_RETRY SPARK_PICK_REGROUND SPARK_SKILLSET SPARK_PICK_INSTANCE_CHECK SPARK_PROMPT || true
export SPARK_PHRASES_V2=1
export SPARK_PICK_REGROUND_GATE_M=0.05
export SPARK_MOTION_FIX=1

SHARD_DIR="results/sprint12_pilot/${ARM}/_shard_${IDX}"
mkdir -p "$SHARD_DIR"

VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_MEM=0.62 MAX_SEQS=4 \
  bash scripts/serve_planner.sh > "${SHARD_DIR}/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true; rm -rf "$UV_CACHE_DIR" "$TMPDIR"' EXIT

READY=0
for _ in $(seq 90); do
  if curl -sf --max-time 5 "http://127.0.0.1:${PORT}/v1/models" | grep -qF 'Qwen3.8-27B'; then
    READY=1
    break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "ERROR: vLLM died prematurely on shard $IDX" >&2
    tail -n 50 "${SHARD_DIR}/vllm.log" >&2 || true
    exit 1
  fi
  sleep 5
done
if [ "$READY" != "1" ]; then
  echo "ERROR: vLLM timeout on shard $IDX" >&2
  tail -n 50 "${SHARD_DIR}/vllm.log" >&2 || true
  exit 1
fi
echo "[shard $IDX] vLLM ready on port $PORT for arm=$ARM ($VP_MODE) tasks=($TASKS) host=$(hostname)"

for TID in $TASKS; do
  OUT_DIR="results/sprint12_pilot/${ARM}/task_${TID}"
  rm -rf "$OUT_DIR"
  mkdir -p "$OUT_DIR"

  python - "$ARM" "$VP_MODE" "$TID" "5" "3" "$OUT_DIR" > "${OUT_DIR}/resolved_config.json" <<'PY'
import json, os, sys, dataclasses
import tyro
from spark_bench.fair.config import FairConfig
arm, mode, tid, toff, ntr, out_dir = sys.argv[1:7]
argv = [
    '--suite', 'goal', '--perturbation', 'task',
    '--only-task-id', tid, '--trial-offset', toff, '--num-trials', ntr,
    '--no-bddl-hints', '--adaptive-prompts', '--wrist-verify', '--relation-bind',
    '--post-conditions', '--verify-placed-mode', mode,
    '--trace-dir', f'{out_dir}/trace', '--trace-frames', '2', '--output-dir', out_dir,
]
cfg = tyro.cli(FairConfig, args=argv)
env_vars = {k: os.environ.get(k) for k in [
    'SPARK_NO_ORACLE', 'SPARK_ORACLE_RETRY', 'SPARK_PHRASES_V2',
    'SPARK_PICK_REGROUND', 'SPARK_PICK_REGROUND_GATE_M', 'SPARK_MOTION_FIX',
    'SPARK_SKILLSET', 'SPARK_PICK_INSTANCE_CHECK', 'SPARK_PROMPT',
    'SPARK_FAST_CLOSE', 'SPARK_IGNORE_DONE', 'SPARK_LLM_BACKEND', 'SPARK_LLM_MODEL',
    'QWEN_MODEL', 'QWEN_REVISION', 'SAM3_CKPT_REVISION', 'SAM3_CODE_REVISION',
]}
print(json.dumps({
    'arm': arm, 'cli_args': argv, 'fair_config': dataclasses.asdict(cfg),
    'env': env_vars, 'host': os.uname().nodename,
    'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
}, indent=2))
PY

  bash src/spark_bench/run_headline_libero_pro.sh goal task 3 \
    --only-task-id "$TID" \
    --trial-offset 5 \
    --post-conditions \
    --verify-placed-mode "$VP_MODE" \
    --trace-dir "${OUT_DIR}/trace" \
    --trace-frames 2 \
    --output-dir "$OUT_DIR" > "${OUT_DIR}/run.log" 2>&1

  # Integrity check matching official run_item.sh
  [ -s "${OUT_DIR}/goal.json" ]
  if grep -qE "CUDA OOM|CUDA error|out of memory|\[planner error\]" "${OUT_DIR}/run.log"; then
    echo "ERROR: fatal runtime error in ${OUT_DIR}/run.log" >&2
    exit 1
  fi
  echo "[shard $IDX] finished $ARM ($VP_MODE) task=$TID"
done
echo "[shard $IDX] ALL DONE"
