#!/usr/bin/env bash
# VoxPoser baseline on LIBERO-PRO goal/task: serve the planner (same vLLM server as SPARK), run the VoxPoser runner.
# Usage: bash runs/sprint16/run_voxposer.sh <task_id> <trial_offset> <num_trials> <output_dir> <port>
set -euo pipefail
TASK_ID=${1:?task_id}; TRIAL_OFFSET=${2:?trial_offset}; NUM_TRIALS=${3:?num_trials}; OUT_DIR=${4:?output_dir}; PORT_NUM=${5:?port}

export PATH=/fs/gamma-projects/FFD3D/Junhui/.local/bin:$PATH
export HF_HOME=/fs/gamma-projects/FFD3D/Junhui/.cache/huggingface
export UV_CACHE_DIR=/tmp/spark_uv_${USER}_${SLURM_JOB_ID:-$$}_${PORT_NUM}
mkdir -p "$UV_CACHE_DIR"
export PORT="$PORT_NUM"
export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"

# Code under test: this worktree until it is merged (then drop WT). transforms3d/plotly (VoxPoser's imports) are in pydeps_py312.
WT=/fs/gamma-projects/FFD3D/Junhui/spark_research
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
export PYTHONPATH=$WT/src:/fs/gamma-projects/FFD3D/Junhui/vox_research/pydeps_py312
source scripts/env.sh
python -c "import spark_bench.voxposer_libero as m; print('code:', m.__file__)"

mkdir -p "$OUT_DIR"
VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_MEM=0.62 MAX_SEQS=4 bash scripts/serve_planner.sh > "${OUT_DIR}/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true; rm -rf "$UV_CACHE_DIR"' EXIT
READY=0
for _ in $(seq 80); do
  if curl -sf --max-time 5 "http://127.0.0.1:${PORT}/v1/models" | grep -qF 'Qwen3.8-27B'; then READY=1; break; fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then echo "ERROR: vLLM died" >&2; tail -n 50 "${OUT_DIR}/vllm.log" >&2; exit 1; fi
  sleep 5
done
[ "$READY" = "1" ] || { echo "ERROR: vLLM readiness timed out" >&2; tail -n 50 "${OUT_DIR}/vllm.log" >&2; exit 1; }

python -m spark_bench.voxposer_libero.run --suite goal --perturbation task --only-task-id "$TASK_ID" \
  --trial-offset "$TRIAL_OFFSET" --num-trials "$NUM_TRIALS" --output-dir "$OUT_DIR" > "${OUT_DIR}/run.log" 2>&1
echo "[voxposer] completed task=$TASK_ID off=$TRIAL_OFFSET n=$NUM_TRIALS"
