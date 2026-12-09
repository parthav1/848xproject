#!/usr/bin/env bash
# Run inside a GPU allocation with the separate vLLM environment activated.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="${HF_HOME:-$project_root/.cache/huggingface}"
export TMPDIR="$project_root/.cache/tmp"
mkdir -p "$TMPDIR"
export VLLM_NO_USAGE_STATS=1
# Share the exact model ID with the client and trial metadata.
model_name="${VOXPOSER_LLM_MODEL:-$(PYTHONPATH="$project_root${PYTHONPATH:+:$PYTHONPATH}" python -c 'from local_llm import MODEL; print(MODEL)')}"
profile_args=()
mapfile -t profile_args < <(PYTHONPATH="$project_root${PYTHONPATH:+:$PYTHONPATH}" python - "$model_name" <<'PY'
import sys
from local_llm import MODEL_PROFILES
profile = MODEL_PROFILES[sys.argv[1]]
print('--dtype')
print(profile['dtype'])
if profile['quantization']:
    print('--quantization')
    print(profile['quantization'])
PY
)
test "${#profile_args[@]}" -ge 2
exec vllm serve "$model_name" \
  --host 127.0.0.1 --port "${VOXPOSER_LLM_PORT:-8000}" \
  "${profile_args[@]}" --tensor-parallel-size 1 \
  --max-model-len 8192 --max-num-seqs 1 \
  --gpu-memory-utilization 0.90 --enforce-eager \
  --generation-config vllm --seed 0 "$@"
