#!/usr/bin/env bash
#SBATCH --job-name=vox-qwen14b-rerun
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --qos=gamma-huge-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=02:00:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/vox_research/runs/slurm/qwen-rerun-%j.log
set -euo pipefail
ROOT=/fs/gamma-projects/FFD3D/Junhui/vox_research
RUN=/fs/gamma-projects/FFD3D/Junhui/vox_research/runs/$(date +%Y%m%d)_qwen_rerun_$SLURM_JOB_ID
MANIFEST=${1:?Pass numerical_reruns.json from a terminal source run}
SERVE=/fs/gamma-projects/FFD3D/Junhui/vllm/.pixi/envs/default/bin
PY=/fs/gamma-projects/FFD3D/Junhui/.pixi/envs/default/bin/python
OUT="$RUN"
mkdir -p "$OUT"
mkdir -p "$OUT/code"
cp "$ROOT/run_voxposer.py" "$ROOT/path_adapter.py" "$OUT/code/"
cp -a "$ROOT/voxposer_src" "$OUT/code/voxposer_src"
cp "$MANIFEST" "$OUT/source_manifest.json"
"$PY" - "$MANIFEST" > "$OUT/trials.tsv" <<'PY'
import json,sys
manifest=json.load(open(sys.argv[1]))
assert manifest['revision']=='aedcc2d42b622764e023cf882b6652e646b95671'
assert manifest['dtype']=='bfloat16'
assert manifest['trials'], 'No affected trials to rerun'
for trial in manifest['trials']:
    print(trial['task'], trial['seed'], sep='\t')
PY
export HF_HOME=/fs/nexus-projects/AD_dashrecon/world-model-phucnda-wm/robotics_dynamic_checkin/model_cache  # existing cache, read-only
export HF_HUB_OFFLINE=1
export COPPELIASIM_ROOT=/fs/gamma-projects/FFD3D/Junhui/CoppeliaSim
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT"
export PYTHONDONTWRITEBYTECODE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
ulimit -c 0
PORT=$((21000 + SLURM_JOB_ID % 10000))
"$SERVE/vllm" serve Qwen/Qwen2.5-Coder-14B-Instruct \
  --revision aedcc2d42b622764e023cf882b6652e646b95671 \
  --served-model-name Qwen2.5-Coder-14B-Instruct --dtype bfloat16 \
  --tensor-parallel-size 1 --max-model-len 16384 \
  --gpu-memory-utilization 0.90 --enforce-eager --host 127.0.0.1 --port "$PORT" \
  > "$OUT/server.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
for attempt in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:$PORT/v1/models" > "$OUT/models.json"; then break; fi
  kill -0 "$server"
  sleep 10
done
curl -fsS "http://127.0.0.1:$PORT/v1/models" > "$OUT/models.json"
while IFS=$'\t' read -r task seed; do
  dest="$OUT/${task}_$seed"
  mkdir -p "$dest"
  set +e
  timeout 900 xvfb-run -a -s '-screen 0 1280x1024x24' "$PY" -u \
    "$OUT/code/run_voxposer.py" --task "$task" --seed "$seed" \
    --endpoint "http://127.0.0.1:$PORT/v1" --output "$dest" > "$dest/program.log" 2>&1
  code=$?
  set -e
  echo "$code" > "$dest/exit_code.txt"
done < "$OUT/trials.tsv"
