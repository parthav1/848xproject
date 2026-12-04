#!/usr/bin/env bash
#SBATCH --job-name=vox-map-refresh
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --qos=gamma-huge-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=01:30:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/vox_research/runs/slurm/closedloop-%j.log
set -euo pipefail
ROOT=/fs/gamma-projects/FFD3D/Junhui/vox_research
RUN=/fs/gamma-projects/FFD3D/Junhui/vox_research/runs/$(date +%Y%m%d)_qwen_closedloop_$SLURM_JOB_ID
SERVE=/fs/gamma-projects/FFD3D/Junhui/vllm/.pixi/envs/default/bin
PY=/fs/gamma-projects/FFD3D/Junhui/.pixi/envs/default/bin/python
OUT="$RUN"
mkdir -p "$OUT/code"
cp "$ROOT/run_voxposer.py" "$ROOT/path_adapter.py" "$ROOT/event_map.py" "$OUT/code/"
cp -a "$ROOT/voxposer_src" "$OUT/code/voxposer_src"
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
 --tensor-parallel-size 1 --max-model-len 16384 --gpu-memory-utilization .90 \
 --enforce-eager --host 127.0.0.1 --port "$PORT" > "$OUT/server.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
for attempt in $(seq 1 120); do
 if curl -sf "http://127.0.0.1:$PORT/v1/models" > "$OUT/models.json"; then break; fi
 kill -0 "$server"
 sleep 10
done
curl -fsS "http://127.0.0.1:$PORT/v1/models" > "$OUT/models.json"
# Four trials per protocol. Matched protocol isolates target-map freshness
# with identical five-waypoint chunks and twenty-plan maximum budget.
drift_conditions='no_drift drift'
if [[ "${1:-basic}" == view ]]; then
 configurations=('5:front' '5:switch')
 instruction='touch the target sphere with the gripper'
 drift_conditions='no_drift'
elif [[ "${1:-basic}" == event ]]; then
 configurations=('5:fresh' '5:event')
 instruction='touch the target sphere with the gripper'
elif [[ "${1:-basic}" == matched ]]; then
 configurations=('5:fresh' '5:stale')
 instruction='touch the target sphere with the gripper'
else
 configurations=('0:fresh' '5:fresh')
 instruction='reach the target sphere'
fi
printf '%s\n' "$instruction" > "$OUT/instruction.txt"
event_count=${2:-1}
seed_list=${3:-0}
seed_index=0
for seed in $seed_list; do
if [[ "${1:-basic}" == event ]]; then
 if (( seed_index % 2 == 0 )); then configurations=('5:fresh' '5:event'); else configurations=('5:event' '5:fresh'); fi
fi
for configuration in "${configurations[@]}"; do
 IFS=: read -r refresh freshness <<< "$configuration"
 for drift in $drift_conditions; do
  dest="$OUT/ReachTarget_seed${seed}_map${refresh}_${freshness}_$drift"
  mkdir -p "$dest"
  extra=()
  if [[ "$drift" == drift ]]; then extra=(--target-drift); fi
  if [[ "$freshness" == stale ]]; then extra+=(--stale-target-map); fi
  if [[ "$freshness" == event ]]; then extra+=(--event-target-map); fi
  if [[ "$freshness" == front || "$freshness" == switch ]]; then extra+=(--view-pilot "$freshness"); fi
  if [[ "${4:-0}" != 0 ]]; then extra+=(--view-target-shift "$4"); fi
  if [[ "${5:-0.06}" != 0.06 ]]; then extra+=(--view-occluder-size "$5"); fi
  set +e
  timeout 900 xvfb-run -a -s '-screen 0 1280x1024x24' "$PY" -u \
   "$OUT/code/run_voxposer.py" --task ReachTarget --seed "$seed" \
   --instruction "$instruction" --map-refresh-waypoints "$refresh" \
   --target-drift-count "$event_count" \
   "${extra[@]}" --endpoint "http://127.0.0.1:$PORT/v1" --output "$dest" > "$dest/program.log" 2>&1
  code=$?
  set -e
  echo "$code" > "$dest/exit_code.txt"
 done
done
seed_index=$((seed_index+1))
done
