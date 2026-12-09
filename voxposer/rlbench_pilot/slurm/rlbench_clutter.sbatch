#!/usr/bin/env bash
#SBATCH --job-name=button-clutter
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --cpus-per-task=3
#SBATCH --mem=12G
#SBATCH --time=00:12:00
#SBATCH --array=0-23,32-47%8
#SBATCH --output=button-clutter-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
refroot="${1:?Pass runs/clutter-reference-JOBID}"
index="${SLURM_ARRAY_TASK_ID:?}"
seed=$((index / 8))
cell=$((index % 8))
counts=(0 0 2 2 4 4 4 4)
options=()
if (( cell < 6 && cell % 2 )); then options+=(--collision-planner); fi
if (( cell >= 6 )); then options+=(--button-stop shift); fi
if (( cell == 7 )); then options+=(--refresh-target); fi
out="runs/clutter-${SLURM_ARRAY_JOB_ID}/trial-$index"
mkdir -p "$(dirname "$out")"
mkdir "$out"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
rc=0
timeout -k 15s 300s bash tools/run_simulator.sh .venv-client/bin/python -u tools/rlbench_episode.py \
  --task PushButton --seed "$seed" --output "$out" --replay-programs experiments/button/qwen14b.json \
  --clutter-count "${counts[cell]}" --clutter-reference "$refroot/seed-$seed/clutter-reference.json" \
  "${options[@]}" || rc=$?
echo "$rc" > "$out/runner-exit.txt"
exit "$rc"
