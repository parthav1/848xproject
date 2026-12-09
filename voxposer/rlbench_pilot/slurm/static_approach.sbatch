#!/usr/bin/env bash
#SBATCH --job-name=approach-clutter
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:12:00
#SBATCH --array=0-26%6
#SBATCH --output=approach-clutter-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
refroot="${1:?Pass the matched per-seed PushButton reference directory}"
index="${SLURM_ARRAY_TASK_ID:?}"
seed=$((index / 9))
counts=(0 2 4)
count="${counts[index / 3 % 3]}"
policies=(stock standard whole_arm)
policy="${policies[index % 3]}"
extra=()
if [[ "$policy" == whole_arm ]]; then extra+=(--whole-arm); fi
if [[ "$policy" == standard ]]; then extra+=(--collision-planner); fi
out="results/static-approach-${SLURM_ARRAY_JOB_ID}/count-$count/$policy/seed-$seed"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1
rc=0
timeout -k 10s 240s bash tools/run_simulator.sh .venv-client/bin/python -u tools/dynamic_voxposer_trial.py \
   --continuous --clutter-count "$count" --seed "$seed" --output "$out" \
   --clutter-reference "$refroot/seed-$seed/clutter-reference.json" "${extra[@]}" || rc=$?
mkdir -p "$out"
echo "$rc" > "$out/runner-exit.txt"
exit "$rc"
