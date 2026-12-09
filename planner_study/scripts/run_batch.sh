#!/usr/bin/env bash
# Usage: run_batch.sh PROGRAMS_DIR NEW_RUN_DIR [WORKERS] [sbatch options ...]
set -euo pipefail
if (( $# < 2 )); then
  echo "Usage: $0 PROGRAMS_DIR NEW_RUN_DIR [WORKERS] [sbatch options ...]" >&2
  exit 2
fi
programs=$(realpath "$1")
run=$(realpath -m "$2")
workers=${3:-4}
if ! [[ "$workers" =~ ^[1-9][0-9]*$ ]]; then
  echo "WORKERS must be a positive integer" >&2
  exit 2
fi
shift 2
if (( $# )); then shift; fi
study=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export REPO="$study/../voxposer" LLM=none
"${SIM_PYTHON:-python3}" "$study/scripts/build_run.py" "$programs" "$run"
sbatch --job-name="replay-$(basename "$run")-$(printf %s "$run" | cksum | cut -d' ' -f1)" \
  --cpus-per-task="$((2 * workers))" --mem=48G --time=00:30:00 --gres=none \
  --output="$run/slurm-%j.log" "$@" "$REPO/suite.sbatch" "$run" "$run.episodes.txt" "$workers"
