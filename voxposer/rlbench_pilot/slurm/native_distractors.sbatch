#!/usr/bin/env bash
#SBATCH --job-name=native-rubbish
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --qos=high
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:24:00
#SBATCH --output=native-rubbish-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
case "${1:?Specify qwen or frontier}" in
qwen)
  export HF_HUB_OFFLINE=1
  exec .venv-client/bin/python tools/run_qwen_trial.py --model Qwen/Qwen2.5-Coder-14B-Instruct \
    --workload rlbench --tasks PutRubbishInBin --seeds 0 1 2 --episode-timeout 240 \
    --startup-timeout 570 --output "runs/native-trash-qwen-${SLURM_JOB_ID}" ;;
frontier)
  exec .venv-client/bin/python tools/frontier_trial.py --tasks PutRubbishInBin \
    --seeds 0 1 2 --episode-timeout 240 --output "runs/native-trash-frontier-${SLURM_JOB_ID}" ;;
*) exit 2 ;;
esac
