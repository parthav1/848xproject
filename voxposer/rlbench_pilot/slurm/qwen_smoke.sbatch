#!/usr/bin/env bash
# Submit from the project root. Scavenger is preemptible; CLI options can override.
#SBATCH --job-name=voxposer-qwen3-30b
#SBATCH --account=scavenger
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=qwen-smoke-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the 848xproject root}"
test -f tools/run_qwen_trial.py
.venv-llm/bin/python -m pip check
.venv-llm/bin/python -c 'import importlib.metadata; print("vLLM", importlib.metadata.version("vllm"))'
exec .venv-client/bin/python tools/run_qwen_trial.py
