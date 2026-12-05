#!/usr/bin/env bash
# Avoidance A/B: SPARK (final-comparison flags) with vs without --avoidance, planner = OpenAI GPT, LIBERO-PRO Goal
# (perturbation=task), one array index per task, both arms on the SAME states. Development states 0-4 by default
# (OFF/N to change; keep the held-out 25-49 for the final comparison).
#
#   export OPENAI_API_KEY=... SPARK_LLM_MODEL=...
#   sbatch --export=ALL --array=0-9 spark/slurm/avoidance_ab.sbatch          # all ten tasks
#   sbatch --export=ALL --array=1,2,8,9 spark/slurm/avoidance_ab.sbatch      # pick/place tasks only
#
# Replace the account / partition / paths with yours. The SPARK tree must have spark_changes_vs_upstream.patch
# applied (docs/AVOIDANCE.md).
#SBATCH --job-name=avoid-ab
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/avoid-ab-%A_%a.log
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
export HF_HOME=/fs/gamma-projects/FFD3D/Junhui/.cache/huggingface
T=$SLURM_ARRAY_TASK_ID
bash scripts/run_avoidance.sh "$T" "${OFF:-0}" "${N:-5}" "${ARMS:-base avoid}" "${OUT_ROOT:-results/avoidance}"
echo AVOID_AB_DONE_task$T
