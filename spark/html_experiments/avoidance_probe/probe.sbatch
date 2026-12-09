#!/usr/bin/env bash
# Avoidance-map frame probe (spec step 2) on development states of libero_goal (perturbation=task).
# Ground-truth segmentation masks stand in for SAM3; no planner LLM is needed.
#SBATCH --job-name=avoid-probe
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/nexus-scratch/rchen989/spark_avoid/runs/probe-%j.log
set -eo pipefail
S=/fs/nexus-scratch/rchen989
cd $S/spark_avoid/sparkbot
export HF_HOME=$S/cache/huggingface
source scripts/env.sh
export SPARK_NO_ORACLE=1
export PYTHONPATH=$PWD/src:$PYTHONPATH
nvidia-smi --query-gpu=name --format=csv,noheader
OUT=$S/spark_avoid/runs/probe_${SLURM_JOB_ID}
python $S/spark_avoid/ship/probe_frames.py "$OUT" --tasks ${TASKS:-0 3 5} --states ${STATES:-0 1 2}
python -m pytest -q -p no:cacheprovider src/spark_bench/tests/test_avoidance_map.py src/spark_bench/tests/test_avoidance_planner.py
