#!/usr/bin/env bash
# Avoidance integration smoke test: real LiberoExecutor, scripted plan, ground-truth masks; avoidance off vs on.
#   sbatch smoke.sbatch                 # unmodified scenes (+ the full spark_bench test suite)
#   DISTRACTOR=1 sbatch smoke.sbatch    # a tall object moved onto the hand's straight line to the pick target
#SBATCH --job-name=avoid-smoke
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/nexus-scratch/rchen989/spark_avoid/runs/smoke-%j.log
set -eo pipefail
S=/fs/nexus-scratch/rchen989
cd $S/spark_avoid/sparkbot
source scripts/env.sh
export SPARK_NO_ORACLE=1 SPARK_PHRASES_V2=1 SPARK_PICK_REGROUND_GATE_M=0.05 SPARK_MOTION_FIX=1
export PYTHONPATH=$PWD/src:$PYTHONPATH
nvidia-smi --query-gpu=name --format=csv,noheader
OUT=$S/spark_avoid/runs/smoke_${SLURM_JOB_ID}
EXTRA=""
[ "${DISTRACTOR:-0}" = "1" ] && EXTRA="--distractor"
python $S/spark_avoid/ship/smoke_exec.py "$OUT" --tasks ${TASKS:-1 2 8 9} --states ${STATES:-0 1 2} --log-maps $EXTRA
if [ "${DISTRACTOR:-0}" != "1" ]; then
  python -m pytest -q -p no:cacheprovider -W ignore src/spark_bench/tests 2>&1 | tail -15
fi
