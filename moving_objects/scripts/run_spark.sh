#!/bin/bash
# Stock SPARK (S0: its own executor, monitor and recovery, SAM3, scripted plan) on the video cases, fast arm.
#   sbatch moving_objects/scripts/run_spark.sh table   -> runs/spark_table (scenes 1, 2, 7, 19)
#   sbatch moving_objects/scripts/run_spark.sh table,lane,ball   -> runs/spark_cases (the other video cases, cases_all.json)
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=40G
#SBATCH -t 04:00:00
source moving_objects/scripts/env.sh
export MUJOCO_EGL_DEVICE_ID=$CUDA_VISIBLE_DEVICES
if [ "$1" = table ]; then
  ARM=2,150,.5 python -m spark_bench.dynfield.run --obs sam3 --workers 1 --methods S0 --scenes 1,2,7,19 --inits 300,301,302 --out runs/spark_table
else
  python moving_objects/scripts/spark_cases.py runs/spark_cases $1
fi
