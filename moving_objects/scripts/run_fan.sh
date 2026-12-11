#!/bin/bash
# Saves the futures (every third of 300) and their weights at every image, for the method figure (export_fan.py, fig_method.py).
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
source moving_objects/scripts/env.sh
ARM=2,150,.5 FAN=1 WORKERS=8 python -m spark_bench.dyn5.run runs/fan OURS 300-302 26,21,22,block_.3,toss
