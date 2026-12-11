#!/bin/bash
# Q2 / Q3 runs: 31 scenes x states 300-319, true positions seen through a camera every 0.35 s, 0.35 s late.
#   sbatch moving_objects/scripts/run_final.sh fast L,ONE        -> runs/final_fast_LONE
#   sbatch moving_objects/scripts/run_final.sh fast OURS,OURS2   -> runs/final_fast_OURSOURS2   (OURS is MANY; OURS2 was not used in the slides)
#   slow instead of fast: the original hand (0.26 m/s). The fast hand is 0.50 m/s (ARM=2,150,.5).
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 04:00:00
source moving_objects/scripts/env.sh
[ "$1" = fast ] && export ARM=2,150,.5
WORKERS=16 python -m spark_bench.dyn5.run runs/final_$1_${2//,/} $2 300-320
