#!/bin/bash
# The 2x2 videos in moving_objects/videos (SPARK | L / ONE | MANY), replayed from the run logs, in 4 parallel parts.
source moving_objects/scripts/env.sh
for p in 0 1 2 3; do python moving_objects/scripts/render_all.py moving_objects/videos $p 4 & done
wait
