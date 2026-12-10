# Scored placement recordings

On task 2, state 25, the bowl moved 6 cm midway through transport. The robot missed when it kept the old target and placed the bottle successfully when it retargeted using the camera alone. [Frozen target vs. retarget only (GIF)](../../media/slides/moving-bowl-retargeting.gif)

These recordings show the first scheduled state for each listed task. The two camera images in each panel come directly from the scored simulator run. Panels share the simulator clock and hold their latest sampled image after their own episode ends.

| Condition | Task | State | Native terminal outcomes (left to right) | Record |
|---|---:|---:|---|---|
| Moving | 2 | 25 | Frozen target fails, Retarget + cached map passes, Retarget + refreshed map passes | [Video](moving-t2-s25/comparison.mp4), [Last camera views](moving-t2-s25/last-sampled-views.png), [Scored endpoints](moving-t2-s25/scores.json), [Bowl shift](moving-t2-s25/bowl-shift.png) |
| Moving | 6 | 25 | Frozen target fails, Retarget + cached map passes, Retarget + refreshed map passes | [Video](moving-t6-s25/comparison.mp4), [Last camera views](moving-t6-s25/last-sampled-views.png), [Scored endpoints](moving-t6-s25/scores.json), [Bowl shift](moving-t6-s25/bowl-shift.png) |
| Static | 9 | 25 | Original placement fails, Geometry alignment fails, Geometry + controlled descent fails | [Video](static-t9-s25/comparison.mp4), [Last camera views](static-t9-s25/last-sampled-views.png), [Scored endpoints](static-t9-s25/scores.json) |
