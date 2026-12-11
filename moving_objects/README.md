# Intercepting moving objects

We compared four controllers from the same initial state in each of 30 scenes. Stock SPARK succeeded in 2/30 and constant-velocity prediction (L) in 21/30. Predicting a single future without waiting (ONE) and sampling several futures with the option to wait before a push or placement (MANY) each succeeded in 27/30. Each row is one recorded run per controller.

The videos show SPARK at top left, L at top right, ONE at bottom left and MANY at bottom right. This experiment folder contains the recordings and prediction figures.

| Recording | Scene | Outcomes (SPARK / L / ONE / MANY) |
|---|---|---|
| [1.mp4](videos/1.mp4) | Everything stands still: put the box on the plate | success / success / success / success |
| [2.mp4](videos/2.mp4) | A drifting box: pick it up and put it on the plate | failure / success / success / success |
| [3.mp4](videos/3.mp4) | The plate drifts: put the box on it | failure / success / success / success |
| [4.mp4](videos/4.mp4) | The box drifts behind the milk carton, hidden for a while | failure / success / success / success |
| [7.mp4](videos/7.mp4) | Push the box next to a drifting plate | failure / success / success / success |
| [15.mp4](videos/15.mp4) | The box rides past a standing plate | failure / success / success / success |
| [16.mp4](videos/16.mp4) | The box overtakes a moving plate | failure / success / success / success |
| [17.mp4](videos/17.mp4) | Box and plate move towards each other | failure / success / success / success |
| [21.mp4](videos/21.mp4) | Belt corner: the plate follows the milk, which has already turned at the corner | failure / failure / success / success |
| [22.mp4](videos/22.mp4) | The plate suddenly speeds up, as the milk ahead did (the cost of waiting) | failure / failure / success / failure |
| [23.mp4](videos/23.mp4) | Stop station: the plate stops for 1.5 s and goes on, as the milk ahead did | failure / failure / success / success |
| [24.mp4](videos/24.mp4) | Shuttle: the plate moves back and forth; its own past shows the pattern | failure / failure / success / success |
| [25.mp4](videos/25.mp4) | Corner pick: the box rides round a corner where the milk turned; pick it up | failure / success / success / success |
| [26.mp4](videos/26.mp4) | Fork: the milk ahead turned off, the bottle went straight; the plate does one or the other | failure / success / success / success |
| [8.mp4](videos/8.mp4) | The drifting box suddenly stops, with a short jerk back | failure / success / success / success |
| [32.mp4](videos/32.mp4) | Misleading lead: the milk ahead turns on another belt, the plate goes straight | failure / success / failure / success |
| [18.mp4](videos/18.mp4) | The milk drives into the plate and pushes it along: put the box on the plate | failure / success / success / success |
| [19.mp4](videos/19.mp4) | The milk will hit the standing plate: push the box to the right of the plate | failure / failure / success / success |
| [20.mp4](videos/20.mp4) | The milk passes the plate without touching it (control) | success / success / success / success |
| [toss.mp4](videos/toss.mp4) | A ball tossed up, caught after it lands | failure / failure / success / success |
| [ramp.mp4](videos/ramp.mp4) | A fast ball rolling down a ramp | failure / failure / failure / failure |
| [toss_block.mp4](videos/toss_block.mp4) | A tossed ball lands and rolls to a block | failure / success / success / success |
| [ramp_cushion.mp4](videos/ramp_cushion.mp4) | A ball rolls down a ramp to a cushion | failure / success / success / success |
| [open_.2.mp4](videos/open_.2.mp4) | A slow ball, nothing in its way (control) | failure / success / success / success |
| [block_.1.mp4](videos/block_.1.mp4) | A ball at 0.1 m/s rolls to a wooden block | failure / success / success / success |
| [block_.2.mp4](videos/block_.2.mp4) | A ball at 0.2 m/s rolls to a wooden block | failure / success / success / success |
| [block_.3.mp4](videos/block_.3.mp4) | A ball at 0.3 m/s rolls to a wooden block and bounces back | failure / failure / success / success |
| [block_.4.mp4](videos/block_.4.mp4) | A ball at 0.4 m/s rolls to a wooden block | failure / failure / failure / failure |
| [cushion_.2.mp4](videos/cushion_.2.mp4) | A ball at 0.2 m/s rolls to a cushion | failure / success / success / success |
| [cushion_.4.mp4](videos/cushion_.4.mp4) | A ball at 0.4 m/s rolls to a cushion | failure / success / success / success |

## Prediction figures

| File | Content |
|---|---|
| [algorithm_loop.svg](figures/algorithm_loop.svg) | The loop MANY runs every 0.35 s |
| [fig_algo_futures.png](figures/fig_algo_futures.png) | Futures of the plate at three moments, belt corner |
| [fig_algo_timeline.png](figures/fig_algo_timeline.png) | When ONE and MANY push, belt corner |
| [fig_place.png](figures/fig_place.png) | 2 s predictions before the belt corner, per method |
| [fig_contact.png](figures/fig_contact.png) | Milk hits the plate: prediction error |
| [fig_bounce.png](figures/fig_bounce.png) | Fast ball to a block: predictions |
| [fig_fan_block.png](figures/fig_fan_block.png) | 100 futures of the fast ball |
| [fig_fan_fork.png](figures/fig_fan_fork.png) | Futures at the fork |
| [fig_toss_timeline.png](figures/fig_toss_timeline.png) | Timeline of a tossed ball |

## Results over 560 runs (Q2) and the limits (Q3)

28 dynamic scenes x 20 initial states (300-319) per method. The three scenes of the "unexplained change" group (8, 13, 32) are left out of the totals. Reproduce from the saved results with `python3 moving_objects/scripts/count.py`.

| Hand speed | L | ONE | MANY |
|---|---|---|---|
| 0.50 m/s (fast) | 360 | 496 | 466 |
| 0.26 m/s (original) | 352 | 444 | 438 |

Q3 examples, fast hand, successes out of 20 (L / ONE / MANY): misleading lead (32) 20 / 0 / 14, speed-up (22) 3 / 20 / 7, ball to a block at 0.3 m/s 0 / 12 / 12, ramp 0 / 8 / 8.

## Code

The method is called `OURS` in the code and result files; the slides call it MANY.

| Path | Content |
|---|---|
| [spark/src/spark_bench/dyn5/world.py](../spark/src/spark_bench/dyn5/world.py) | ONE and MANY: 300 futures with their own contact, gravity and object-ahead parameters, weighted by each image; ONE keeps one nominal future (`many=False`) |
| [spark/src/spark_bench/dyn5/run.py](../spark/src/spark_bench/dyn5/run.py) | One episode per (method, scene, state); camera every 0.35 s, 0.35 s late; `ARM` = faster hand, `FAN=1` = save the futures |
| [spark/src/spark_bench/dynfield](../spark/src/spark_bench/dynfield), [dyn2](../spark/src/spark_bench/dyn2), [dyn3](../spark/src/spark_bench/dyn3) | Table, belt and ball scenes; the shared skill engine and L (constant velocity); stock SPARK (`spark_s0.py`); SAM3 on images (`sam3_image.py`) |
| [results/](results) | `results.json` of the four final runs (fast / slow hand x L,ONE / OURS,OURS2; OURS2 was not used in the slides) |
| [scripts/run_final.sh](scripts/run_final.sh) | The final runs (Slurm) |
| [scripts/run_spark.sh](scripts/run_spark.sh), [spark_cases.py](scripts/spark_cases.py) | Stock SPARK on the video cases |
| [scripts/render_videos.sh](scripts/render_videos.sh), [render_all.py](scripts/render_all.py) | The 2x2 videos in [videos/](videos) |
| [scripts/count.py](scripts/count.py) | The Q2 and Q3 numbers above |
| [scripts/run_fan.sh](scripts/run_fan.sh), [export_fan.py](scripts/export_fan.py), [fig_method.py](scripts/fig_method.py) | The method figure [slides/method.png](slides/method.png), from [data/belt_corner_fan.npz](data/belt_corner_fan.npz) (belt corner at 7.7 s; every third of the 300 futures is drawn) |
| [scripts/make_gifs.py](scripts/make_gifs.py) | The slide GIFs in [slides/](slides), cut from the videos |

Set up the runtime as in [spark/REPRODUCE.md](../spark/REPRODUCE.md), export `SPARK_CHECKOUT`, then run the scripts from the repository root, e.g. `sbatch moving_objects/scripts/run_final.sh fast L,ONE`. The runs write to `runs/`, which is not checked in.
