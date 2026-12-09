# Moving objects: figures and videos

Simulation results for moving objects. L: constant velocity. ONE: our model with one future and no waiting. MANY: many futures, waits before push / place. SPARK: original.

`videos/`: one per scene, the same initial state for all methods; SPARK top left, L top right, ONE bottom left, MANY bottom right.

| Video | Scene | This run: SPARK / L / ONE / MANY |
|---|---|---|
| `videos/1.mp4` | Table: constant velocity: Everything stands still: put the box on the plate | success / success / success / success |
| `videos/2.mp4` | Table: constant velocity: A drifting box: pick it up and put it on the plate | failure / success / success / success |
| `videos/3.mp4` | Table: constant velocity: The plate drifts: put the box on it | failure / success / success / success |
| `videos/4.mp4` | Table: constant velocity: The box drifts behind the milk carton, hidden for a while | failure / success / success / success |
| `videos/7.mp4` | Table: constant velocity: Push the box next to a drifting plate | failure / success / success / success |
| `videos/15.mp4` | Table: constant velocity: The box rides past a standing plate | failure / success / success / success |
| `videos/16.mp4` | Table: constant velocity: The box overtakes a moving plate | failure / success / success / success |
| `videos/17.mp4` | Table: constant velocity: Box and plate move towards each other | failure / success / success / success |
| `videos/21.mp4` | Table: non-uniform: Belt corner: the plate follows the milk, which has already turned at the corner | failure / failure / success / success |
| `videos/22.mp4` | Table: non-uniform: The plate suddenly speeds up, as the milk ahead did (the cost of waiting) | failure / failure / success / failure |
| `videos/23.mp4` | Table: non-uniform: Stop station: the plate stops for 1.5 s and goes on, as the milk ahead did | failure / failure / success / success |
| `videos/24.mp4` | Table: non-uniform: Shuttle: the plate moves back and forth; its own past shows the pattern | failure / failure / success / success |
| `videos/25.mp4` | Table: non-uniform: Corner pick: the box rides round a corner where the milk turned; pick it up | failure / success / success / success |
| `videos/26.mp4` | Table: non-uniform: Fork: the milk ahead turned off, the bottle went straight; the plate does one or the other | failure / success / success / success |
| `videos/8.mp4` | Table: change without warning: The drifting box suddenly stops, with a short jerk back | failure / success / success / success |
| `videos/32.mp4` | Table: change without warning: Misleading lead: the milk ahead turns on another belt, the plate goes straight | failure / success / failure / success |
| `videos/18.mp4` | Table: objects push each other: The milk drives into the plate and pushes it along: put the box on the plate | failure / success / success / success |
| `videos/19.mp4` | Table: objects push each other: The milk will hit the standing plate: push the box to the right of the plate | failure / failure / success / success |
| `videos/20.mp4` | Table: objects push each other: The milk passes the plate without touching it (control) | success / success / success / success |
| `videos/toss.mp4` | Flight and slope: A ball tossed up, caught after it lands | failure / failure / success / success |
| `videos/ramp.mp4` | Flight and slope: A fast ball rolling down a ramp | failure / failure / failure / failure |
| `videos/toss_block.mp4` | Flight and slope: A tossed ball lands and rolls to a block | failure / success / success / success |
| `videos/ramp_cushion.mp4` | Flight and slope: A ball rolls down a ramp to a cushion | failure / success / success / success |
| `videos/open_.2.mp4` | Something in the way: A slow ball, nothing in its way (control) | failure / success / success / success |
| `videos/block_.1.mp4` | Something in the way: A ball at 0.1 m/s rolls to a wooden block | failure / success / success / success |
| `videos/block_.2.mp4` | Something in the way: A ball at 0.2 m/s rolls to a wooden block | failure / success / success / success |
| `videos/block_.3.mp4` | Something in the way: A ball at 0.3 m/s rolls to a wooden block and bounces back | failure / failure / success / success |
| `videos/block_.4.mp4` | Something in the way: A ball at 0.4 m/s rolls to a wooden block | failure / failure / failure / failure |
| `videos/cushion_.2.mp4` | Something in the way: A ball at 0.2 m/s rolls to a cushion | failure / success / success / success |
| `videos/cushion_.4.mp4` | Something in the way: A ball at 0.4 m/s rolls to a cushion | failure / success / success / success |

`figures/`:

| File | Content |
|---|---|
| `algorithm_loop.svg` | The loop MANY runs every 0.35 s |
| `fig_algo_futures.png` | Futures of the plate at three moments, belt corner |
| `fig_algo_timeline.png` | When ONE and MANY push, belt corner |
| `fig_place.png` | 2 s predictions before the belt corner, per method |
| `fig_contact.png` | Milk hits the plate: prediction error |
| `fig_bounce.png` | Fast ball to a block: predictions |
| `fig_fan_block.png` | 100 futures of the fast ball |
| `fig_fan_fork.png` | Futures at the fork |
| `fig_toss_timeline.png` | Time line of a tossed ball |
