# Raising the hand before crossing a standing bottle

Across three LIBERO starting states with a valid setup, a fixed 20 cm lift kept the bottle upright and the hand reached its target. The direct controller and the voxel-map controller both tipped the bottle onto its side in every one of those states. [Watch the matched state 0 replay](comparison.mp4) · [All 15 attempted runs](episodes.csv)

| Result on the three matched crossings | Direct SPARK | Voxel map | Lift, cross, lower |
|---|---:|---:|---:|
| Hand reached the target within 1 cm | 3/3 | 3/3 | 3/3 |
| Crossings with zero robot–bottle contact | 0/3 | 0/3 | 3/3 |
| Final bottle tilt from vertical | 90.02° | 90.02° | <0.001° |
| Longest excursion of bottle body origin | 3.95 cm | 3.95 cm | <0.001 mm |
| Simulated time from start of motion to target | 1.25–1.35 s | 1.15–1.60 s | 2.85 s |

The three controllers used the same official LIBERO-PRO Goal task 1 scene, the original standing bottle and the same open, empty gripper. We placed the hand 14 cm in front of the bottle and commanded a 28 cm crossing with a common endpoint. Direct SPARK and the original voxel-map planner used their existing transit routines. The third controller first raised the hand vertically, moved over the endpoint, then lowered the hand. It used the same position controller and requested a height 20 cm above the higher of the starting hand and the target, capped at the map workspace ceiling. The cap did not activate. Each successful raised transit traveled at approximately 1.21 m world height. The scripted comparison used no API calls or object masks.

| Official state | Setup | Direct contact steps | Map contact steps | Raised contact steps |
|---|---|---:|---:|---:|
| 0 | Within tolerance | 23 | 44 | 0 |
| 1 | Missed the staging point by 8.05 cm | — | — | — |
| 2 | Within tolerance | 17 | 106 | 0 |
| 3 | Within tolerance | 21 | 31 | 0 |
| 4 | Missed the staging point by 1.34 cm | — | — | — |

The initial pilot specified states 0–2, with state 0 as the original failure case. We then ran states 3–4 with the same lift and acceptance criteria to cover the full five-state development split. Every controller used identical starting joint positions, joint velocities and target coordinates within each state. A valid setup required the hand to reach the staging point within 1 cm and the bottle origin to move at most 2 mm during staging. States 1 and 4 failed the shared setup for all three arms. Counting all five requested states, the raised controller produced three verified clean crossings. The three valid starts had the same designed obstacle geometry, with no overhead obstruction. A complete pick-and-place episode and carrying an object would test additional capabilities.

The simulator checked robot–bottle contact every 2 ms during transit and the one-second hold afterward. The counters report physics steps with any such contact. All observed contacts occurred during transit. The final tilt uses the bottle's longitudinal axis. The simulator reports motion duration up to arrival, excluding the hold.

## When could SPARK choose the raised route?

In state 0, a depth view taken before staging the hand captured the bottle up to 15.8 cm above the table. After staging, the hand obscured most of the bottle and the map retained only its bottom 2.9 cm. Across 201 sampled points on the direct crossing, the earlier map flagged 70 as blocked and the later map flagged zero. Both views flagged zero points on a separate route going away from the bottle. On that route direct SPARK left the bottle upright but stopped 5.38 cm short of its target. The route check used depth alone. Simulator labels were used afterward to measure how much of the bottle each camera had seen. [Visibility measurements](visibility/measurement.json) · [Reproduce the check](visibility/check.py)

A proposed SPARK controller would keep the earlier observation while the hand obscures that region, check the remaining route after a pause, and lift if the straight route is blocked and the raised route is clear. The tests above establish the lift result and examine the route-selection rule separately. A full-task comparison should reuse the same GPT action plan and include both unchanged scenes and scenes with an object moved during the pause.

Run from the 848x project root, passing each desired state to the same script.

```bash
source .cache/spark-avoidance-env.sh
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2
for state in 0 1 2 3 4; do
    python results/avoidance-gpt/raised-transit/reproduce.py --state "$state"
done
```
