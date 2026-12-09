# A controlled transit across a wine bottle

The open hand crossed the bottle from front to back on one scripted transit in native LIBERO. Both controllers made physical contact and reached their common target. The original wine bottle was in its official reset position on Goal task 1, state 0. The test stages the hand on one side of the bottle and requests a point on the other side at the same height. It measures the hand motion alone. [Side-by-side replay](across-bottle/comparison.mp4) · [Measurements](across-bottle/measurement.json)

| Measured result | Direct SPARK | SPARK with map |
|---|---:|---:|
| Palm–bottle contact during transit, physics steps | 23 | 44 |
| Palm–bottle contact during final hold, physics steps | 0 | 0 |
| Final bottle tilt from vertical, verified by replay | 90.02° | 90.02° |
| Maximum displacement of the bottle body origin | 3.95 cm | 3.95 cm |
| Hand position error at end of transit | 0.48 cm | 0.12 cm |

Both runs started from identical simulator joint positions and velocities. The hand was within 0.69 cm of its staging position and the bottle moved less than 2 mm during setup. The map used native external and wrist camera depth, with no object masks. Its predicted minimum clearance was 8.12 cm. MuJoCo registered contact between the gripper palm and three bottle collision geometries in both runs. The camera views use the same crop and clock. The contact counter accumulates at every physics step during transit and through a 20-control-step hold. Task completion was outside this motion test. No model calls were made.

An earlier staging attempt approached along the side of the table. The hand missed the intended staging height by 16.5 cm. We excluded that setup before comparing the low transit across the bottle. [Staging record](staging-pilot/measurement.json)

From the 848x project root, reproduce the physics and encode the video with:

```bash
source .cache/spark-avoidance-env.sh
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2
python results/avoidance-gpt/controlled-transit/reproduce.py
module load ffmpeg/7.1
python results/avoidance-gpt/controlled-transit/render.py
```
