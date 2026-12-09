# Visually guided rack placement

This specialist covers the instruction to place the cream-cheese carton on the wine rack. It assumes a blue carton on the tabletop and an elevated, light wooden slatted rack visible in the standard external RGB-D camera. Other instructions use the existing controller.

The policy estimates the table height from depth, segments the blue carton by color and height, and centers an open-gripper grasp on its visible footprint. It segments elevated brown wood separately and fits a plane to the upper portion of that point cloud. It projects the observed shelf footprint center onto the plane, carries the carton above the rack, lowers the hand at this location and releases. It uses the standard SPARK position and gripper controllers. It takes no object poses, goal-region coordinates, task-state indices or simulator success signals as inputs. The colors and geometry are specific to this tabletop layout.

The first implementation passed all three development episodes (official states 0–2) in the native simulator using a 20-step final settle. The state 0 final frame visibly shows the carton on the upper slats. The candidate was frozen at SHA-256 `351879412e88c303399731e108eb3f303082fb0ff960a6c5f8bb33b46467608a` before testing states 25–49. Those states were previously used for the published 141/250 comparison. The earlier project's aggregate rack failure analysis motivated the specialist, so this is retrospective validation on that benchmark.

The common evaluator then scored 4/5 development episodes after its 40-step settle. States 0, 1, 2 and 4 passed. State 3 failed. [Development episode records](../../../results/score-improvement/dev/rack) · [State 0 video](../../../results/score-improvement/dev/rack/task9-state0.mp4)

For the reported official comparison, use the common runner and its terminal scoring protocol from the project root. Each attempt should be retained, including any detection or motion failure.

```bash
source .cache/spark-avoidance-env.sh
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2
python spark/scripts/eval_visual_skill.py --task 9 --states {25..49} --output results/score-improvement/eval
```
