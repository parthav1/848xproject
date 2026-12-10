# Does the voxel avoidance map help SPARK?

**On the standard scenes, both controllers solved 7/20 episodes.** Adding the map changed which episodes succeeded. It gained four successes and lost four. Both arms used GPT-6.2 Sol and real SAM3 detections. LIBERO's final task predicate determined success.

| LIBERO-PRO Goal task | Map off | Map on |
|---|---:|---:|
| 1. Plate on stove | 4/5 | 2/5 |
| 2. Wine bottle in bowl | 1/5 | 1/5 |
| 8. Wine bottle on plate | 0/5 | 2/5 |
| 9. Cream cheese on rack | 2/5 | 2/5 |
| **Total** | **7/20** | **7/20** |

The comparison used the same five official development states (0–4) per task. Each arm generated its own GPT plan. Turning on avoidance changes both the prompt and the robot's free-space approach. Only one of the 20 pairs had matching initial action trees after removing avoidance-specific parameters. The scores measure the complete system with the flag off or on.

**What happened during motion.** The map-on arm requested 42 paths across the standard scenes. A* found 38. Three goals were outside the mapped workspace and used a direct move. One request aborted because a path could not be found. On 7 of the 38 found paths, a straight-line alternative intersected the inflated obstacle map in a 200-sample check. That is a geometric diagnostic; physical contact was measured separately in the bottle test.

**Why the two bottle placements scored differently.** On task 2, state 4, both runs grasped the bottle and brought it to the bowl. Their GPT action trees matched after dropping the optional clearance settings. The map planned a 10.0 cm approach to the hover point above the bowl. A direct approach from the same start measured 7.95 cm, and all 200 samples along it were in free space on the saved map. The direct approach to the bottle was also clear. This episode provides no evidence of a prevented collision.

The score changed during release and settling. At the first sampled gripper-opening command, the bottle and bowl centers were 6.27 cm apart horizontally with the map off and 3.17 cm apart with it on. They finished 4.13 cm and 0.64 cm apart, respectively. LIBERO requires less than 3 cm, with the bottle above and touching the bowl. Its scoring rule allows a tilted bottle. We selected this clip after seeing the scores. Across all five starting states for the bottle task, each controller succeeded once. [Release trace and final frames](bottle-bowl-example/placement.png), [Side-by-side video](bottle-bowl-example/comparison.mp4)

**An example where it lost a success.** On task 1, state 0, the baseline grasped the plate rim and placed the plate on the stove. With the map on, GPT selected a different grasp point. All four requested paths were found, but the robot twice closed on empty space and never finished the task. [Episode-level results](episodes.csv)

## What happened with a bottle in the approach?

We moved the existing wine bottle into the hand-to-plate approach before running the policy on task 1, development states 0–2. Both arms received identical object positions after settling. The measured relocation was 7.2, 7.7 and 3.9 cm respectively. [Before-and-after camera images](clutter-scenes.png)

| Bottle test | Map off | Map on |
|---|---:|---:|
| Task successes | 3/3 | 2/3 |
| Episodes with observed robot–bottle contact | 0/3 | 0/3 |
| Control steps with observed contact | 0/1,686 | 0/3,009 |

The bottle stayed stationary to numerical precision in all six episodes. The map found all nine requested paths. On the one failed map-on run (state 2), the robot closed its gripper on empty space and later failed to reach a grasp point. Contacts were sampled at control-step boundaries and can miss shorter contacts. With zero observed contacts in the baseline, these scenes provide no evidence of a collision reduction. [Matched clutter video](comparison.mp4), [Voxel map and planned path](map.png)

**Where the map changed the route.** In clutter state 0, the robot was carrying the plate to the stove. The saved map called for 13.2 cm of clearance around the hand to account for the plate. A straight line between the planned start and hover point came within 11.5 cm of an occupied voxel. The planned detour kept about 16.6 cm of clearance. The baseline hand also curved during execution. Across the 15 recorded hand positions per arm for the stove approach, including descent, the smallest distances on that same map were 15.5 cm with the map off and 15.4 cm with it on. Both controllers completed the episode. Across the 20 standard pairs, none of the four map-only successes had a saved approach where the sampled straight line entered a blocked voxel. [Saved voxel map and planned waypoints (.npz)](maps/trial0_9376_move1.npz), [clearance along the two routes](plate-route.png), [paired results](episodes.csv)

An earlier scripted experiment reported a task-success gain with the same avoidance module. The team placed a bottle halfway along the approach to the plate, used simulator-provided object masks, and held the pick-and-place plan fixed. On three starting states the baseline placed the plate on the stove once and the map-on arm did so three times. On the original layouts both scored 3/3. Neither arm registered a robot–distractor contact in the scripted test. [Scripted experiment, Run 2](../../spark/html_experiments/avoidance_probe/NOTES.md)

**Direct collision check.** In a separate diagnostic, we gave the open gripper a fixed 28 cm move across the standing bottle in the original task 1, state 0 scene. Both runs started from identical joint and object states and reached the target within 5 mm. The depth-based map estimated 8.1 cm of minimum clearance along its planned path. MuJoCo recorded the palm touching the bottle for 23 physics steps with the map off and 44 with it on. Peak bottle displacement was 3.95 cm in each run. This scripted transit used no language model or object masks. An earlier setup along the other axis failed to reach its starting pose and was excluded. [Contact measurements and geometry names](controlled-transit/across-bottle/measurement.json)

## Verification, costs and files

For the follow-up with a fixed 20 cm lift, see the [three-controller transit test](raised-transit/README.md) and [synchronized video](raised-transit/comparison.mp4). The hand reached its target and the bottle stayed upright in all three layouts where the common starting pose was reachable. Five layouts were attempted.

- All 46 episodes had a confirmed GPT-6.2 Sol plan, a matching provider receipt and a LIBERO terminal score. Initial free-object coordinates matched in all 23 pairs. The 37 episodes with an optional plan-verification block rejection are flagged in the CSV. SPARK used its default verification handling, and LIBERO supplied the reported final scores. [Per-episode data](episodes.csv), [Aggregate counts and provenance](summary.json)
- OpenAI usage was **$2.7942175 for 60 responses** against a $3.75 experiment cap. Including earlier project runs, the ledger total was **$3.4881043**, with no outstanding reservations. [API usage by call](api-usage.csv)
- The standard runs used Slurm jobs `8766692` and `8766696`. The clutter run used `8766769`. A launcher edit caused a shell error after the last official result had been written. The launcher now snapshots its script. CPU job `8766832` verified and reused all six saved results with zero new model calls.
- The native simulator used MuJoCo 3.4.0, robosuite 1.4.1 and Torch 2.10.0. The benchmark and metering test suite passed 318 tests. Raw scores, maps and frames are under `runs/avoidance-gpt-v1/` in the shared project directory. [Evaluation commands and setup](../../spark/docs/AVOIDANCE.md)
