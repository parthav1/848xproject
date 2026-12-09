# SPARK controller experiments

Of the 53 stock-SPARK failures on Goal states 5–14, 37 ended with every primitive reporting success. All ten pushes and all ten rack placements in this group missed their goals. Four more failures opened the wrong drawer. We tested whether the planner had bound the wrong object, the controller had executed the wrong motion, or the robot could recognize and recover from a bad outcome. [Main comparison](FINAL_REPORT.md) | [Closed-loop verifier experiment](SPRINT12_REPORT.md)

## Grounding the drawer, knob and rack

| Experiment | Outcome |
|---|---|
| Geometric fallback for the bottom drawer | A band on the cabinet face selected the right drawer in three previously failed development states. The bottom drawer moved 12.5–13.4 cm, short of the 14 cm scoring threshold. Both arms finished 7/10. Shifting the hook outward also failed. |
| Keep more text prompts | Disabling adaptive prompts gave 17/40 on development states 1000–1003, compared with 18/40 for stock. Voting over candidate placements also gave 17/40. |
| Keep masks for distinct parts | Using mask overlap to remove duplicates gave 19/40, including 4/4 bottom-drawer successes. Requiring a part to lie within the box of the visible whole hurt drawer and knob grounding and reduced the score to 17/40. |
| Choose among rack or knob crops with Qwen | SAM3 had already found the correct rack. The failure was choosing where to place the cheese. A real knob candidate appeared in only 2/10 states. Qwen sometimes scored a cheese-box crop above the knob. |

A drawer handle and the drawer face can have centers only 22 pixels apart and almost no mask overlap. Rerunning perception on four saved states reproduced which masks each rule kept. In the separate stock survey, the Spatial suite gave 28/30 and Object gave 29/30 across three development states per task. [Drawer masks and anchors](../html_experiments/drawer_mask_probe/NOTES.md)

## Placing objects

- **Bottle in bowl.** Of 13 stock failures across tasks 2 and 6 on states 5–14, seven bottles ended 3–5 cm from the bowl center, often on the rim. Six ended 11–22 cm away after a slip or drop. Across six placement tasks on separate development states, stock succeeded 20/36, correction from gripper position succeeded 18/36 and correction from the held object's position succeeded 19/36.
- **Cheese on rack.** Stock SPARK uses the top of a tall object's mask as its anchor. On the leaning rack that point lay 9–12 cm from the goal region in all ten inspected states. Using the median of all mask points placed the estimated center inside the region in 10/10. On six tasks across fresh states 15–24, stock, the placement controller and the median variant scored 27/60, 29/60 and 28/60. The cheese still had to land in a tilted slot only 4.4 cm wide. The [later placement study](../../results/placement_eval/README.md) tested a different support-region controller.

## Pushing under varied conditions

| Test | Fixed-length push | Push feedback |
|---|---:|---:|
| Cream cheese, states 15–24 | 2/10 | 8/10 |
| Same states, first push offset by 4 cm | 0/10 | 9/10 |
| Development states, table friction ×0.3 | 0/16 | 9/16 |
| Development states, nominal friction | 3/8 | 7/8 |
| Development states, table friction ×3 | 5/8 | 5/8 |

The fixed-length control shares the aim point and uses one stroke. The feedback controller can reobserve and retry. Only table-object friction changed in the stress tests. Estimating how far the cheese would coast after release gave the same outcomes at every friction setting. The measured coast was 0–3 cm. At low friction the object sometimes moved out of the detector's search radius. [Controller traces and geometry](../html_experiments/push_figures/NOTES.md)

A single-frame Qwen stop check failed on all six development pushes and never said the target had been reached in 29 calls. Geometric feedback succeeded 5/6. Letting the controller read the simulator's goal flag, strictly as a diagnostic, gave 6/6.

The plate uses a different primitive that drags it from inside the rim. It succeeded 5/10 with stock SPARK. After three iterations on the same states, searching near the middle of the drag path brought that to 6/10. A single drag consumed about 1,460 of 2,000 simulator steps, leaving little room for a second try. Increasing simulated drawer damping from 0 to 50 to 200 changed drawer success from 8/8 to 8/8 to 5/8. The largest repeatable control gain was for pushing the cream cheese. [Held-out results](../../results/heldout_per_task.csv)
