# Visual feedback for SPARK on LIBERO-PRO Goal

On 10 tasks and 25 held-out initial states per task, stock SPARK completed **116/250** episodes. Keeping distinct part masks and checking the object's position while pushing raised that to **141/250**. The largest change came on task 5, where the robot had to push the cream cheese in front of the stove. Success rose from **1/25 to 17/25**. Our VoxPoser port completed **26/250** on the same states. [Per-task counts](../../results/heldout_per_task.csv)

## What we changed

Stock SPARK discards candidate masks whose centers are less than 30 pixels apart. This can discard a drawer handle together with the drawer face, even when their masks scarcely overlap. With `--iou-dedupe`, the robot merges candidates only when their mask intersection over union reaches 0.5. In state 33, preserving the handle mask made the robot pull the requested bottom drawer. [Drawer mask comparison](../html_experiments/drawer_mask_probe/NOTES.md)

Stock SPARK estimates how far the pushed object moves from gripper travel. With `--push-servo`, it looks for the object every 5 cm during contact and stops the stroke when the observed object is within 1 cm of the target along the push direction, or has passed it. Between attempts it uses the observed horizontal position to aim again, up to four attempts. Both controllers use the same target and the same inherited offset for the region in front of the stove. Feedback can correct a short or long push while still aiming at the wrong point. [Push controller](../src/spark_bench/libero_pro/primitives/push.py) | [Push measurements](../html_experiments/push_figures/NOTES.md)

## Held-out comparison

We fixed the two changes before running official initial states 25–49. The three policies used the same local Qwen3.8-27B-W4A16 planner, state resets, 2,000-step budget and final simulator goal predicate. Each task and state contributed one score per policy.

| Task | VoxPoser port | Stock SPARK | SPARK + mask IoU and push feedback |
|---|---:|---:|---:|
| 0. Open bottom drawer | 0 | 19 | 25 |
| 1. Plate on stove | 0 | 25 | 25 |
| 2. Bottle in bowl | 2 | 3 | 3 |
| 3. Open top drawer and put cheese inside | 0 | 22 | 25 |
| 4. Plate on drawer top | 0 | 12 | 12 |
| 5. Push cheese to front of stove | 1 | 1 | 17 |
| 6. Bottle in bowl | 1 | 5 | 5 |
| 7. Turn off stove | 0 | 7 | 7 |
| 8. Bottle on plate | 7 | 20 | 20 |
| 9. Cheese on rack | 15 | 2 | 2 |
| **Total** | **26** | **116** | **141** |

The modified policy gained 26 paired successes and lost one (two-sided exact sign test, p = 4.17 × 10⁻⁷). Seven tasks had the same total as stock. The planner sometimes produced different trees across runs, so the combined comparison cannot assign every changed outcome to one flag. On task 9 the VoxPoser port had the strongest result, 15/25. Stock SPARK often released the cheese on the cabinet or the wrong part of the rack.

Our VoxPoser adapter uses one external RGB-D view, SAM3, one attempt and replanning every five waypoints. SPARK has wrist verification, benchmark-derived grounding phrases and retries. The port reused an earlier detection 1,062 times and aborted 25 episodes when it lacked an earlier detection. Across the 250 episodes, 45 ran for at least 1,990 simulator steps and 44 were marked budget-exhausted. This comparison measures our LIBERO-PRO implementations. The VoxPoser paper used its own evaluation. [Recomputed results and adapter details](../html_experiments/recompute/NUMBERS.md)

## Earlier comparisons

We used official states 0–4 to compare stock SPARK (18/50), adding a placement controller (23/50), using mask IoU alone (21/50), and combining placement with IoU (26/50). The placement controller adjusted the release target and height and tried to center the gripper. Its gain varied by state.

| Controller on states 5–14 | Successes out of 100 | Gained / lost vs stock |
|---|---:|---:|
| Stock SPARK | 47 | — |
| Push feedback | 56 | 9 / 0 |
| Mask IoU | 52 | 6 / 1 |
| Placement controller | 46 | 7 / 8 |
| Placement + mask IoU | 51 | 12 / 8 |
| Placement + mask IoU + push feedback | 60 | 21 / 8 |

Some of these states had already appeared in the verifier tests. The placement controller helped on the drawer top and hurt both bottle-in-bowl tasks. Tracking the held object during placement also gave 46/100. Disabling horizontal corrections produced almost the same results across the six placement tasks, implicating release height and target. The final comparison kept only mask IoU and push feedback.

On task 5, states 15–24, a single fixed-length push succeeded 2/10 at nominal alignment and 0/10 with a 4 cm lateral offset. Push feedback succeeded 8/10 and 9/10 on those same states. The feedback controller also had more attempts than the fixed-length control. The stock SPARK arm above provides the comparison with equal attempt limits. [Additional controls and failure cases](RESEARCH_LOG.md) | [Setup and replay](../REPRODUCE.md)
