# Robot manipulation with visual feedback

We studied how camera feedback changes the outcome of language-guided manipulation. We started with VoxPoser on RLBench, then used SPARK on LIBERO-PRO to test pushing, placement and recovery when a destination moves. This was our CMSC848X project at the University of Maryland.

## SPARK on LIBERO-PRO

We ran each of ten Goal tasks from 25 official starting states, using local Qwen3.8-27B. LIBERO scored the final scene. Our VoxPoser port solved **26/250**, stock SPARK **116/250**, and SPARK with duplicate-mask filtering and camera-guided pushing **141/250**. The VoxPoser port used one view and one attempt. SPARK also had wrist feedback and retries.

The filter keeps overlapping drawer and handle detections when their masks identify different parts. The largest gain came on “push the cream cheese to the front of the stove.” Stock SPARK solved it 1/25 times and the modified policy solved it 17/25 times. On ten development starts, a fixed-length push scored 2/10 and a camera-guided push scored 8/10. [Per-task scores](results/heldout_per_task.csv), [push recording](results/media/push_state38_baseline_vs_ours.gif), [controller experiments](spark/docs/RESEARCH_LOG.md)

## VoxPoser on RLBench

On ten button presses and ten saucepan-lid trials, Qwen2.5-Coder-14B and 32B each finished **6/20**, Qwen3-Coder-30B finished **0/20**, and GPT-6.2 Sol finished **2/20**. Both Qwen2.5 models reached the success condition in 15 trials, but sometimes released the lid before the episode ended. We used the public RLBench demo. The paper used a separate SAPIEN benchmark. [Model settings and episode records](voxposer/rlbench_pilot/README.md)

When the simulator shifted a button 12 cm during a pause, continuing the original movement failed on all six starts for both frozen programs. Refreshing the target from the camera recovered 4/6 starts with the Qwen program and 6/6 with the GPT program. [Moving-button recording](voxposer/rlbench_pilot/reports/dynamic-media/moving-button.mp4)

## Bowl and rack placement

A fresh run of stock and modified SPARK scored **118/250** and **139/250**. On three difficult tasks we changed how SPARK picks the placement point. It fits the rim and estimates the interior height of a bowl, or aims at the lower visible slats of a rack.

| Task | Modified SPARK | Geometric alignment |
|---|---:|---:|
| Bottle in bowl, task 2 | 2/25 | 22/25 |
| Bottle in bowl, task 6 | 2/25 | 22/25 |
| Cream cheese on rack, task 9 | 2/25 | 12/25 |

The bowl tasks use the same instruction with different starting layouts. Alignment recovered 50 placements and lost none. Adding a controlled descent also scored 56/75. [Placement results](results/placement_eval/README.md), [static bowl comparisons](results/placement_eval/media/static-bowl-examples.md)

We also ran four instruction-specific skills on five tasks selected after inspecting the original failures. The skills solved 116/125. Qwen handled the other five tasks, bringing this separate run to **229/250**. [Skills and scorecard](results/score-improvement/README.md)

## Moving destinations

We shifted the bowl 6 cm halfway through transport and compared each policy on the same 50 starts with the bowl stationary. Early grasp failures count in both conditions.

| Policy | Stationary bowl | Moved bowl |
|---|---:|---:|
| Continue toward the old waypoint | 45/50 | 5/50 |
| Visually retarget the bowl | 45/50 | 30/50 |
| Retarget with a cached avoidance map | 41/50 | 30/50 |
| Retarget and rebuild the map | 43/50 | 32/50 |

Finding the bowl again raised the number of successful placements from 5 to 30. Refreshing the map gained four successes and lost two compared with caching it. [Moving-bowl recordings](results/placement_eval/media/README.md)

![Before and after the bowl shifted midway through transport in task 2, state 25](results/placement_eval/media/moving-t2-s25/bowl-shift.png)

On task 2, state 25, the robot missed the moved bowl when it kept the old target. Both policies that tracked the bowl placed the bottle successfully. [Watch the three runs](results/placement_eval/media/moving-t2-s25/comparison.mp4)

In a separate test across four object pairs, we paused the arm and shifted the destination 8–10 cm. The old waypoint scored 2/20, camera tracking 6/20, and SPARK's built-in monitor 8/20. On 20 fresh moved starts, a camera check that decided when to enable the monitor tied always enabling it at 6/20. Full replanning from the same starting plans scored 5/20 with Qwen and 7/20 with GPT-6.2 Sol. [Recovery methods and model comparison](results/moving-destination/README.md)

## Other experiments

| Experiment | What happened |
|---|---|
| [Continuously moving objects](moving_objects/README.md) | In 30 recorded scenes with drift, occlusion, collisions and bounces, stock SPARK succeeded twice. Constant-velocity prediction succeeded 21 times. Single-future prediction and multiple-future prediction with waiting each succeeded 27 times. |
| [Voxel avoidance](results/avoidance-gpt/README.md) | GPT-guided SPARK scored 7/20 with and without the map. In a separate path test, both methods tipped the bottle on three obstructed reaches. Raising the hand first cleared it each time. |
| [Placement verification](spark/docs/SPRINT12_REPORT.md) and [motion controls](spark/docs/FINAL_REPORT.md) | An adaptive verifier improved placement judgments but completed 10/21 episodes versus 12/21 with stock SPARK. We also tested release height, object tracking, push distance and friction. |
| [VoxPoser on RLBench](voxposer/README.md) and [clutter trials](voxposer/rlbench_pilot/README.md) | We tested slip recovery, program repair and whole-arm collision checks. With an obstacle moving into the arm's path, resuming scored 0/6, standard replanning 6/6, and value-map replanning 5/6. |
| [Planner replay](planner_study/README.md) and [frontier models](spark/docs/FRONTIER_PILOT.md) | Claude programs solved 8/12 RLBench cases selected from six Qwen successes and six failures. On one matched LIBERO push, both Qwen and GPT failed with stock SPARK and succeeded with camera-guided pushing. |
| [RoboStream memory](robostream/REPORT.md) | While a box hid a stationary block for 21 frames, RoboStream's memory returned no position. The last visible depth estimate located the block within 2.83 cm. |

OpenAI usage across the RLBench trials, SPARK pilot, avoidance runs and moving-destination studies totaled **$7.35 for 458 requests**. [RLBench ledger](voxposer/rlbench_pilot/reports/dec01/costs.json), [SPARK pilot](spark/docs/FRONTIER_PILOT.md), [avoidance receipts](results/avoidance-gpt/api-usage.csv), [moving-destination receipts](results/moving-destination/frontier-receipts.csv)

## Running the experiments

Check all 1,050 placement outcomes from the recorded simulator results with Python 3:

```bash
python3 spark/analysis/audit_placement.py results/placement_eval --require-complete
```

For new runs, see the [SPARK setup and evaluation commands](spark/REPRODUCE.md) or the [VoxPoser pilot setup](voxposer/rlbench_pilot/README.md#run-on-the-cluster).

This project builds on [SPARK](https://github.com/CWRU-AISM/sparkbot), [VoxPoser](https://github.com/huangwl18/VoxPoser), and [RoboStream](https://github.com/yu2hi13/RoboStream).
