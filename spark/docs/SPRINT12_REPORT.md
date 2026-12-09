# Using the placement check to trigger recovery

The adaptive check agreed with the simulator on **17/21** first placement checks after re-observation or fallback, up from **14/21** for stock SPARK. When the robot acted on those decisions, it finished **10/21** episodes successfully, compared with **12/21** for stock SPARK. Detecting a problem helped only when the robot could fix it.

## Protocol

Each of four verifiers controlled the same SPARK behavior tree on seven LIBERO-PRO Goal tasks (1, 2, 3, 4, 6, 8 and 9) and official states 5–7. All 84 episodes ran under the strict protocol. Recovery used observations. The simulator scored the placement at verification time and the episode after execution.

Stock SPARK checks the horizontal footprint. The Qwen verifier reads two RGB images and gripper aperture. The single-shot geometry check uses [current and pre-placement depth](SPRINT11_1_REPORT.md). The adaptive version lets the object settle for 12 steps, takes a view, then waits another 10 steps if needed. It triggers recovery after two geometric violations. For an ambiguous result it asks Qwen once. Persistent uncertainty allows the tree to continue. A coverage check rejects old target points whose overlap with the current view is too small to establish that the target stayed put. [Implementation](../src/spark_bench/libero_pro/perception/adaptive_verify.py) | [Behavior-tree tests](../src/spark_bench/tests/test_closed_loop_adaptive.py)

| Outcome across 21 episodes per method | Stock SPARK | Qwen | Geometry | Adaptive |
|---|---:|---:|---:|---:|
| Successful final episodes | 12 | 11 | 9 | 10 |
| First check agreed with the simulator | 14 | 13 | 13 | 17 |
| Episodes with placement recovery | 5 | 8 | 8 | 10 |
| Successful recoveries after an explicit failure verdict on a bad placement | 1/4 | 1/5 | 0/5 | 1/8 |
| Model calls for verification | 0 | 20 | 0 | 4 |
| Model calls for all purposes | 55 | 76 | 53 | 61 |
| Mean simulator steps | 1,074 | 1,205 | 1,109 | 1,297 |
| Timeouts | 1 | 2 | 1 | 1 |

## What the robot did

- On task 1, state 6, the first attempt left the plate about 1 cm from its starting position. The adaptive check detected the missing support, and the retry placed the plate on the stove. Across all four methods, recovery rescued 3 of 22 bad placements that had an explicit failure verdict. Including two abstentions followed by retries gives 3 of 24.
- On task 2, state 6, the tall bottle stood inside a shallow bowl. Most of its body was above the rim. The adaptive check saw too little occupied volume and retried, knocking the bottle out.
- On task 8, state 7, the bottle lay across the plate rim. The benchmark accepted that contact. A retry disturbed it. These two false alarms account for both final successes lost relative to stock SPARK.
- The adaptive check consulted Qwen on four ambiguous cases. All four were genuine failures. Before re-observation or fallback its first observations agreed with the evaluator in 13/21 cases. It also recognized a valid placement on task 8, state 6, after settling. On task 9, the cheese could rest on the rack structure outside the slot that the evaluator scores.

[Pilot launcher](../slurm/sprint12__pilot_array.sbatch), [placement and recovery tests](../src/spark_bench/tests/test_closed_loop_adaptive.py)
