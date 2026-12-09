# Using local support and an earlier view of the target

We tested whether a pre-placement view could help when the released object hid its target. Two depth-based verifiers checked the same placements. The one using only current observations abstained on 9 of 21. Adding a recent view of the target reduced that to 4 and raised agreement with the simulator from 11/21 to 14/21. Qwen had the highest agreement on these states, 18/21.

## Geometry

The local verifier (V2) searches for support within 2 cm of the bottom of the object. A visible depth gap greater than 1.5 cm is evidence that the object is floating. If the support might simply be hidden, the verifier abstains. The earlier verifier (V1) used the convex hull of the visible support.

The temporal verifier (V3) adds a target point cloud captured after opening a drawer or grasping the object, before the placement motion. It checks target identity and 3D alignment before fusing the two clouds. The local check requires a detection confidence of 0.25. V3 can use a weak observation at 0.10 when it agrees with the earlier cloud. In three drawer trials, opening moved the target 6.4–6.9 cm from its initial position. The check rejected that initial view. A view taken after opening aligned within 1.4 mm and verified all three placements. [Verifier implementation](../src/spark_bench/libero_pro/perception/relation_verifier.py)

## Fresh initial states

We first compared against the [35 earlier observations](SPRINT11_REPORT.md), then froze the verifier before collecting states 5–7 on the same seven tasks. The 21 fresh observations had 11 positive and 10 negative BDDL labels at verification time. Abstentions count against agreement.

| Verifier | Agreement | Failed placements accepted | Correct placements rejected | Abstentions | Mean latency |
|---|---:|---:|---:|---:|---:|
| Stock SPARK | 16/21 | 4/10 | 0/11 | 1 | 394 ms |
| Qwen3.8-27B | 18/21 | 3/10 | 0/11 | 0 | 1,581 ms |
| V1, global support | 17/21 | 1/10 | 1/11 | 2 | 1,952 ms |
| V2, local support | 11/21 | 0/10 | 1/11 | 9 | 24 ms |
| V3, local support and prior view | 14/21 | 1/10 | 2/11 | 4 | 62 ms |

On the 15 cases where the instruction and BDDL predicate named the same relation, agreement was 12/15 for stock SPARK, 13/15 for Qwen, 12/15 for V1, 7/15 for V2 and 10/15 for V3. One bottle was still settling at verification time. Some rack placements supported the object outside the specified goal region. [Collection job](../slurm/sprint11_1__collect_fresh_eval.sbatch) | [Qwen evaluation job](../slurm/sprint11_1__run_b1_fresh.sbatch)

Nearest-neighbor queries account for much of the speed difference between the two geometric implementations. On 4,000 × 1,500 points, a SciPy KD-tree reproduced the dense distances in 2.87 ms using 0.077 MB, compared with 809.30 ms and 228.88 MB for the dense calculation. On 50,000 × 10,000 points the KD-tree took 36.38 ms and 0.844 MB. [Geometric tests](../src/spark_bench/tests/test_relation_verifier.py) | [Closed-loop evaluation](SPRINT12_REPORT.md)
