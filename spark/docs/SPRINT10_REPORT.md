# Strict SPARK baseline and failure analysis

Stock SPARK completed **22 of 50** LIBERO-PRO Goal episodes on initial states 0–4. Each task and state ran once. One episode timed out. Median wall time was 41.4 s per episode (90th percentile 69.7 s), including 18.8 s for planning and 3.2 s for perception. The median episode used three model calls.

| Task | Instruction under the task perturbation | Successes out of 5 |
|---:|---|---:|
| 0 | Open the bottom drawer | 2 |
| 1 | Put the plate on the stove | 5 |
| 2 | Put the wine bottle in the bowl | 2 |
| 3 | Open the top drawer and put the cream cheese inside | 5 |
| 4 | Put the plate on the drawer top | 1 |
| 5 | Push the cream cheese to the front of the stove | 0 |
| 6 | Put the wine bottle in the bowl | 1 |
| 7 | Turn off the stove | 1 |
| 8 | Put the wine bottle on the plate | 4 |
| 9 | Put the cream cheese on the rack | 1 |

The task perturbation changes the instruction associated with a nominal task name. For example, tasks 2 and 6 both request the bottle in the bowl. They retain separate initial states. The [later controller comparison](FINAL_REPORT.md) used the same states with pick re-grounding off and got 18/50. Sampled plans can also differ between runs.

## Protocol

The strict setting `wvrb_ph_rgs_pc_mf` enables wrist verification, relation binding, phrase expansion, pick re-grounding with a 5 cm gate, behavior-tree postconditions and the motion fix. The policy used sensor readings to decide when to retry. Simulator success was read for the final score. Mid-episode predicate labels were available for analysis only. The upstream example in [the reproduction run](SPRINT9_REPORT.md) used oracle retries.

A strict check on the Object basket example finished successfully in 578 steps. Its grasp check accepted a 4.25 cm gripper aperture while the evaluator's task predicate was still false. [Single-episode job](../slurm/runs__sprint10_cp2.sbatch) | [Goal job](../slurm/sprint10_goal__goal_array.sbatch)

## What went wrong

- In 9 of the 28 failures, the placement check accepted an incorrect placement and the tree ended without retrying.
- Eight failures involved drawer opening or pushing. Neither primitive checked its outcome. All five pushes reported completion without reaching the requested region.
- Seven episodes timed out or exhausted their recovery budget. Six reached 1,990 simulator steps, usually after repeated unsuccessful grasps or a failed search.
- In task 4, state 2, the placement check rejected a valid placement. Two replans disturbed the object and the episode failed. In task 7, state 2, the grasp check accepted a gripper aperture while the robot held the stove button instead of the intended object.

These trace observations do not classify every failure. They motivated a [direct comparison of placement verifiers](SPRINT11_REPORT.md).
