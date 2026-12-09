# Verifying a placement from two camera views

We compared three ways to check whether a released object was on a surface or in a container. On 21 reserved placements, Qwen and a depth-based check each agreed with the simulator on 14. Stock SPARK agreed on 9. The depth-based check accepted fewer failed placements, while Qwen rejected fewer correct ones.

## Observations and labels

We collected one placement check for each of seven LIBERO-PRO Goal tasks (1, 2, 3, 4, 6, 8 and 9) on initial states 0–4. Each observation included synchronized external and wrist RGB-D images, SAM3 masks, camera calibration and gripper apertures. The check used the perturbed instruction. The evaluator recorded the BDDL relation at the instant of verification. Five of 35 local labels differed from final episode success. Subsequent actions rescued two failures and disturbed three valid placements.

Ten observations from tasks 2 and 6 requested a bottle *in* a bowl, while the benchmark evaluated an *on* predicate. A verifier can therefore agree with the instruction and disagree with the scoring rule.

## Methods and results

Stock SPARK checks gripper aperture and whether a fresh object centroid lies within the target's horizontal footprint. The Qwen3.8-27B judge reads the two RGB images, instruction, labels and gripper apertures. The geometric method uses 3D surface support and height for *on*, or rim shape and lower-object occupancy for *in*. It abstains when the depth or mask is insufficient. [Geometric verifier used in this experiment](../src/spark_bench/libero_pro/perception/relation_verifier_v1.py)

States 0–1 supplied 14 development observations. The table uses states 2–4, which contained 10 correct and 11 incorrect placements. An abstention counts as an incorrect prediction in the agreement column.

| Method | Agreement | Failed placements accepted | Correct placements rejected | Abstentions | Median latency |
|---|---:|---:|---:|---:|---:|
| Stock SPARK | 9/21 | 8/11 | 4/10 | 0 | 475 ms |
| Qwen | 14/21 | 6/11 | 1/10 | 0 | 1,998 ms |
| 3D geometry | 14/21 | 3/11 | 3/10 | 1 | 645 ms |

Across all 35 observations, the same methods agreed on 18, 23 and 26. The bottle partly hid the bowl, leaving only a crescent of visible rim. The convex hull of that crescent excluded the bottle in three correct placements. A rack presented the opposite problem. Seeing an object supported by the rack did not identify whether it occupied the particular slot the benchmark scores. [Observation job](../slurm/sprint11__collect_obs.sbatch) | [Qwen evaluation job](../slurm/sprint11__run_b1_vlm.sbatch) | [Follow-up using pre-placement views](SPRINT11_1_REPORT.md)
