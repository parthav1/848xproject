# Does a frontier model replan better than local Qwen?

With the destination shifted, full behavior-tree replanning succeeded in **5/20** cases with local Qwen and **7/20** with GPT-6.2 Sol. Both used the original archived Sol plan before the interruption. Sol gained two cases and lost zero in this sample. These runs provide limited evidence for a model advantage because pre-interruption motions reproduced exactly on only three of the twelve cases that actually reached the pause.

| Terminal measure | Qwen full replan | Sol full replan | Resume existing path |
|---|---:|---:|---:|
| Moving recipient, all assigned cases | 5/20 | 7/20 | 2/20 |
| Moving recipient, identical pre-interruption actions, pose and timing | 1/3 | 1/3 | 1/3 |
| Pause control, all assigned cases | 8/20 | 9/20 | 8/20 |
| Pause control, identical pre-interruption actions, pose and timing | 3/3 | 3/3 | 1/3 |

**Pairing audit.** All 40 supplemental episodes matched the official initial state, original plan artifact, detection label set and assigned disturbance. In each condition 12 cases reached the interruption with the same destination label, timing and positive physical-grasp evidence. The other eight cases never reached it under either model. For the twelve reached cases, pre-interruption command hashes differed for nine and pose hashes rounded to six decimals differed for seven. Across the nine with either discrepancy, the largest difference in observed source lift was **0.091 mm** and in observed recipient starting position was **0.066 mm**. Those two measurements do not bound differences in other joints or contact dynamics. Sol's two additional shifted-case wins were both outside the exact-prefix subset. [Per-case audit](paired.csv) · [Counts by task and condition](groups.csv)

**Execution and cost.** This post-protocol comparison replayed all 20 cases in both conditions with independently recomputed native SAM3 detections. Qwen produced 24 tagged remaining behavior trees, one for every reached interruption in both conditions. The four local vLLM servers recorded 28 successful chat-completion requests in total. All inference used the pinned local Qwen3.8-27B-W4A16 checkpoint. The supplement spent **$0 in OpenAI API charges**. The initial Sol plans had already been metered in the main experiment. [Supplement protocol](protocol.md) · [Machine-readable comparison](comparison.json) · [All 40 scores](episodes.csv)

From the moving-destination checkout, reproduce the comparison with the following commands. Slurm loads the existing native simulator and local inference environment. The audit also verifies the shared original plan hashes.

```bash
sbatch spark/slurm/moving_qwen_full.sbatch
# After each array element finishes
python3 spark/scripts/compare_moving_full_replan.py --require-complete
```
