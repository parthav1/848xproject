# Two matched LIBERO-PRO Goal episodes

The camera-guided controller placed the wine bottle upright in the bowl on task 2. The historical SPARK planner left the bottle outside the bowl and failed the terminal check. On task 4, both methods placed the plate on top of the drawer. [Bottle placement with grounding + push vs. the visual skill (GIF)](../../media/slides/libero-goal-visual-skill.gif)

| Official task, initial state 25 | Historical SPARK + local Qwen | SPARK + camera-guided skill | Recordings |
|---|---|---|---|
| 2. Put the wine bottle in the bowl | Failed at step 1009 | Passed at step 204 | [Side-by-side video](task2/comparison.mp4), [Final frames](task2/terminal-comparison.png), [Metadata](task2/comparison.json) |
| 4. Put the plate on the top of the drawer | Passed at step 567 | Passed at step 312 | [Side-by-side video](task4/comparison.mp4), [Final frames](task4/terminal-comparison.png), [Metadata](task4/comparison.json) |

Both tasks and the first official evaluation state were selected before running the historical planner. Each pair uses the same official initial-state bytes and the same 2,000-control episode limit. The videos align the external-camera views by simulator control step and hold the final image when one episode ends early. Each outcome comes from the native terminal success check. These two illustrations are separate from the aggregate score.

The historical planner used the push servo, IoU deduplication, original placement verifier, pinned local Qwen3.8-27B and SAM3. We reran this configuration once per task to capture RGB. The open gripper and object positions are visible in the terminal frames. Each reference record includes model revisions, simulator package versions, code and reset fingerprints, and the exact arguments. OpenAI API cost was **$0**. [Task 2 reference](task2/reference.json), [Task 4 reference](task4/reference.json), [Capture launcher](../../../spark/slurm/record_score_reference.sbatch), [Video renderer](../../../spark/scripts/render_matched_reference.py)
