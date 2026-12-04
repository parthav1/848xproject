# Exp 1: H1 on a longer-horizon RLBench task. Status: BLOCKED (step 1, task selection)

Checked 2026-12-04 at about 13:10 EST. No simulation was run. No code was changed, so there is no worktree or branch `sprint-exp1` and no git diff. No GPU jobs were submitted, so there is no `media/`.

## What was checked
`task_screen.py` reads the E1 v2 results: B0, unperturbed, run to the end, Qwen2.5-Coder-14B, 215 episodes in `vox_research/runs/20261126_e1v2_{s01,s23,s4}`. Output: `task_screen.txt`, plus `task_screen.json` with the subtask list and source path for each episode.

| task | n | success@end | subtasks executed (count: episodes) |
|---|---|---|---|
| PutRubbishInBin | 25 | 25 | 4: 25 |
| TakeUmbrellaOutOfUmbrellaStand | 30 | 13 | 1: 15, 2: 10, 4: 5 |
| PushButton | 20 | 10 | mostly 2 |
| OpenWineBottle | 15 | 6 | 3: 9, 5: 1, 7: 5 |
| TakeOffWeighingScales | 30 | 5 | 2: 8, 4: 10, 5: 12 |
| LampOff | 25 | 5 | 3-4 |
| SlideBlockToTarget, TakeLidOffSaucepan, MeatOffGrill | 25/30/15 | 0 | - |

## Why it is blocked
1. Our VoxPoser setup covers only the 9 tasks VoxPoser released. Only PutRubbishInBin meets the task-entry rule (decisions.md section 24 and results_log E1 v2: success@end >= 60% with pre- and post-grasp phases). That is the short task where H1 was already tested (H1 3/4 vs B3 4/4).
2. The other tasks are no longer than rubbish. Each is at most "grasp, back to default pose, move, open gripper". They also succeed too rarely, or their success comes before the late subtasks:
   - TakeOffWeighingScales has the same 4-subtask structure as rubbish but succeeds only 5/30.
   - Umbrella succeeds 13/30. Its repaired bank no longer replays on current main (FINAL_SUMMARY). Its paired runs are not reproducible because of the CoppeliaSim IK-sampling nondeterminism (results_log, determinism entry).
   - OpenWineBottle paraphrase 2 is the only long program (7 subtasks), and it succeeds 5/5. But RLBench reports success during subtask 3 ("grasp the bottle"); seed 4 already at subtask 1. The later subtasks ("back to default pose", "move to 10cm on top of the bottle", "open gripper") come after success and are not needed for it. So a late failure there cannot test "preserve completed work in a task that still needs its final subtask". Wine is also hit by the same IK nondeterminism, and slip is not defined for this task: E2's slip family is defined on PutRubbishInBin (E2a) only.
3. The fallback would be to add a new, longer RLBench task to the harness (for example a drawer task), then establish its unperturbed success with live Qwen and set up slip for it. That needs new prompts or a program bank, a vLLM start, and a success-rate run. It could not finish by 13:30. The brief also says not to substitute a toy task.

## Validity label
Not applicable: no experiment was run. Outcome: none.

## What would unblock it (needs a user decision)
(a) Accept TakeOffWeighingScales: it has the same 4-subtask structure as rubbish, so it is not longer-horizon, and B0 succeeds only 5/30. Or (b) approve adding a genuinely multi-stage RLBench task (for example PutItemInDrawer or StackBlocks) with new VoxPoser prompts, then run an E1-style unperturbed entry check before any H1 comparison.
