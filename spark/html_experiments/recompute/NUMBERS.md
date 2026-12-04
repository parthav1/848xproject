# SPARK numbers, recomputed from raw goal.json (2026-12-04)
R = /fs/gamma-projects/FFD3D/Junhui/spark_research/results. Scripts: tools/recompute.py {r3,r2,r1} (outputs tools/out_r3.txt, out_r2.txt, out_r1.txt). Success = goal.json perturbations.task.task_details[0].trials[i]; state = trial_offset + i. Paired = same task + same state. Sign test = scipy binomtest(k, n, 0.5), exact, two-sided.

## 1. Round 3, official LIBERO-PRO goal states 25-49 (10 tasks x 25)
Sources: R/round3/baseline_voxposer/task{T}_c{0..4}/goal.json (5 chunks x 5 states merged), R/round3/baseline_spark/task{T}/goal.json, R/round3/ours/task{T}/goal.json.
Every task has exactly 25 episodes per arm, states 25-49 (checked).

| task | VoxPoser | SPARK B0 | ours |
|---|---|---|---|
| t0 | 0 | 19 | 25 |
| t1 | 0 | 25 | 25 |
| t2 | 2 | 3 | 3 |
| t3 | 0 | 22 | 25 |
| t4 | 0 | 12 | 12 |
| t5 | 1 | 1 | 17 |
| t6 | 1 | 5 | 5 |
| t7 | 0 | 7 | 7 |
| t8 | 7 | 20 | 20 |
| t9 | 15 | 2 | 2 |
| total | 26/250 | 116/250 | 141/250 |  -> all match claims.

Paired ours vs SPARK: ours-only 26 (t0 6, t3 3, t5 16, t7 1), SPARK-only 1 (t7 state 35); exact sign test p = 4.17e-7 (claim 4.2e-7: OK). Note t7 is a swap (+1/-1), net 0.
Paired VoxPoser vs SPARK: vox-only 17 (14 of them t9), SPARK-only 107; t9: vox-only 14, SPARK-only 1.

Per-episode means (trial_meta):
- n_llm_calls: SPARK 2.55, ours 2.53 (median 2); VoxPoser: field absent (LLM calls are per-LMP cache files in llm_calls/, not counted).
- t_wall_s: VoxPoser 44.6 (median 39.0), SPARK 46.4 (43.3), ours 43.7 (41.6). (Excludes vLLM startup.)
- sim_steps: VoxPoser 702.7 (median 350), SPARK 918.7 (787.5), ours 865.1 (769.5). Episodes with sim_steps >= 1990 (horizon 2000): VoxPoser 45, SPARK 20, ours 16.

DISCREPANCIES vs RESEARCH_LOG Entry 90:
- "48 hit the 2000-step horizon": raw gives 45 with sim_steps>=1990 and 44 with trial_meta.budget_exhausted=True.
- "0 exceptions": raw has 25 VoxPoser episodes with policy_error: 23 x "Object cream cheese not found in the scene (no earlier detection to reuse)" + 2 x "stove knob not found". These match the "detection raised 25" count, i.e. they are the same events (policy aborted at first detection, e.g. vox t9 states 27,28,43,48 ran 20 steps). Detection reuse after SAM3 miss: 1062 (matches). "Median 351 sim steps": raw median 350.0 (float median of 250; trivial).

B0 reruns (Entry 84): runs/slurm/r3-base-spark-8717937_{0,2,4,6}.log died before any episode (t0 vLLM port "Address already in use", t2/t4/t6 "No space left on device" in /tmp uv cache). Rerun r3-base-spark2-8719061_{2,4,6} succeeded; t0 failed AGAIN (8719061_0, port in use) and finished in 8719123_0. So task 0 was launched three times; no episode ran in the failed launches (no goal.json), so no episode selection.

### VoxPoser port vs SPARK (sources: results/round3/review_voxposer.md, voxposer_debug.md, RESEARCH_LOG Entries 74, 78-79, 82, 87, 89-90)
- Observation: agentview RGB-D + SAM3 only (no wrist camera, single view -> top-surface clouds); SAM3 phrases come from a VLM phase-1 list, not SPARK's BDDL-derived curated phrase table (review M1; Entry 78).
- Verification/feedback: no verifier, no grasp/placement checks, no retry; one attempt. SPARK B0 has wrist verify, post-conditions and BT retry (review M1, Entry 79). Closed loop only through VoxPoser's own re-planning every K=5 waypoints (up to 20 plans per execute) with fresh perception (review "Checked OK" 5; Entry 78).
- Same planner LLM (local Qwen3.8-27B-W4A16, temp 0), same states, seed/reset/settle, single check_success at the end, horizon 2000 sim steps for both (Entry 78; review OK 6). 45 of 250 episodes hit the horizon (recomputed).
- Adapter choices/fixes by the agent, not upstream: grasp close 60 steps (SPARK 300), 30 control steps per waypoint, rot tol 0.3 rad, kNN-30 normals at 128 px-equivalent, client-side LMP stop strings, vec2quat alias, reuse of last good cloud after a SAM3 miss (1062 reuses; 25 aborts when no earlier detection) (voxposer_debug.md; Entries 79, 81, 87).
- Port is the agent's own; review lists that most fairness differences favour SPARK (wrist cam, BDDL phrases, retries) while the 9 cm robot-skeleton removal quietly helps VoxPoser (deletes held object from the collision map).

## 2. t9 (VoxPoser 15 vs SPARK 2)
- No VoxPoser frames exist: baseline_voxposer/task*_c*/ hold only goal.json, run.log, vllm.log, llm_calls/*.pkl (no trace/ dir, no npz/jpg/mp4). trial_meta.waypoints has EE/target per waypoint only. vox_diag/out1-4 rgb.png are throw-away t0/t3/t6 diagnostics, not t9. No visual made for VoxPoser.
- VoxPoser t9 raw: successes place to targets either above the rack top (~(-0.27,-0.24,1.30)) or at (-0.208,0.0,1.173); 4 episodes aborted at 20 steps ('cream cheese' not detected); objects named "blue block/blue box/wooden rack".
- SPARK t9 (raw terminal_state cream_cheese_1_main, 23 failures): 10 end ON the rack top at z 1.200-1.210 (successes rest at z 1.188); 11 end on the cabinet top (x 0.04-0.06, y -0.25, z 1.137); 1 never moved (s35, planner place label 'none'); 1 at (-0.095,-0.256,1.165) (s47).
- Mechanism (Entries 58-60): mask_obb.py:49 `_cloud_median_world` returns z = 95th pct and xy near the top when the mask z-spread > 4 cm -> the 'rack' anchor is the TOP-SURFACE point (~(-0.236,-0.29,1.208)), 9-12 cm from wine_rack_1_top_region in 10/10 diagnostic states. In round 3 this matches the 6 failures where the place label was 'rack' (anchor ~(-0.23..-0.24,-0.28..-0.30,1.206-1.209); cheese ends on top, z ~1.20).
- NEW (not in the log): about half of the round-3 t9 failures are a different mechanism: the label-corrected place label 'wine rack' is bound to a point that is NOT on the rack (final_binding e.g. (-0.243,0.207,0.925) near the stove, or (-0.199,0.028,1.178) near the wine-bottle top), and the cheese ends on the cabinet top in 11 episodes. final_binding is the end-of-episode binding, so how the release ended on the cabinet was not traced step by step. Ours t9 is per-state identical to SPARK (paired 0/0).
- Frame chosen: r3_t9_spark_final_frames.png (s31 success / s26 top-surface fail / s25 cabinet-top fail).

## 3. Earlier evidence
Round 2 final, states 5-14 (R/round2/final/<arm>/task*/goal.json): b0 47, push 56, r1 51, all 60, place 46, iou 52, pobj 46 (all /100); hgt 28/60 on tasks {1,2,4,6,8,9}.
- Paired vs b0: push +9/-0 (p=0.0039), iou +6/-1, place +7/-8, r1 +12/-8, all +21/-8 (p=0.0241, matches), pobj +8/-9, hgt +7/-8. All match audit.md (3).
- DISCREPANCY: "hgt 28/60 vs place 28/60 on 6 tasks" -> place on the same 6 tasks is 29/60 (t1 10, t2 1, t4 8, t6 0, t8 9, t9 1); hgt 28/60 (t1 9, t2 1, t4 8, t6 0, t8 9, t9 1). Difference is 1 episode (t1), so "placement gain = release height" still holds within 1. place total 46 and object-servo (pobj) 46: OK.
- place loses vs b0 on t2 states 8,10,13 and t6 states 7,11,13 (paired) -> strip uses t2 s8.
Round 1 official states 0-4 (R/sprint16_official/{b0,place,iou,both}): 18/50, 23/50, 21/50, 26/50: matches. Bottle tasks t2/t6 are 0/5 for b0 and place there.

## 4. Sprint 12 pilot (R/sprint12_pilot/{B0,B1,B2,Ours}/task_*/goal.json; modes from resolved_config.json verify_placed_mode: B0 original, B1 vlm, B2 geom_temporal, Ours adaptive; tasks 1,2,3,4,6,8,9 x states 5-7)
- Success: B0 12/21, VLM 11/21, temporal 9/21, adaptive 10/21: match.
- First-check agreement (first verify_placed event: status pass == truth.predicate, abstain counted wrong): 14/21 66.7%, 13/21 61.9%, 13/21 61.9%, 17/21 81.0%: match. Caveat: Ours' 17 includes 4 first-observation UNKNOWNs resolved by the VLM fallback; on the first observation alone Ours is 13/21 (61.9%).
- Recovery on genuinely failed first placements (first verify_placed not pass AND truth False, tree_runs[0].reattempts>0), rescued = episode success: B0 1/5, VLM 1/6, temporal 0/5, adaptive 1/8 -> 3/24. Report: 3/22 (B0 1/4, B1 1/5, B2 0/5, Ours 1/8). Numerator 3 matches; denominator differs by 2 (B0, B1 one extra each under my definition, confirmed: the 2 extra are the first-check ABSTAIN episodes B0 t9_s6 and B1 t2_s5, both failed; the report counts only explicit 'fail' first checks). With abstains excluded: 3/22, matches.
- Caption discrepancy: SPRINT12_REPORT says t1_s6 plate "dropped beside the stove"; raw truth at verify_placed (step 530) has the plate at (0.051,-0.042,0.903), ~1 cm from its pick position, i.e. it did not reach the stove area.
