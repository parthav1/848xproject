# SPARK on LIBERO-PRO Goal: relation-level execution feedback inside a fixed behavior tree (round 2)

Status: draft written 2026-12-03 from raw `goal.json` files (recomputed by `analysis/round2_table.py`). Round 1 report: `FINAL_REPORT_round1.md`.

## Abstract

SPARK executes a fixed symbolic behavior tree (BT) whose primitives act on anchored 3D keypoints. VoxPoser has no symbolic structure and no explicit success predicate; SPARK adds the BT but, under a strict protocol (no simulator success check inside the policy), its skills have no notion of whether the relation they are meant to establish holds. We study the line VoxPoser -> SPARK -> ours, where "ours" adds a perceived relation residual of the manipulated object to individual BT nodes. Round 1 gave 18 -> 26 / 50 on official states 0-4, but on independent states only one of its two components (IoU dedupe) survives; the placement controller does not. On fresh official states 5-14 (10 per task, 100 episodes, strict protocol) the round-1 recipe (placement controller + IoU dedupe) reaches 51/100 vs 47/100 for B0, whereas adding one new mechanism, perception-closed-loop push termination (`push_servo`), reaches 60/100 (paired +21/-8, two-sided sign test p=0.024). `push_servo` alone is +9/-0 on the single task it touches (t5, 0/10 -> 9/10, p=0.004) and is regression-free on the other nine tasks. An equal-information open-loop control (exact push length, no re-observation) gets 2/10 and 0/10 on yet another 10 fresh states, so what matters is observing the object, not the stop length. We also report what did not work: the placement controller's effect is release height, not xy or object servoing; a one-frame VLM success judge never fires; and five candidate mechanisms we tried beyond push (outcome-triggered retry, multi-hypothesis grounding with crop+VLM selection, plate-drag servo, a container-centre statistic, relation termination elsewhere) were rejected or supported only weakly. We do diagnose one concrete property: SPARK anchors every object by a role-independent top-surface point, which for a leaning slatted container lies 9-12 cm outside the official goal region.

## 1. Introduction and the line VoxPoser -> SPARK -> ours

- VoxPoser: an LLM composes dense 3D value maps used by model-predictive control. There is no symbolic plan and no explicit predicate that says a step is finished.
- SPARK: an LLM plans a fixed BT over a small set of primitives (move_to_keypoint, grasp, release, push, drawer pull, knob turn). Targets are anchored keypoints from open-vocabulary segmentation + depth. Primitives contain hidden scalars (push slip 0.7, margin 0.11, release height, aim offsets) that encode an assumed action -> effect relation tuned for nominal objects.
- Ours (hypothesis tested): a BT node should carry the relation it is meant to establish, observe the manipulated object's residual with respect to that relation, and terminate or correct on that observation. The mechanism is classical visual-servoing-style feedback; the claimed contribution is its use inside a fixed BT, and the controlled comparison of what supplies the predicate (geometry, a local VLM, the simulator oracle as a labelled upper bound).

Honest novelty statement. Object-centric feedback, goal regions and visual servoing are not novel (ReKep solves constraints with tracking; CoPa is essentially open loop; OmniManip uses a VLM success check and a 6D tracker; Code-as-Monitor, arXiv 2412.04455, is the closest prior on monitoring with visual predicates). We read only the abstracts / pages stated in `RESEARCH_LOG.md` Entry 40, not the full papers. We therefore claim no novelty for the mechanism itself.

## 2. Method

All mechanisms are default-off flags in `FairConfig` (`src/spark_bench/fair/config.py`).

- `push_servo` (the validated one). In the push primitive (`libero_pro/primitives/push.py`), every 5 cm of travel the object is re-observed from a fresh agentview detection (`observe_label_xy` in `_common.py`, top-face band 0.015 m, nearest instance within 0.12 m). The push stops when the residual of the observed object to the aim point along the push axis is <= 0.01 m, and the 2-D residual is used to re-aim. Under the strict protocol the legacy `_goal_satisfied()` poll is disabled (`SPARK_NO_ORACLE=1`), which is why B0 overshoots and oscillates.
- `relation_place` (round 1, kept as baseline): placement controller with geometric target, release height and bounded end-effector correction. `object_servo` replaces the end-effector residual by the observed held object's residual.
- `iou_dedupe` (round 1): mask-IoU part-aware instance deduplication (grounding).

Low-level choices (all hand-set, listed explicitly): 5 cm re-observation interval; tolerance 0.01 m along the axis and 2 cm in 2-D; top-band 0.015 m; max 0.12 m association distance; nudge cap 5 cm per place iteration, 3 place iterations; aim heuristic shifts (+0.36 / edge +0.10 / slip 0.7 / margin 0.11) inherited from SPARK's push code.

Circularity caveat: the aim point used as predicate target comes from the same geometric heuristic in both closed-loop and open-loop arms; an aim error cannot be absorbed by feedback by construction.

## 3. Experimental protocol and integrity

- Strict protocol: `SPARK_NO_ORACLE=1`; no simulator state is read by a policy decision. Diagnostic fields such as `sim_success` and `terminal_state` are used only for post-hoc analysis.
- Planner: Qwen3.8-27B-W4A16 served by vLLM; segmentation: SAM3. Same instructions, planner, observations, budgets and official success predicate for all arms.
- States. Official reserved states 0-4 were used in round 1 and are treated as inspected data. States 5-7 were also inspected earlier (reviewer note; we could not locate where in our own log, so we treat them as inspected), and after the evaluation we analysed all of states 5-14 post hoc (failure taxonomy, crops, region geometry), so the table below is NOT entirely unseen evidence; only the arms' pre-registered design was fixed before the run. Final evaluation here uses official states 5-14 (`--trial-offset 5`, 10 states per task, no `--dev-placements`). Further confirmation used states 15-24 (push control on t5; the place-centre test on the six place tasks), which are likewise inspected for those tasks. Never used so far: official states 25-49. Dev states (offset >= 1000) were used for tuning and diagnostics only.
- Baseline gap 22 vs 18 (Entry 21). Sprint 10's 22/50 used the arm `wvrb_ph_rgs_pc_mf` (pick re-grounding on); current B0 runs with it off and relation-bind on. Per-task differences go both ways, so the gap is config drift plus run-to-run noise on 5-episode cells; we use only paired comparisons against the same-codebase B0.
- Determinism: repeated runs and `push` vs `b0` on the nine tasks it does not touch are identical, so any retry with the same grounding/parameters reproduces the failure.
- Provenance: by code reading (Entry 20), `_held_obj_height` comes from back-projected SAM3 mask points at pick time or from shape-derived / hard-coded constants, and `last_grasp_pts` is a mask back-projection. A grep of `primitives/keypoint.py` for `env.sim`, `get_object`, `sim.data`, `check_success` and `_goal_satisfied` returns no matches; `push.py` reads `_goal_satisfied()` only when the oracle is not disabled. `_common.py`, `executor.py` and the rest of the policy path were not grep-audited this session, so this is a partial audit, not a full one.
- Paired transitions are recomputed from raw per-episode `trials` in each `goal.json` (not from aggregate counts): see `analysis/round2_table.py`.

## 4. Results (fresh official states 5-14, strict, 10 episodes per task)

Per-task successes /10 for t0..t9 (recomputed):

| arm | flags vs B0 | total | t0 | t1 | t2 | t3 | t4 | t5 | t6 | t7 | t8 | t9 | paired vs B0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b0 | - | 47/100 | 6 | 10 | 4 | 10 | 4 | 0 | 3 | 2 | 8 | 0 | - |
| push | push_servo | 56/100 | 6 | 10 | 4 | 10 | 4 | 9 | 3 | 2 | 8 | 0 | +9 / -0 |
| iou | iou_dedupe | 52/100 | 10 | 10 | 4 | 10 | 4 | 0 | 3 | 2 | 8 | 1 | +6 / -1 |
| place | relation_place | 46/100 | 6 | 10 | 1 | 10 | 8 | 0 | 0 | 1 | 9 | 1 | +7 / -8 |
| r1 | place + iou (round-1 recipe) | 51/100 | 10 | 10 | 1 | 10 | 8 | 0 | 0 | 3 | 9 | 0 | +12 / -8 |
| all | place + iou + push_servo | 60/100 | 10 | 10 | 1 | 10 | 8 | 9 | 0 | 3 | 9 | 0 | +21 / -8 |

The `hgt` ablation (relation_place with 0 xy-correction iterations, i.e. release height only; `--place-centre-iters 0`) ran only on the six place tasks (t1, t2, t4, t6, t8, t9; 60 episodes): 28/60, paired +7/-8 vs b0 on those 60, so its total is not comparable to the 100-episode rows. The `pobj` arm (relation_place + object servo) ran on all ten tasks: 46/100, paired +8/-9.

Reading.
1. `push_servo`: t5 0/10 -> 9/10, zero losses elsewhere. Strongest single result. Confirmed on states 15-24 (Entry 44): open-loop exact-length push 2/10 (lateral error 0) and 0/10 (4 cm injected lateral error) vs `push_servo` 8/10 and 9/10.
2. `iou_dedupe`: clean +4 on t0 (drawer level grounding), +1 on t9.
3. `relation_place`: net negative on fresh states (46 vs 47): +4 on t4 (4 -> 8) and +1 on t8 / t9, but -3 on t2 and -3 on t6 (tall wine bottle into a bowl), -1 on t7. The round-1 +5 did not reproduce on independent dev states (Entry 22: b0 20/36, ee 18/36, object servo 19/36).
4. Release height is the active ingredient: `hgt` ~ `place`; xy or object servoing adds nothing measurable (`pobj` ~ `place`).
5. `all` (60) beats `r1` (51) by exactly the push_servo gain; `all` vs `b0` is +21/-8, two-sided sign test p=0.024. The 8 losses are in t2 (3), t6 (3), t4 (1) and t7 (1) (corrected after the Round-3 audit; t2/t6/t7 are the tasks where `relation_place` hurts, t4 is not), so a placement-controller variant that does not lower the release over tall objects would likely do better; we have not tested it and do not claim it.

Why not simply larger? The surveys of other suites (dev states 1000-1002, 3 per task) show B0 near ceiling: spatial 28/30, object 29/30. Spatial t5 is a benchmark inconsistency (instruction text and success predicate disagree about which bowl; the robot places the bowl that really sits on the cookie box on the plate and is scored a failure), not tuned against.

### 4.1 Cross-object push (plate; libero_goal position-swap t5, states 5-14; weak evidence)

The plate task ("Push the plate to the front of the stove") uses a separate inside-drag branch of the push primitive. Plate B0 is 5/10.
1. `push_servo` as first implemented was not wired into that branch: 5/10, identical per episode (not a test of the mechanism).
2. Wiring it in (drag, lift, re-observe, re-drag from the observed plate, max 3 tries) gave 5/10 again: re-observation returned nothing in all five failures because the plate had lost the fingertips about 0.18 m from the fingertip end, outside the association radius, and the rule "no observation -> stop" (no fallback) ended the loop.
3. Searching around the path midpoint (radius = half path + 6 cm; our own low-level choice) gave 6/10, paired +1/-0 vs B0, not significant. Three of the remaining failures ended with "executing action in terminated episode": one drag costs about 1460 of the harness's 2000 simulator steps, so a re-drag cannot finish. Another episode used all three tries and still ended 0.14 m short.
This is the third parameter iteration on these states, so the result is not a clean pre-registered test; we stopped tuning here. Conclusion: the plate is an open question (+1/-0, step-budget-limited), not support for cross-object generality.

## 5. Mechanism-level findings and negative results

- One-frame VLM predicate (predicate-source study H-PRED): a local Qwen judge given one frame never said REACHED (0/29 calls, always NOT_YET; dev t5: oracle 6/6, geometric 5/6, VLM 0/6). The offline variant (P(True) logits) did not run: the job failed because the home disk was full (not rerun). Geometric residual agrees about 82% with the simulator flag. Conclusion: for this setup the predicate source must be geometric; the VLM variant is reported as a negative.
- Predicted gain identification across objects (Entry 42) is untested: the first offline look (cheese only, per-5-cm object/EE displacement ratio 0 to 1.3) shows the gain is low at contact onset then ~0.8-1.1, so a constant 0.7 is not wildly wrong on average; no second pushed object was tested.
- Failure taxonomy of B0 on states 5-14: 53 failures = 37 silent (all primitives report ok) + 16 with a failing primitive. Silent by task: t5 10, t9 10, t0 4, t4 4, t7 4, t2 3, t6 2. We tried the following candidate broader principles (outcomes below, plus Sections 4.1 and 5.1):
  1. Effect-contracted execution with outcome-triggered retry: rejected before building (simulator deterministic; Sprint 12 detectors gave 12/21 -> 9-11/21; retrying the same hypothesis reproduces the failure).
  2. Grounding-commitment defect (one label -> one point, no consistency check): falsified for t9. Candidate crops (job 8712489, `results/round2/hyp/`) show the `rack` candidate is the real, correctly grounded wine rack (Qwen P=0.997-0.999); the failure is that the visible-surface centroid of a leaning slatted rack is not inside `wine_rack_1_top_region`. The `wine rack` phrase's second candidate is the cabinet (P up to 0.996), so a crop-VLM discriminator could not have separated them anyway. Only t0 (6 successes all contain the `drawer handle` label, 4 failures none, 10/10) supports label-set sensitivity, and `iou_dedupe` already addresses it.
  3. Relation termination/region: validated only for push.
  4. Crop-and-VLM selection among grounding hypotheses for t7 (`stove knob`): rejected (job 8713278). The true knob candidate exists in only 2 of 10 states (in the other 8 of 10 states SAM3 returns no candidate at the knob for any of the three phrases; a detection failure), and Qwen's P(knob) is 0.32-0.42 for the true knob, 0.41-0.59 for drawer-handle crops and 0.994 for a cream-cheese box.
- Point anchors vs goal regions (t9): see Section 5.1.
- t2/t6 (wine bottle in bowl; 13 failures): 7 end 3-5 cm from the bowl centre with the bottle resting on the rim (z 0.93), 6 end 11-22 cm away after slip / drop. This is place precision for a tall object (physics) plus grasp slip; no common new mechanism found.

### 5.1 Anchor statistic vs goal region (t9) and a rejected container-centre mechanism

Diagnostic (simulator region geometry used for scoring only; `runs/sprint16/region_diag*.py`): for the leaning slatted wine rack the perceived anchor of SPARK, (-0.23, -0.29, 1.206), lies 9-12 cm (world xy) from the centre of the official goal region `wine_rack_1_top_region` and fails that region's own `under()` test in 10 of 10 states (normal offset 0.112-0.133 m vs allowed 0.003-0.103 m); the per-axis median of all mask points, about (-0.24, -0.24, 1.16), lies inside it in 10 of 10. The cause is in `src/spark_core/mask_obb.py:49` (`_cloud_median_world`): when the mask's z spread exceeds 4 cm it assumes a bimodal table-plus-object cloud and returns the 95th-percentile z and the xy of the top 3 cm band, for every object and every role (pick, place container, part). `relation_place` inherits the same assumption (top 2 cm band).
We tested the corresponding mechanism, a container centre taken from all mask points (`--place-centre-volume`), pre-registered, on fresh official states 15-24 (6 place tasks x 10 states; b0 / relation_place / relation_place+volume): totals 27 / 29 / 28, volume vs relation_place paired +6/-7; t9 0 / 1 / 2, t4 5 / 6 / 4. Not supported: a centre inside the region is not enough to place into a 4.4 cm wide tilted slot. We report the diagnosis as an observation and the mechanism as a negative result.

## 6. Limitations

- Positive evidence for a perception-closed-loop skill mechanism is one skill (push) on one object (cream cheese, t5), 10 + 10 + 10 episodes on fresh states plus dev; cross-object transfer was tried on the plate (Section 4.1) and gave only +1/-0 (n=10, step-budget-limited, tuned three times on those states).
- The aim heuristic is shared by all push arms; closed-loop feedback cannot correct a wrong aim.
- Round-1 placement gains are state-specific; the release-height effect is object-dependent (helps flat targets, hurts tall bottle into bowl).
- All numbers are from LIBERO-PRO Goal (task perturbation) with n=10 states per task, one seed of the deterministic simulator; the VLM/planner is stochastic only through sampling, which we did not control.
- 16 of 53 B0 failures involve a failing primitive and were not analysed individually beyond the taxonomy.
- `test_run_item.py` fails (calls `scripts/run_item.sh`, untouched by us); not checked against the original commit. Other unit tests pass.
- No additional official benchmark beyond LIBERO-PRO Goal was evaluated with the mechanism; spatial and object suites are near ceiling for B0.

## 7. Conclusion

The only mechanism that survives an independent test is perceived-object closed-loop push termination (the plate-drag extension gave +1/-0, n=10, and a container-centre statistic was rejected), a +9 of 10 episodes on one skill and one object (+9 of 100 overall); combined with IoU dedupe and the placement controller it gives +13 over B0 on fresh states (60/100 vs 47/100, paired +21/-8, p=0.024), with the placement controller contributing little net and hurting the tall-bottle tasks. We do not claim a general relation-level mechanism: the evidence for generality is thin and the remaining silent failures (grasp slip, rim resting, region geometry of a leaning rack) are not addressed by it.

## 8. Reproduction

```bash
cd /fs/gamma-projects/FFD3D/Junhui/spark_research && git checkout research/relation-verifier
source scripts/env.sh
# final eval, fresh official states 5-14, one array task per LIBERO-PRO Goal task id
sbatch runs/sprint16/r2_final.sbatch                  # arms b0, push, r1, all (qos high; 10 tasks x 4 arms)
sbatch runs/sprint16/r2_ablate.sbatch; sbatch runs/sprint16/r2_ablate2.sbatch   # place / iou / pobj / hgt arms
sbatch runs/sprint16/r2_push_control.sbatch           # states 15-24, open-loop exact vs push_servo on t5
python analysis/round2_table.py                       # per-arm per-task counts and paired transitions
sbatch runs/sprint16/r2_pvol.sbatch                   # place-centre test, states 15-24 (rejected); python analysis/pvol_table.py
```

Arm flags (resolved from `resolved_config.json`): push = `--push-servo`; iou = `--iou-dedupe`; place = `--relation-place`; r1 = `--relation-place --iou-dedupe`; all = `--relation-place --iou-dedupe --push-servo`; pobj = `--relation-place --object-servo`; hgt = `--relation-place` with `place_centre_iters=0`. Raw results: `results/round2/final/<arm>/task<t>/goal.json`; traces in `.../trace/`.

## 9. Media and artefacts

- Videos (left B0, right arm, same fresh state, agentview): `media/t5_b0_vs_push_servo_state5.mp4` (B0 overshoots and knocks the bottle, `push_servo` stops in front of the stove), `media/t0_b0_vs_iou_state5.mp4`. Generated by `analysis/make_videos.py` from `results/round2/final/<arm>/task<t>/trace/`.
- Failure visualisations: t9 final frames (cheese on the cabinet top beside the leaning rack) in `results/round2/final/b0/task9/trace/T10/`; rack candidate crops in `results/round2/hyp/`; knob candidate crops in `results/round2/hyp7/`.
- Raw results: `results/round2/{final,push_control,plate,pvol,hyp,hyp7,region_diag.txt,region_diag2.txt}`; round 1 in `FINAL_REPORT_round1.md`.
- Full chronological record with every pre-registration, rejection and user message: `RESEARCH_LOG.md` (Entries 18-61).

## 9. Round 3 (in progress, written 2026-12-04): action-effect stress test, negative results, audit, final comparison plan

Scope after the Round-3 directive: test whether a shared action-effect mechanism exists, not to patch more primitives. Integrity first: states 0-24 are inspected data; the confirmation arms run once on the unseen official states 25-49.

**9.1 Literature position** (`results/round3/literature.md`, `literature2.md`; depth varies, most digests abstract-level). Re-observing the manipulated object in a loop (OmniManip, VoxPoser re-planning, Code-as-Monitor, RoboMATCH), role-keyed keypoints (MOKA, KALIE, GLOVER, CoPa), and per-skill effect estimation (UNO Push, ActivePusher, articulated-axis estimation, Broyden visual servoing, DMP sensory coupling) are all prior art. World Action Agent (2609.29964, read in full): a VLM drags an end-effector displacement from multi-view images; no relation representation, no action-effect perturbation. We found no paper that fixes the symbolic plan and adapts continuous primitive parameters from observed object state without a VLM or a learned model; this is a limit of our search. We therefore claim no novelty for the estimator and do not claim a shared mechanism.

**9.2 Action-effect stress test** (dev states 1010-1017, task t5 push, n=8 per cell; `phys_friction` scales sliding friction of non-robot geoms, dev-only; note it changes table-object friction only, finger pads unscaled). Open-loop exact push x0.3 0/8, x3 5/8; push_servo x0.3 4/8, x1 7/8, x3 5/8 (servo x0.3 vs open x0.3 Fisher p=0.077: weak). Open-loop x1 control and 8 more states are queued (job r3-physmore).

**9.3 Negative result: effect estimation.** `push_coast` (estimate post-release slide from the settled object, stop earlier by it) changed no episode at any friction (identical per-episode outcomes, coast measured 0-3 cm). My own earlier reading of ~10 cm coast from the traces was wrong: those overshoots came from lost in-contact observations (9% None, 10% repeated values over 200 chunks) and a 1 cm tolerance that 1-3 cm noise defeats. The failures under low friction are not an action-gain problem.

**9.4 Independent audit** (`results/round3/audit.md`): no simulator-GT leakage in reported arms; counts re-derive from raw goal.json; shared benchmark knowledge disclosed (push aim 0.36 m calibrated to the goal region, SPARK's own constant); equal-attempt control is B0 (4 attempts, dead-reckoned), not push_open_exact; planner BT differs across arms in some states (LLM sampling noise).

**9.5 Final comparison (pre-registered, Entry 77).** Unseen official states 25-49 x 10 goal tasks, one run each: VoxPoser (port, baseline 1), SPARK B0 (baseline 2), ours = push_servo + iou_dedupe. Prediction: ours - B0 >= +5/250, t5 >= +10/25, no task loses > 3. Results so far (unseen states 25-49, one run each): SPARK B0 116/250, ours 141/250 (+25). Per task B0 -> ours: t0 19->25, t1 25->25, t2 3->3, t3 22->25, t4 12->12, t5 1->17, t6 5->5, t7 7->7, t8 20->20, t9 2->2. All three pre-registered criteria are met (>= +5/250; t5 +16 >= +10; no task loses > 3). Paired per-state: 26 states ours-only, 1 B0-only, exact sign test p=4e-7. Caveats: t5 (+16) is the push_servo effect; t0 (+6) and t3 (+3) come from iou_dedupe or planner-BT sampling noise (the planner differs across arms at some states) and are not separately attributed; 7 of 10 tasks show no change; B0 infra reruns (tasks 0,2,4,6) re-ran the same states. Three-way (unseen states 25-49, 25 episodes per task, one run each; VoxPoser = 50 chunks x 5 trials, array 8719427): t0 VoxPoser/B0/ours 0/19/25; t1 0/25/25; t2 2/3/3; t3 0/22/25; t4 0/12/12; t5 1/1/17; t6 1/5/5; t7 0/7/7; t8 7/20/20; t9 15/2/2. Totals: VoxPoser 26/250, SPARK B0 116/250, ours 141/250. VoxPoser beats both SPARK arms on t9 (15 vs 2) and loses elsewhere; 48 of 250 VoxPoser episodes hit the 2000-step horizon; counted detection reuse after a SAM3 miss fired 1062 times and detection raised 25 times over the 250 episodes. Fairness caveats: the VoxPoser port is mine (3 adapter bugs found and fixed in debug, Entry 87; remaining failures attributed to VoxPoser's own affordance specs, e.g. grasping a flat plate at its centre, but not verified against ground truth); VoxPoser has one attempt and no verification, SPARK has wrist camera, verification and BDDL phrases; same planner LLM; a stronger port could score higher.
