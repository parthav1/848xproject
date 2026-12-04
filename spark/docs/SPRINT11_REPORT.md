# Sprint 11 — Relation-Aware Post-condition Verification Report

- **Repository**: `/fs/gamma-projects/FFD3D/Junhui/spark_research`
- **Branch**: `research/relation-verifier`
- **Base Commit**: `7940daab808584e2a74176f7a15c1f1acd48bdb1`
- **Evaluator Scope**: LIBERO-PRO `goal` suite, `task` perturbation, tasks `{1, 2, 3, 4, 6, 8, 9}` (trials `0..4`, 35 episodes containing `verify_placed` calls). Offline verification only; no closed-loop rollouts, recovery edits, or model training.

---

## Checkpoint Status Summary

| Checkpoint | Status | Evidence |
|---|---|---|
| **CP0 — Freeze the baseline** | **PASS** | Created branch `research/relation-verifier`; `results/sprint10_goal/` untouched; tracked files unmodified (`git diff` empty); `SPARK_NO_ORACLE=1` asserted and `SPARK_ORACLE_RETRY` unset; perturbed `instruction` used everywhere instead of unperturbed `task_name`. |
| **CP1 — Reconstruct verification observations** | **PASS** | Collected all 35 `verify_placed` events (`results/sprint11_obs/manifest_cp1.csv`, `cp1_report.json`): `35/35` valid (`failures=[]`) with synchronized agentview & wrist RGB-D `(480, 640)`, intrinsics/extrinsics, SAM3 masks, finite metric 3D coordinates, gripper apertures, zero post-verification frames (`step_span <= 2`), and zero oracle leaks in `obs/`. |
| **CP2 — Validate evaluation labels** | **PASS** | Evaluated official BDDL `goal_state` atomic `on`/`in` predicates at exact `verify_placed` timestamp (`cp2_labels.csv`, `cp2_report.json`). Identified 15 discrepancies (5 `local_at_verify_vs_final_episode_success`, 10 `instruction_relation_vs_bddl_predicate` in tasks 2 & 6). Recomputed `B0` vs local relation (`TP=14, FP=13, TN=4, FN=4`). |
| **CP3 — Implement relation-aware verifier** | **PASS** | Implemented standalone verifier `src/spark_bench/libero_pro/perception/relation_verifier.py` (`VERIFIED`/`VIOLATED`/`UNKNOWN`), using 3D surface support & height for `ON`, rim geometry & lower/cavity 3D occupancy for `IN`, `UNKNOWN` on missing/insufficient depth, and zero hardcoded object names or simulator truth access. |
| **CP4 — Mandatory unit tests** | **PASS** | `pytest src/spark_bench/tests/test_relation_verifier.py`: **7/7 passed** (Tests 1–6 synthetic 3D fixtures + relation parsing test). Saved input `.npz` arrays, expected verdicts, and observed verdicts in `results/sprint11_unit_tests/`. |
| **CP5 — Offline comparison** | **PASS** | Evaluated `B0` (Original SPARK), `B1` (`Qwen3.8-27B` VLM), and `Ours` (`relation_verifier`) on identical policy observations with fixed episode-grouped split (`dev`: trials `0,1` = 14 eps; `eval`: trials `2,3,4` = 21 eps). Saved `cp5_comparison.csv`, `cp5_summary.json`, and 6 representative 3D visualizations. |

---

## Checkpoint 0–2 Key Findings

1. **Original B0 Confusion Matrix vs Local Relation (`N = 35`)**:
   - `TP = 14`, `FP = 13`, `TN = 4`, `FN = 4`, `UNKNOWN = 0` (`Accuracy = 51.43%`, `FAR = 76.47%`, `FRR = 22.22%`).
   - `B0` suffers a **76.47% False Acceptance Rate** because `_footprint` checks only a 2D XY box around `position_3d` without 3D support height (`ON`) or container rim penetration / interior cavity occupancy (`IN`).
2. **Local Relation vs Global Episode Success Discrepancies (`5` events)**:
   - `t1_tr4_c0`, `t4_tr3_c0`: `local_rel_true = False` (`nothing held at release`), `B0 = fail` -> triggered recovery -> `final_episode_success = True`.
   - `t6_tr2_c0`, `t6_tr3_c0`, `t8_tr4_c0`: `local_rel_true = True` at `verify_placed`, but `B0` falsely rejected (`seen only outside target`) -> triggered unnecessary recovery -> destroyed valid intermediate state -> `final_episode_success = False`.
3. **Perturbed Instruction Relation vs BDDL Predicate Discrepancies (`10` events: Tasks 2 & 6)**:
   - Perturbed instruction is `"put the wine bottle in the bowl"` (requested relation `IN`), while `task_name` is unperturbed (`put_the_wine_bottle_on_top_of_the_cabinet` / `put_the_cream_cheese_in_the_bowl`) and BDDL encodes `["on", "wine_bottle_1", "akita_black_bowl_1"]`.
   - `akita_black_bowl_1` in LIBERO `ObjectState` raises `NotImplementedError` on `check_contain`, so only `On` (`z_bowl <= z_bottle`, `contact`, `xy_dist < 0.03`) is evaluated by LIBERO.

---

## Checkpoint 4 — Unit Test Results (`results/sprint11_unit_tests/`)

All **7/7** tests in `src/spark_bench/tests/test_relation_verifier.py` passed (`0` failed, `0` skipped):
- `test_1_object_supported_on_surface` -> expected `VERIFIED`, observed `VERIFIED` (`supported_on_surface`)
- `test_2_object_floating_above_surface` -> expected `VIOLATED`, observed `VIOLATED` (`object_floating_above_surface`)
- `test_3_object_correctly_inside_container` -> expected `VERIFIED`, observed `VERIFIED` (`contained_inside_region`)
- `test_4_object_outside_container_but_inside_xy_aabb` -> expected `VIOLATED`, observed `VIOLATED` (`object_outside_container_xy_region`)
- `test_5_missing_or_insufficient_depth_evidence` (`test5a`, `test5b`) -> expected `UNKNOWN`, observed `UNKNOWN` (`obj_insufficient_finite_points`)
- `test_6_identical_xy_different_z_relationships` (`test6a–6d`) -> identical XY coordinates gave `VERIFIED` vs `VIOLATED` across both `IN` (inside vs above rim) and `ON` (resting vs below surface)
- `test_relation_parsing_param_and_instruction` -> verified explicit `relation` override and spatial preposition extraction from perturbed instructions.

---

## Checkpoint 5 — Offline Comparison (`B0` vs `B1` vs `Ours`)

Split by episode (`(task_id, trial_idx)`): **Dev** = trials `{0, 1}` (`14` episodes), **Eval** = trials `{2, 3, 4}` (`21` episodes), **All** = `35` episodes.
Metrics against `local_bddl_rel_true` (`UNKNOWN` is never counted as correct):

### Held-Out Evaluation Split (`N = 21`: `10` Positives, `11` Negatives)

| Verifier | TP | FP | TN | FN | UNK (Pos/Neg) | Accuracy | Coverage | UNK Rate | FAR (`FP/N_neg`) | FRR (`FN/N_pos`) | Mean / Median Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B0 (Original SPARK)** | 6 | 8 | 3 | 4 | 0 / 0 | 42.86% | 100.0% | 0.0% | 72.73% | 40.00% | 496.5 / 474.8 ms |
| **B1 (Qwen3.8-27B VLM)** | 9 | 6 | 5 | 1 | 0 / 0 | 66.67% | 100.0% | 0.0% | 54.55% | 10.00% | 2102.6 / 1998.0 ms |
| **Ours (3D Geometric)** | 7 | 3 | 7 | 3 | 0 / 1 | **66.67%** | 95.24% | 4.76% | **27.27%** | 30.00% | 1723.8 / 644.8 ms |

### Development Split (`N = 14`: `8` Positives, `6` Negatives)

| Verifier | TP | FP | TN | FN | UNK (Pos/Neg) | Accuracy | Coverage | UNK Rate | FAR (`FP/N_neg`) | FRR (`FN/N_pos`) | Mean / Median Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B0 (Original SPARK)** | 8 | 5 | 1 | 0 | 0 / 0 | 64.29% | 100.0% | 0.0% | 83.33% | 0.00% | 542.9 / 510.1 ms |
| **B1 (Qwen3.8-27B VLM)** | 8 | 5 | 1 | 0 | 0 / 0 | 64.29% | 100.0% | 0.0% | 83.33% | 0.00% | 2028.7 / 1880.5 ms |
| **Ours (3D Geometric)** | 8 | 2 | 4 | 0 | 0 / 0 | **85.71%** | 100.0% | 0.0% | **33.33%** | 0.00% | 2692.2 / 219.9 ms |

### All Episodes (`N = 35`: `18` Positives, `17` Negatives)

| Verifier | TP | FP | TN | FN | UNK (Pos/Neg) | Accuracy | Coverage | UNK Rate | FAR (`FP/N_neg`) | FRR (`FN/N_pos`) | Mean / Median Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B0 (Original SPARK)** | 14 | 13 | 4 | 4 | 0 / 0 | 51.43% | 100.0% | 0.0% | 76.47% | 22.22% | 515.0 / 485.6 ms |
| **B1 (Qwen3.8-27B VLM)** | 17 | 11 | 6 | 1 | 0 / 0 | 65.71% | 100.0% | 0.0% | 64.71% | 5.56% | 2073.0 / 1977.2 ms |
| **Ours (3D Geometric)** | 15 | 5 | 11 | 3 | 0 / 1 | **74.29%** | 97.14% | 2.86% | **29.41%** | 16.67% | 2111.2 / 256.8 ms |

---

## Unresolved Issues & Failure Analysis

1. **Rim Occlusion in `IN` Bowl Cases (`t2_tr2_c0`, `t6_tr2_c0`, `t6_tr3_c0` — 3 FNs on Eval)**:
   - When the tall wine bottle stands inside `akita_black_bowl`, fresh views see mostly the front crescent of the bowl's upper rim, so `ConvexHull(rim_pts[:, :2])` under-estimates the bowl's interior footprint (`low_xy_hull_frac ~ 0.02–0.04`), causing false rejection (`object_outside_container_xy_region`) despite `z_penetration_m = 0.068–0.069 m`. Using all visible container points + initial container prior hull for stationary containers would resolve rim-crescent shrinkage (left untouched after freezing on Dev).
2. **Task 9 (`Put the cream cheese on the rack`) Local BDDL Discrepancy (`t9_tr0,1,3,4` FPs; `t9_tr2` UNKNOWN)**:
   - Across `t9_tr0,1,3,4`, `cream_cheese_1` physically sits on the top slats of the wooden rack (`dz_bot_m = -0.003 m`, `support_frac_hull = 1.0`), so `B0`, `B1`, and `Ours` all return `VERIFIED`, yet LIBERO's `(on cream_cheese_1 wine_rack_1_top_region)` evaluates `False` (strict BDDL target site sub-region). On `t9_tr2`, fresh rack detection failed and `Ours` appropriately returned `UNKNOWN (target_missing_points)` rather than accepting blindly.
3. **Diagnostic Latency Tail in `_min_xy_distance`**:
   - Median verification latency of `Ours` is `256.8 ms`, while dense `wr` plate masks (`~50k` pts) passed into `_min_xy_distance` (`near_target_frac`, diagnostic-only) created a temporary `(50k, 2k)` array causing an `8.2 s` p95 spike. Subsampling `query_xy` cleanly in `_min_xy_distance` fixes this without changing any geometric verdict.
