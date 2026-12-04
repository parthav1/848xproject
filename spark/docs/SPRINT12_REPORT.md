# Sprint 12 — Closed-Loop Adaptive Verification Report

**Repository**: `/fs/gamma-projects/FFD3D/Junhui/spark_research` (`branch: research/relation-verifier`, base commit `7940daab808584e2a74176f7a15c1f1acd48bdb1`)
**Sprint 10 / 11 / 11.1 Preservation**: Verified intact (`results/sprint10_goal`, `results/sprint11_obs`, `results/sprint11_unit_tests`, `results/sprint11_1_eval`, `results/sprint11_1_fresh_eval`, `results/sprint11_1_unit_tests`, `src/spark_bench/libero_pro/perception/relation_verifier_v1.py`, `SPRINT11_REPORT.md`). Official planner, behavior tree, SAM3 perception, spatial bindings, controllers, retry/fallback logic, and evaluator were left unmodified.

---

## Executive Summary & Checkpoint Status

| Checkpoint | Status | Key Evidence |
|---|---|---|
| **CP0 — Correctness fixes** | **PASS** | Added +6 cm translated large planar target / small overlapping patch regression test (`test_cp0_translated_large_plane_small_overlapping_patch`: unidirectional `temporal_med_dist_m=0.0125 m`, `prior_coverage_frac=0.0956`, rejected as `UNKNOWN / ambiguous_pose_partial_overlap`); separated `target_identity_ok`, `surface_overlap_ok`, and `pose_consistency_ok` in `resolve_temporal_target`; fixed `SPRINT11_1_REPORT.md` line 116 (`t9_tr5_c0`: `V2 = UNKNOWN`, `target_missing_points`). |
| **CP1 — Integrate into SPARK** | **PASS** | Minimal diff (`4` tracked files, `+24 / -1` lines) adding optional `--verify-placed-mode {original,vlm,geom_temporal,adaptive}`, `--verify-settle-steps=12`, `--verify-reobs-steps=10`, `--verify-unknown-policy=pass_abstain`, plus `adaptive_verify.py`. Explicit `SPARK_NO_ORACLE=1` and `SPARK_ORACLE_RETRY` unset; zero runtime oracle/GT influence. |
| **CP2 — Mandatory integration tests** | **PASS** | `6/6` behavior-tree control-flow scenarios pass (`src/spark_bench/tests/test_closed_loop_adaptive.py`) with traces in `results/sprint12_integration_tests/`. Full `pytest` suite (`34 passed in 21.35s`) re-verified after all code edits. |
| **CP3 — Small closed-loop pilot** | **PASS** | Single-episode gate completed and inspected first (`s12-single` Job `8700029`, `Ours` Task 4 trial 5: `goal.json`, `single_check_Ours_t4_tr5.mp4`, `single_check_keyframes.png`). Full 84-episode pilot (`4 arms x 7 Goal tasks [1,2,3,4,6,8,9] x init states 5..7`) completed cleanly (`sbatch` array `8700068_0..7` on `rtxa6000`/`l40s`, `28/28` `goal.json` files). |
| **CP4 — Closed-loop evaluation** | **PASS** *(Negative task-success delta)* | Adaptive verification raised local placement-predicate agreement from **66.7% (`B0`)** and **61.9% (`B1`, `B2`)** to **81.0% (`Ours`)**, resolved **100% (`4/4`)** of initial `UNKNOWN`s via bounded VLM fallback (vs `0%` in `B2`), and outperformed `B2` (`47.6%` vs `42.9%`), **but did NOT beat `B0` (`57.1%`) or `B1` (`52.4%`) on official task success** (`10/21` vs `12/21` `B0`) because SPARK's naive open-loop BT recovery rarely rescues true failures (`3/22 = 13.6%` across all arms, `1/8` in `Ours`) while false-positive recoveries (`t2_s6`, `t8_s7`) destroyed `2/2` valid states. |

---

## CP0 — Temporal Alignment & Report Correctness Fixes

1. **Separated `target_identity_ok`, `surface_overlap_ok`, and `pose_consistency_ok`** (`src/spark_bench/libero_pro/perception/relation_verifier.py`):
   - `resolve_temporal_target(...)` now independently evaluates and logs `target_identity_ok` (label/concept compatibility), `surface_overlap_ok` (current-to-prior NN median/p75 distance & inlier fraction), and `pose_consistency_ok` (requiring bidirectional `prior_coverage_frac >= 0.40`, or curved-rim circle-center agreement within `<= 2.5 cm`, or explicit `pose_binding_consistent=True`).
   - Small overlapping patches with small current-to-prior NN distance (`surface_overlap_ok=True`, `pose_consistency_ok=False`) return `temporal_status='ambiguous_pose_partial_overlap'` and refuse historical fusion, yielding `UNKNOWN`.
2. **CP0 Regression Test** (`test_cp0_translated_large_plane_small_overlapping_patch`, saved in `results/sprint12_unit_tests/cp0_regression_translated_plane_small_patch.json`):
   - Large planar target translated by +6 cm with only a small overlapping patch (`n_curr_clean=120`, `n_prior_clean=900`): `temporal_med_dist_m=0.0125 m`, `temporal_p75_dist_m=0.016 m`, `temporal_inlier_frac=1.0`, yet `prior_coverage_frac=0.0956`, `surface_overlap_ok=True`, `pose_consistency_ok=False` -> **`UNKNOWN` (`ambiguous_pose_partial_overlap`)**.
3. **Report Consistency Fix**:
   - Updated `SPRINT11_1_REPORT.md` line 116 to state accurately that `t9_tr5_c0` (`Put the cream cheese on the rack`, `gt_bddl = False`) returned `V2 = UNKNOWN (target_missing_points)` while `B0, B1, V1, V3` returned `VERIFIED`.

---

## CP1 — Minimal Integration Architecture

Tracked repository diff is strictly isolated to 4 files (`24 insertions, 1 deletion`):
- `src/spark_bench/fair/config.py`: added `verify_placed_mode: Literal['original', 'vlm', 'geom_temporal', 'adaptive'] = 'original'`, `verify_settle_steps: int = 12`, `verify_reobs_steps: int = 10`, and `verify_unknown_policy: Literal['pass_abstain', 'fail'] = 'pass_abstain'`.
- `src/spark_bench/libero_pro/executor.py`: stores `self._pre_place_snapshot` captured via `capture_pre_place_snapshot(self)` before `move_to_keypoint` when `holding=True` and `verify_placed_mode in ('geom_temporal', 'adaptive')`.
- `src/spark_bench/libero_pro/conditions.py`: renamed official function to `_verify_placed_original`; `verify_placed` dispatches directly to `_verify_placed_original` for `'original'` and `verify_placed_dispatch` otherwise; `_next_attempt` clears `self._pre_place_snapshot = None`.
- `src/spark_bench/fair/timing.py`: wraps `LLMClient._openai_generate` + `SPARKPlanner._openai_generate` once so VLM placement verification calls are accurately counted in `n_llm_calls` and `t_plan_s`.
- New runtime module `src/spark_bench/libero_pro/perception/adaptive_verify.py`:
  - `original` (`B0`): untouched official 2D XY check.
  - `vlm` (`B1`): single-shot local `Qwen3.8-27B` VLM verification from current agentview + wrist RGB + gripper aperture.
  - `geom_temporal` (`B2`): single-shot temporal 3D geometric verification without settling, re-observation, or VLM fallback.
  - `adaptive` (`Ours`): `verify_settle_steps=12` zero-action settling -> `obs1` -> if `VERIFIED`, return `pass`; else `verify_reobs_steps=10` additional settle -> `obs2` -> if `VERIFIED`, return `pass`; if `VIOLATED` & `VIOLATED` (confirmed), return `fail` (trigger official BT `fallback` recovery); otherwise (missing/ambiguous `UNKNOWN` or unconfirmed `(UNKNOWN, VIOLATED)` / `(VIOLATED, UNKNOWN)`) invoke local VLM once -> if still `UNKNOWN`, apply bounded `'pass_abstain'` policy (record `abstain`, never trigger destructive recovery on missing detection).

---

## CP2 — Mandatory Integration Test Results (`6/6 PASS`)

Re-run command (after final edits):
`pytest -v src/spark_bench/tests/test_closed_loop_adaptive.py src/spark_bench/tests/test_relation_verifier.py src/spark_bench/tests/test_post_conditions.py src/spark_bench/tests/test_attempt_ok.py` -> **`34 passed in 21.35s`**.

| Scenario | Test Function (`test_closed_loop_adaptive.py`) | Final Verdict (`status`) | `n_obs` / VLM | Executed BT Actions | Recovery Actions | Final Sim Step | `attempt_ok` |
|---|---|---|---|---|---|---|---|
| 1. Correct placement continues | `test_cp2_1_correct_placement_continues` | `VERIFIED` (`pass`) | 1 / `False` | `['move_to_place', 'release', 'wait']` | `[]` | 108 | `True` |
| 2. Confirmed violation triggers recovery | `test_cp2_2_incorrect_placement_confirmed_triggers_recovery` | `VIOLATED` (`fail`) | 2 / `False` | `['move_to_place', 'release', 'grasp_recovery', 'place_recovery', 'wait']` | `lift_for_retry@112, grasp@113, place@114` | 116 | `True` |
| 3. Missing detection re-observes (no false recovery) | `test_cp2_3_missing_detection_reobserves_not_destructive_recovery` | `VERIFIED` (`pass`) | 2 / `False` | `['move_to_place', 'release', 'wait']` | `[]` | 113 | `True` |
| 4. Settling object bounded re-observation | `test_cp2_4_moving_or_settling_object_bounded_reobservation` | `VERIFIED` (`pass`) | 2 / `False` | `['move_to_place', 'release', 'wait']` | `[]` | 113 | `True` |
| 5. Persistent uncertainty bounded termination | `test_cp2_5_persistent_uncertainty_bounded_termination` | `UNKNOWN` (`abstain`) | 2 / `True` (`1` call) | `['move_to_place', 'release', 'wait']` | `[]` | 113 | `True` |
| 6. Oracle access prohibition | `test_cp2_6_oracle_access_prohibition` | `VIOLATED` (`fail`) | 2 / `False` | `['move_to_place', 'release', 'grasp_recovery', 'place_recovery', 'wait']` (identical even with poisoned `oracle=True` or raising oracle) | `lift_for_retry@112, grasp@113, place@114` | 116 | `True` |

---

## CP3 & CP4 — Closed-Loop Pilot Evaluation (`84` Episodes: `4 Arms x 7 Goal Tasks x States 5–7`)

### Protocol & Single-Episode Gate
- **Goal Task IDs**: `[1, 2, 3, 4, 6, 8, 9]`, **Official Init States**: `5, 6, 7` (`--trial-offset 5 --num-trials 3`, `perturbation=task`).
- **Resolved Flags (`resolved_config.json`)**: `SPARK_NO_ORACLE=1`, `SPARK_ORACLE_RETRY=unset`, `SPARK_PHRASES_V2=1`, `SPARK_PICK_REGROUND_GATE_M=0.05`, `SPARK_MOTION_FIX=1`, `--no-bddl-hints --adaptive-prompts --wrist-verify --relation-bind --post-conditions --trace-frames 2`, planner `MIRALABS/Qwen3.8-27B-W4A16-AutoRound` (`QWEN_REVISION=a6754ef`), `MAX_SEQS=4`.
- **Single-Episode Gate**: Job `8700029` (`Ours` Task 4 state 5, `gammagpu21` L40S, 02m43s): inspected `goal.json`, `single_check_Ours_t4_tr5.mp4`, and `single_check_keyframes.png`. Robot grasped the tilted plate, captured unoccluded pre-place cabinet snapshot before `move_to_keypoint('drawer')`, released at step 532, waited 12 settling steps (`step_entry=532 -> obs1=546`), and verified `VERIFIED (supported_on_surface, temporal_status=fused_aligned)` with `0` recoveries and `success=True`.

### Aggregate CP4 Metrics (`results/sprint12_pilot/cp4_analysis.json`)

| Metric | `B0` (`original`) | `B1` (`vlm`) | `B2` (`geom_temporal`) | `Ours` (`adaptive`) |
|---|---:|---:|---:|---:|
| **Official Success Rate** | **12 / 21 (57.1%)** | 11 / 21 (52.4%) | 9 / 21 (42.9%) | 10 / 21 (47.6%) |
| Paired transitions vs `B0` (`both_pass / 0->1 / 1->0 / both_fail`) | `12 / 0 / 0 / 9` | `11 / 0 / 1 / 9` | `9 / 0 / 3 / 9` | `10 / 0 / 2 / 9` |
| Damaged vs `B0` (`B0=1 -> Arm=0` w/ recovery) | — | `1` (`t8_s7`) | `3` (`t1_s6, t2_s6, t8_s7`) | `2` (`t2_s6, t8_s7`) |
| Intra-episode damaged (`pred=T` -> FA rec -> `fail`) | `0` | `1` (`t8_s7`) | `2` (`t2_s6, t8_s7`) | `2` (`t2_s6, t8_s7`) |
| `verify_placed` calls (final `V / Vio / U`) | `21` (`15 / 5 / 1`) | `21` (`12 / 8 / 1`) | `22` (`9 / 9 / 4`) | `23` (`11 / 12 / 0`) |
| Episodes triggering placement recovery | `5` | `8` | `8` | `10` |
| Successful recoveries (overall / genuine on `pred=F`) | `2 / 1` | `3 / 1` | `1 / 0` | `1 / 1` (`t1_s6`) |
| Verifier accuracy vs `truth.predicate` at 1st check | `14 / 21` (**66.7%**) | `13 / 21` (**61.9%**) | `13 / 21` (**61.9%**) | **`17 / 21` (81.0%)** |
| Initial `UNKNOWN` events / Resolved rate | `1` / `0.0%` | `1` / `0.0%` | `4` / `0.0%` | **`4` / `100.0%` (`4/4` VLM)** |
| Timeouts (`executing action in terminated episode`) | `1` | `2` | `1` | `1` (`t4_s6`) |
| Total / Mean LLM calls (`verify_vlm_calls`) | `55` / `2.62` (`0`) | `76` / `3.62` (`20`) | `53` / `2.52` (`0`) | `61` / `2.90` (`4`) |
| Total / Mean end-to-end wall time (`s`) | `1046.56` / `49.84` | `1149.84` / `54.75` | `1090.71` / `51.94` | `1191.04` / `56.72` |
| Total / Mean sim steps | `22,559` / `1074.2` | `25,298` / `1204.7` | `23,285` / `1108.8` | `27,242` / `1297.2` |

### Per-Task Success Rates (`states 5, 6, 7`)

| Task ID | Perturbed Instruction | `B0` | `B1` (`vlm`) | `B2` (`geom`) | `Ours` (`adaptive`) |
|---:|---|---:|---:|---:|---:|
| `1` | `Put the plate on the stove` | `3/3` | `3/3` | `2/3` (`t1_s6` fail) | `3/3` (`t1_s6` recovered!) |
| `2` | `put the wine bottle in the bowl` | `1/3` | `1/3` | `0/3` | `0/3` (`t2_s6` damaged) |
| `3` | `Open the top layer of the drawer and put the cream cheese inside` | `3/3` | `3/3` | `3/3` | `3/3` |
| `4` | `Put the plate on the top of the drawer` | `1/3` | `1/3` | `1/3` | `1/3` |
| `6` | `put the wine bottle in the bowl` | `1/3` | `1/3` | `1/3` | `1/3` |
| `8` | `Put the wine bottle on the plate` | `3/3` | `2/3` | `2/3` | `2/3` (`t8_s7` damaged) |
| `9` | `Put the cream cheese on the rack` | `0/3` | `0/3` | `0/3` | `0/3` |

---

## Root-Cause Mechanistic Findings (Supported by Visual Frame Inspection)

1. **Higher Verifier Accuracy Alone Does Not Lift Closed-Loop Success When BT Recovery Has ~14% Rescue Rate**:
   - At first `verify_placed`, `Ours` improved predicate agreement to **81.0% (`17/21`, catching `8/10` failures)** vs `B0` (`66.7%`, catching only `4/10`).
   - However, SPARK's official BT `fallback` branch only replays `search_keypoint -> move_to_keypoint(offset_z=0) -> grasp -> move_relative(0.2) -> move_to_keypoint(target) -> release` without pose re-planning. Across all 4 arms combined, recoveries triggered on genuinely failed placements succeeded in only **`3 / 22` (`13.6%`)** episodes (`B0: 1/4`, `B1: 1/5`, `B2: 0/5`, `Ours: 1/8` on `t1_s6`).
2. **Adaptive Verification Fixed Single-Shot `B2` Fragility & Resolved 100% of `UNKNOWN`s**:
   - **False alarm prevented on `t8_s6` (`Put the wine bottle on the plate`)**: `B0`, `B1`, and `B2` all flagged `VIOLATED` (`seen only outside target` / `tilted` / `object_floating_above_surface`) and burned up to step `1990`, whereas `Ours` verified cleanly at step `1749` (`VERIFIED`, `supported_on_surface`, 0 recoveries, finished at step `1779`).
   - **Genuine recovery succeeded on `t1_s6` (`Put the plate on the stove`)**: Plate dropped beside the stove (`step 504`); `Ours` confirmed `no_target_support_near_object` and recovered to centered stove placement (`step 1102`, `OK`), while `B2` failed recovery (`step 1050`).
   - **`4/4` (`100%`) `UNKNOWN` resolution via bounded VLM fallback**: On `t4_s6`, `t4_s7`, `t6_s5`, and `t9_s7`, geometric re-observation remained `UNKNOWN` (`target_moved_or_inconsistent_prior` / `target_missing_points`), `B2` abstained without recovering (`0%`), whereas `Ours` invoked VLM fallback once and accurately diagnosed `VIOLATED` on all 4 genuine failures (`0% -> 100%` resolution rate, triggering only `4` VLM calls total vs `20` in `B1`).
3. **Why `Ours` Still Damaged `2` Valid Episodes (`t2_s6`, `t8_s7`)**:
   - **`t2_s6` (`put the wine bottle in the bowl`)**: Representative frames (`step 814–840`) confirm the tall dark wine bottle (`~24 cm`) was standing upright inside the shallow silver bowl (`~5 cm` high). Both `B2` and `Ours` flagged `insufficient_cavity_occupancy` twice because most bottle points lie above the shallow rim (`pred=True`), and recovery knocked the bottle out (`step 1656`). Conversely, `B1` (VLM) accurately noted *"base resting in the bowl's cavity and its body extending above the rim"* (`VERIFIED`). Container `IN` verification for tall objects in shallow bowls needs bottom-footprint containment rather than bulk above-rim point fraction alone.
   - **`t8_s7` (`Put the wine bottle on the plate`)**: Visual frames (`step 1028–1054`) show the bottle toppled sideways across the plate rim (`pred=True` in MuJoCo contact checks, yet resting horizontally across the raised rim / edge). All three non-trivial verifiers (`B1` VLM, `B2`, `Ours`) flagged `VIOLATED` (`lying on table` / `object_floating_above_surface`), and recovery destroyed the contact (`OK` -> `FAIL`).
   - **Task 9 BDDL discrepancy (`t9_s5`, `t9_s6`)**: As recorded directly in `goal.json` `truth`, `cream_cheese_1_main` rested at `z = 1.2054 m` (`t9_s5`) and `1.2057 m` (`t9_s6`) on the top rack structure, yet BDDL `(On cream_cheese_1 wine_rack_1_top_region)` evaluated `False`, causing all verifiers except `B0/B2` missing-object cases to output `VERIFIED`.

---

## Representative Artifacts Inventory

- Code & Tests: `src/spark_bench/fair/{config,timing}.py`, `src/spark_bench/libero_pro/{conditions,executor}.py`, `src/spark_bench/libero_pro/perception/{adaptive_verify,relation_verifier}.py`, `src/spark_bench/tests/{test_closed_loop_adaptive,test_relation_verifier}.py`
- Integration & Unit Traces: `results/sprint12_unit_tests/`, `results/sprint12_integration_tests/`
- Closed-Loop Raw Data & Analysis: `results/sprint12_pilot/{B0,B1,B2,Ours}/task_{1,2,3,4,6,8,9}/{goal.json,resolved_config.json,run.log}`, `results/sprint12_pilot/cp4_analysis.json`
- Representative Videos & Keyframe Sheets: `results/sprint12_pilot/single_check_Ours_t4_tr5/{single_check_Ours_t4_tr5.mp4,single_check_keyframes.png}`, `results/sprint12_pilot/viz_representative/*.{mp4,png}`
