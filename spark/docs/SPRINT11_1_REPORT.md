# Sprint 11.1 — Temporal Geometric Verification Correctness Report

- **Repository**: `/fs/gamma-projects/FFD3D/Junhui/spark_research`
- **Branch**: `research/relation-verifier` (`HEAD` base `7940daab808584e2a74176f7a15c1f1acd48bdb1`, tracked official files unmodified)
- **Frozen Verifier SHA256**: `e3b212503e46736319553789eab556ea57a0fc3388a81da57f67c36295444bbc` (`src/spark_bench/libero_pro/perception/relation_verifier.py`)
- **Preserved Baseline Verifier (V1)**: `src/spark_bench/libero_pro/perception/relation_verifier_v1.py` (`64cae0ca8393988891b7081af59def0b63538c6bcd937997bf731970e9c45135`)
- **Constraints**: Sprint 10 (`results/sprint10_goal/`) and Sprint 11 (`results/sprint11_obs/`, `results/sprint11_unit_tests/`) preserved untouched; planner, controllers, benchmark, and recovery logic untouched; no closed-loop integration or training launched.

---

## Checkpoint Status Table

| Checkpoint | Status | Concrete Evidence |
|---|---|---|
| **CP0 — Evaluation integrity** | **PASS** | Dev (`trials {0,1}`, 14 eps) & Eval_Inspected (`trials {2,3,4}`, 21 eps) preserved and explicitly separated from Fresh Eval (`trials {5,6,7}`, 21 unused init states). Missing evaluator labels map strictly to `'INVALID'` (observed `0` missing across all 35+21=56 events). Labels matched to exact `ag`/`wr` observation timestamps (`0` entry-vs-ag-vs-wr discrepancies). Both `all_samples` and `relation_consistent` subsets reported; BDDL `on`/`in` separated from instruction relations (`tasks 2,6`). Observation input differences explicitly documented below. |
| **CP1 — Fix ON verification** | **PASS** | Replaced global `ConvexHull` acceptance with local physical support queries (`cKDTree` within `2.0 cm` under object bottom `obj_bot`), tightened floating tolerance (`2.5 cm > 1.5 cm` -> `VIOLATED`), added background-depth gap observability vs occlusion (`UNKNOWN` when unobservable). All 4 CP1 synthetic tests (5 cases: `float 2.5 cm`, `rails + observable gap`, `rails + unobservable gap`, `visible resting`, `occluded without/with prior`) PASSED. |
| **CP2 — Temporal target geometry** | **PASS** | Implemented `pre_place` capture (`pre_place_det_map` logged after `open_drawer`/grasp and before placement motion) + 3D `cKDTree` alignment (`resolve_temporal_target`) with identity validation and inlier fusion. Rejects moved/stale or identity-inconsistent priors as `UNKNOWN`; restores occluded container rims and surfaces when aligned. All 4 CP2 mandatory synthetic tests (`5` subcases) PASSED. |
| **CP3 — Efficiency** | **PASS** | Replaced dense brute-force pairwise distances with `scipy.spatial.cKDTree`. On `4000 x 1500` points: `max_abs_diff = 0.0`, brute force `809.30 ms / 228.88 MB` vs `cKDTree` **`2.87 ms / 0.077 MB`** (~282x faster, ~2972x lower peak memory). On `50000 x 10000`: **`36.38 ms / 0.844 MB`**. End-to-end real latency dropped from `~2030 ms` mean / `8968 ms` p95 (`V1`) to **`24.3 ms` mean / `52.7 ms` p95** (`V2`) and **`63.9 ms` mean / `127.6 ms` p95** (`V3`). |
| **CP4 — Offline comparison & regression** | **PASS** | Compared `B0`, `B1`, `V1`, `V2`, `V3` across `sprint11_obs` (Dev, Eval_Inspected, All, Relation-Consistent) and on a freshly collected **21-episode Fresh Eval set** (`trials 5,6,7` from unused official init states collected strictly *after* freezing `relation_verifier.py`). Zero regressions in `pytest` (`24/24 passed`: 16 verifier tests + 8 `test_post_conditions.py` tests). |

---

## CP0 — Observation Inputs Comparison & Label Audit

### Observation Input Differences Across Verifiers

| Method | Inputs Used (Strictly Policy-Accessible; Zero Simulator Truth) |
|---|---|
| **B0 (Original SPARK)** | Gripper apertures (`before, after`), initial bound `ex.det_map[container]` extent (`_footprint`), fresh `agentview` + `wrist` SAM3 `ObjectDetection.position_3d` centroids (2D XY box check). |
| **B1 (Direct VLM)** | Fresh `agentview` RGB + `wrist` RGB images, perturbed `instruction`, target object/container labels, `relation` parameter, gripper `aperture_before_m` & `aperture_after_m` passed to `Qwen3.8-27B-W4A16-AutoRound`. |
| **V1 (Sprint 11 Geometric)** | Fresh `agentview` + `wrist` SAM3 backprojected 3D point clouds, apertures, perturbed instruction / relation param, plus fallback to initial `det_map` container points only when fresh container detection confidence < `0.25`. Global `ConvexHull` XY support for `ON`. |
| **V2 (Local, No Temporal Prior)** | Current post-placement `agentview` + `wrist` SAM3 3D point clouds (`conf >= 0.25`), unmasked local `ag_depth` background points (gap observability), apertures, instruction / relation param. **No temporal prior**. |
| **V3 (Temporal Prior)** | Same current observations as `V2` (with weak partial target acceptance `>= 0.10` only when 3D-aligned with prior) **plus** validated pre-placement target point cloud (`pre_place_det_map` in Fresh Eval; `init_det_map` in `sprint11_obs`). Refuses fusion (`UNKNOWN`) on moved or identity-mismatched priors. |

### Evaluator Label & Timestamp Integrity
- **Missing labels (`INVALID`)**: `0` missing across all `35` `sprint11_obs` events and all `21` `fresh_eval` events.
- **Timestamp alignment**: In `fresh_eval`, `eval_truth` recorded exact `entry_sim_step`, `ag_capture_sim_step`, and `wr_capture_sim_step` BDDL predicate truth (`0` mismatches between entry, `ag`, and `wr` timestamps across all 21 episodes; `0` mismatches between `entry` and `post_b0` across all 35 `sprint11_obs` events).
- **BDDL vs Instruction Relation Separation**: Tasks `{1, 3, 4, 8, 9}` (`25/35` in `sprint11_obs`, `15/21` in `fresh_eval`) are **relation-consistent** (`req_rel == bddl_rel`). Tasks `{2, 6}` (`"put the wine bottle in the bowl"`) request `IN`, while LIBERO BDDL evaluates `(on wine_bottle_1 akita_black_bowl_1)` (`check_contain` raises `NotImplementedError` on `akita_black_bowl_1`). Both `all_samples` and `relation_consistent` subsets are reported separately below.

---

## CP1, CP2 & CP3 — Synthetic Unit Tests (`16/16` Passed + `8/8` Existing Post-Condition Tests)

`pytest -v src/spark_bench/tests/test_relation_verifier.py src/spark_bench/tests/test_post_conditions.py`: **24 passed, 0 failed**.
- `cp1_test1_float_2_5cm`: expected `VIOLATED`, observed `VIOLATED` (`object_floating_above_surface`)
- `cp1_test2a_rails_observable_gap`: expected `VIOLATED`, observed `VIOLATED` (`unsupported_over_observable_gap`)
- `cp1_test2b_rails_unobservable_gap`: expected `UNKNOWN`, observed `UNKNOWN` (`supporting_surface_unobserved_or_occluded`)
- `cp1_test3_on_visible_surface`: expected `VERIFIED`, observed `VERIFIED` (`supported_on_surface`)
- `cp1_test4a_occluded_no_prior`: expected `UNKNOWN`, observed `UNKNOWN` (`supporting_surface_heavily_occluded`)
- `cp1_test4b_occluded_with_prior`: expected `VERIFIED`, observed `VERIFIED` (`supported_on_surface`)
- `cp2_test1_occluded_rim_inside`: `V2 = UNKNOWN`, `V3 = VERIFIED` (`contained_inside_region`)
- `cp2_test2_occluded_rim_outside`: expected `VIOLATED`, observed `VIOLATED` (`object_outside_container_xy_region`)
- `cp2_test3_target_moved`: expected `UNKNOWN`, observed `UNKNOWN` (`target_moved_or_inconsistent_prior`)
- `cp2_test4a_missing_prior_occluded`: expected `UNKNOWN`, observed `UNKNOWN` (`partially_occluded_container_rim`)
- `cp2_test4b_inconsistent_prior_label`: expected `UNKNOWN`, observed `UNKNOWN` (`inconsistent_prior_identity`)
- `cp3_efficiency` (`results/sprint11_1_unit_tests/cp3_efficiency.json`): `max_abs_diff = 0.0`, brute-force `809.30 ms / 228.88 MB` vs `cKDTree` `2.87 ms / 0.08 MB` (`4000 x 1500`); `50000 x 10000` in `36.38 ms / 0.84 MB`.

---

## CP4 — Offline Comparison Tables

### 1. Fresh Unseen Evaluation Set (`fresh_eval`, unused official init states `trials 5,6,7`, `N = 21`)

Includes `pre_place` pre-placement target capture logged right before placement motion (after drawer opening).

#### All Fresh Eval Samples (`N = 21`: `11` Positives, `10` Negatives)

| Verifier | TP / FP / TN / FN / UNK(P/N) | Accuracy | Coverage | UNK Rate | FAR | FRR | Mean / Med / P95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **B0 (Original SPARK)** | 11 / 4 / 5 / 0 / (0/1) | 76.19% | 95.24% | 4.76% | 40.00% | 0.00% | 394.4 / 396.2 / 670.9 ms |
| **B1 (Qwen3.8-27B VLM)** | 11 / 3 / 7 / 0 / (0/0) | 85.71% | 100.00% | 0.00% | 30.00% | 0.00% | 1580.5 / 1492.9 / 2204.6 ms |
| **V1 (Sprint 11 Geom)** | 10 / 1 / 7 / 1 / (0/2) | 80.95% | 90.48% | 9.52% | 10.00% | 9.09% | 1951.5 / 16.7 / 9292.4 ms |
| **V2 (Local, No Prior)** | 6 / 0 / 5 / 1 / (4/5) | 52.38% | 57.14% | 42.86% | **0.00%** | 9.09% | **24.0 / 19.1 / 56.8 ms** |
| **V3 (Temporal Prior)** | 9 / 1 / 5 / 2 / (0/4) | 66.67% | 80.95% | 19.05% | **10.00%** | 18.18% | **62.2 / 36.1 / 148.0 ms** |

#### Fresh Eval — Relation-Consistent Subset (`N = 15`: Tasks `{1,3,4,8,9}`, `9` Positives, `6` Negatives)

| Verifier | TP / FP / TN / FN / UNK(P/N) | Accuracy | Coverage | UNK Rate | FAR | FRR | Mean / Med / P95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **B0 (Original SPARK)** | 9 / 2 / 3 / 0 / (0/1) | 80.00% | 93.33% | 6.67% | 33.33% | 0.00% | 441.9 / 486.0 / 686.0 ms |
| **B1 (Qwen3.8-27B VLM)** | 9 / 2 / 4 / 0 / (0/0) | 86.67% | 100.00% | 0.00% | 33.33% | 0.00% | 1515.2 / 1492.9 / 1923.5 ms |
| **V1 (Sprint 11 Geom)** | 9 / 1 / 3 / 0 / (0/2) | 80.00% | 86.67% | 13.33% | 16.67% | 0.00% | 2727.7 / 298.6 / 9566.6 ms |
| **V2 (Local, No Prior)** | 5 / 0 / 2 / 1 / (3/4) | 46.67% | 53.33% | 46.67% | **0.00%** | 11.11% | 24.4 / 20.3 / 66.7 ms |
| **V3 (Temporal Prior)** | 8 / 1 / 2 / 1 / (0/3) | 66.67% | 80.00% | 20.00% | **16.67%** | 11.11% | 71.4 / 34.1 / 174.6 ms |

### 2. Existing `sprint11_obs` Dataset (Dev & Inspected Eval; step-0 `init_det_map` prior only)

- **Development Split (`N = 14`, trials `{0,1}`)**:
  - `B0`: Acc `64.29%`, FAR `83.33%`, FRR `0.00%`
  - `B1`: Acc `64.29%`, FAR `83.33%`, FRR `0.00%`
  - `V1`: Acc `85.71%`, FAR `33.33%`, FRR `0.00%`, Latency `2720.9 ms`
  - `V2`: Acc `64.29%`, FAR `33.33%`, FRR `0.00%`, UNK `21.43%` (`t3_tr0`, `t4_tr0,1` occluded without prior), Latency `24.6 ms`
  - `V3`: Acc `71.43%`, FAR `33.33%`, FRR `0.00%`, UNK `14.29%` (restored `t4_tr0,1` via aligned `init`, rightly rejected moved step-0 `t3` drawer as `UNKNOWN`), Latency `76.3 ms`
- **Inspected Eval Split (`N = 21`, trials `{2,3,4}` — explicitly treated as inspected)**:
  - `B0`: Acc `42.86%`, FAR `72.73%`, FRR `40.00%`
  - `B1`: Acc `66.67%`, FAR `54.55%`, FRR `10.00%`
  - `V1`: Acc `66.67%`, FAR `27.27%`, FRR `30.00%`, UNK `4.76%`, Latency `1568.9 ms` (`8785.7 ms` p95)
  - `V2`: Acc `52.38%`, FAR `27.27%`, FRR `10.00%`, UNK `28.57%` (`t2_tr2/t6_tr2,3` partial rim -> `UNKNOWN` instead of FN), Latency `24.1 ms`
  - `V3`: Acc `38.10%`, FAR `36.36%`, FRR `40.00%`, UNK `23.81%` (step-0 `init` drawer in `t3` rightly rejected as moved `UNKNOWN`; `t2_tr2/t6_tr2,3` relation-mismatch cases rejected as `IN`-outside-bowl), Latency `55.6 ms`
- **All `sprint11_obs` (`N = 35`)** / **Relation-Consistent (`N = 25`)**:
  - Full tables saved in `results/sprint11_1_eval/sprint11_obs_summary.json` and `sprint11_obs_comparison.csv`.

---

## Key Behavioral & Failure Analysis

1. **Temporal Prior Impact (`V2` -> `V3` on Fresh Eval)**:
   - Without temporal prior (`V2`), local physical support & crescent-rim checks conservatively abstain (`UNKNOWN` = `42.86%`) whenever the placed object or gripper occludes the target beneath it (`t3_tr6,7`, `t4_tr5`, `t4_tr7`), achieving **`0.00%` FAR**.
   - With `pre_place` temporal geometry (`V3`), aligned pre-placement geometry reduces `UNKNOWN_POS` from **`4` -> `0`** (covering `t3_tr5,6,7` drawer at `1.4 mm` median alignment and `t4_tr5` cabinet top at `0.0 mm`, and detecting the observable overhang gap on negative `t4_tr7` via `unsupported_over_observable_gap`), while keeping Fresh Eval **FAR at `10.0%` (`1/10`) vs `B0`'s `40.0%` (`4/10`) and `B1`'s `30.0%` (`3/10`)**, and reducing latency by **~31x** vs `V1` (`62 ms` vs `1,952 ms`).
2. **Moved / Perturbed Target Safety**:
   - On `sprint11_obs` Task 3 (where only step-0 `init` was saved before `open_drawer`), `V3` detects the `6.4–6.9 cm` drawer displacement (`inlier ~27%`) and refuses stale fusion (`UNKNOWN`), whereas with `pre_place` logged right before placement in `fresh_eval`, `V3` aligns `t3_tr5,6,7` (`med = 1.4 mm`, `inlier = 96.3%`) and achieves `3/3 VERIFIED`.
   - On `t4_tr6` and `t6_tr5` in `fresh_eval` (failed placements where the target bumped/shifted), `V3` again cleanly returned `UNKNOWN (target_moved_or_inconsistent_prior)`.
3. **Remaining Error Cases on Fresh Eval**:
   - `t8_tr7_c0` (`Put the wine bottle on the plate`, `gt=True`, FN on `V2` & `V3`): At the exact release frame, the bottle bottom was at `dz_bot_m = +0.0242 m` (`2.42 cm`) above the plate before gravity settled it onto the plate (`> 1.5 cm` floating threshold).
   - `t2_tr6_c0` (`put the wine bottle in the bowl`, `gt_bddl=True`, relation-inconsistent `req=IN` vs `bddl=ON`, FN on `V3`): `low_xy_hull_frac = 0.096` because the wine bottle leaned across the small bowl rim while still satisfying LIBERO's `On` contact check.
   - `t9_tr5_c0` (`Put the cream cheese on the rack`, `gt_bddl = False`): `V2` returned `UNKNOWN` (`target_missing_points`, due to missing fresh rack detection >= 0.25 without temporal prior), while `B0, B1, V1, V3` returned `VERIFIED` (FP against LIBERO's strict `(on cream_cheese_1 wine_rack_1_top_region)` BDDL sub-site even though the box physically rests on the wooden rack slats).
