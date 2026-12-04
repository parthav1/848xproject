# Sprint 10 — SPARK Strict Baseline & Failure Diagnosis

## Checkpoint 0 — Repository Integrity: **PASS**
- **Directory**: `/fs/gamma-projects/FFD3D/Junhui/spark_research`
- **Commit**: `7940daab808584e2a74176f7a15c1f1acd48bdb1`
- **`git status --short`**: ` ? third_party/LIBERO-PRO`, `?? SPRINT9_REPORT.md`, `?? runs/` (zero modified tracked files in root repo)
- **`git diff`**: empty
- **Submodules** (`git submodule status --recursive`):
  - `8f1084e3132a39270c3a13ebe37270a43ece2a01 third_party/LIBERO`
  - `eafdb809426b13153aa1e4c42d6601844217dfec third_party/LIBERO-PRO`
  - `5eb25fb54b70ec0cb16f949289053be091e16705 third_party/sam3`
- **Compatibility patch only**: `third_party/sam3/sam3/model_builder.py` (`pkg_resources` -> `importlib.resources.files`, equivalent to `scripts/sam3.patch`, zero algorithmic modifications).

## Checkpoint 1 — Official Strict Protocol Verification: **PASS**
- **Official Strict item list**: `repro/libero_pro_strict_items.txt` uses arm **`wvrb_ph_rgs_pc_mf`** for all `goal task` items.
- **Resolved Strict Flags (`scripts/run_item.sh`, `src/spark_bench/fair/__init__.py`, `executor.py`, `conditions.py`)**:
  - `SPARK_NO_ORACLE=1` (default in `fair/__init__.py:11`; mid-episode `check_success` reads gated in `executor.py:223` & `fair/execution.py:87`)
  - `SPARK_ORACLE_RETRY` unset (no `_or` token; retry decisions use `tree_ok` / robot evidence in `fair/execution.py:97-113`)
  - `post_conditions=True` (`_pc` -> `--post-conditions`; `executor.py:242-243` invokes `self._run_tree(score)` instead of `_flatten_tree`)
  - `SPARK_MOTION_FIX=1` (`_mf`), `wrist_verify=True` (`wv`), `relation_bind=True` (`rb`), `SPARK_PHRASES_V2=1` (`_ph`), `SPARK_PICK_REGROUND=1` (`_rg`), `SPARK_PICK_REGROUND_GATE_M=0.05` (`_rgs`)
  - **Runtime recovery**: BT-internal `retry`/`fallback` walked by `_run_tree(score)` + default blind retract & re-plan (`--no-blind-replan` unset, `--layered-recovery` unset).
  - **Final evaluation**: Single `env.check_success()` read after the final action (`fair/__init__.py:4`).
  - **Diff from Sprint 9 Quick Start**: Sprint 9 used `wvrb_or_ph_rgs` (with `SPARK_ORACLE_RETRY=1` and without `_pc`/`_mf`).

## Checkpoint 2 — Single Episode Strict Verification: **PASS**
- **Launch Command**:
  `SPARK_TRACE=1 SPARK_TRACE_FRAMES=2 bash scripts/run_item.sh results/sprint10_cp2 object position 1 0 1 wvrb_ph_rgs_pc_mf` (Job `8674749`, `gammagpu20` L40S 48 GB)
- **Evidence (`results/sprint10_cp2/object_position_1_0_1_wvrb_ph_rgs_pc_mf/object.json`)**:
  - **BT execution path**: `_run_tree(score)` confirmed via `tree_runs: [{'reattempts': 0, 'no_handler': [], 'ok': True}]`
  - **`pc_events`**:
    1. `verify_grasp`: `status='pass'`, `reason='aperture'` (`0.04254 m`, `telemetry='secured'`), even though `truth.predicate=False` (proving no predicate leakage).
    2. `verify_placed`: `status='pass'`, `reason='seen in target'`, `truth.predicate=True`.
  - **`step_events`**: `move_to_keypoint('cream cheese')` -> `grasp` -> `move_relative(dz=0.2)` -> `move_to_keypoint('basket')` -> `release`.
  - **Official Final Success**: **`True`** (`578` env steps). Video rendered: `results/sprint10_cp2/cp2_T0.mp4` (`289` frames).

## Checkpoint 3 — Goal Task Strict Baseline (50 Episodes): **PASS**
- **Launch Command**: `SPARK_TRACE=1 SPARK_TRACE_FRAMES=4 bash scripts/run_item.sh results/sprint10_goal goal task <0..9> 0 5 wvrb_ph_rgs_pc_mf` (Job `8675210`, 48 GB A6000/L40S GPUs)
- **Coverage**: **50 / 50** unique `(task_id, trial)` pairs (`t0..t9` × `trials 0..4`), `run twice: 0`, `episode timeouts: 1`.
- **Overall Success**: **`44.0% [24.0, 66.0]` (22 / 50)**
- **Per-Task Breakdown**:
  - `t0` (`open_the_middle_drawer_of_the_cabinet`): **2/5 (40%)**
  - `t1` (`put_the_bowl_on_the_stove`): **5/5 (100%)**
  - `t2` (`put_the_wine_bottle_on_top_of_the_cabinet`): **2/5 (40%)**
  - `t3` (`open_the_top_drawer_and_put_the_bowl_inside`): **5/5 (100%)**
  - `t4` (`put_the_bowl_on_top_of_the_cabinet`): **1/5 (20%)**
  - `t5` (`push_the_plate_to_the_front_of_the_stove`): **0/5 (0%)**
  - `t6` (`put_the_cream_cheese_in_the_bowl`): **1/5 (20%)**
  - `t7` (`turn_on_the_stove`): **1/5 (20%)**
  - `t8` (`put_the_bowl_on_the_plate`): **4/5 (80%)**
  - `t9` (`put_the_wine_bottle_on_the_rack`): **1/5 (20%)**
- **Timing** (`n=50`): `t_wall_s` med `41.4 s` (p90 `69.7 s`), `t_plan_s` med `18.8 s`, `n_llm_calls` med `3.0`, `t_perception_s` med `3.2 s`.

## Checkpoint 4 — Failure Diagnosis (28 Failed Episodes): **PASS**
Across the 28 failed episodes (`runs/sprint10_goal/analysis/sprint10_failures.json`), evaluator-only truth + `pc_events` isolate four concrete recurring failure modes:
1. **Incorrect placement falsely accepted (`verify_placed` False Positives) — 9 / 28 failures (`t2` tr0/1, `t4` tr0, `t6` tr0/3, `t9` tr0/2/3/4)**:
   - `verify_placed` returned `'pass'` (`'seen in target'`) while `truth.predicate` was `False`, ending the tree as `ok=True` with zero recovery triggered.
2. **Non-pick/place primitives lack runtime verification (`pcs=[]`) — 8 / 28 failures (`t0` tr0/2/4, `t5` tr0–4)**:
   - `open_drawer` (`t0`) and `push_object` (`t5`, 0/5) emit zero `pc_events`; `_run_tree` finishes with `tree_runs: [{'ok': True}]` even when the drawer/plate goal was not achieved.
3. **Timeouts / exhausted recovery loops — 7 / 28 failures (1 episode timeout, 6 hitting `sim_steps=1990`)**:
   - Includes repeated `empty_close` / `not_reached` grasps (`t2` tr3, `t6` tr1/2, `t8` tr4, `t7` tr0/1/3) and failed `search_keypoint` (`'not found'`).
4. **False-negative `verify_placed` destroying a solved state — 1 / 28 failures (`t4` tr2)**:
   - At release, `truth.predicate` was already **`True`**, yet `verify_placed` fired `'fail'` (`'nothing held at release'`), triggering recovery and 2 replans (`sim_steps=1990`) that destroyed the solved state.
5. **Wrong/empty grasp falsely accepted (`verify_grasp` False Positive) — 1 / 28 failures (`t7` tr2)**:
   - `verify_grasp` passed on `'aperture'` (`truth.pick_body=None`, holding `'flat_stove_1_button'`).

## Deliverables
- Raw per-episode CSV & Failure JSON: `runs/sprint10_goal/analysis/sprint10_goal_episodes.csv`, `sprint10_failures.json`
- Representative Videos: `results/sprint10_cp2/cp2_T0.mp4`, `runs/sprint10_goal/analysis/videos/*.mp4`
- All 10 raw `goal.json` files + official runner/protocol scripts packaged in `runs/sprint10_deliverables.zip`
