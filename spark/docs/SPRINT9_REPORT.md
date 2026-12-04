# Sprint 9 — SPARK Official Reproduction Report

## 1. Repository & Environment
- **Repository**: `https://github.com/CWRU-AISM/sparkbot`
- **Directory**: `/fs/gamma-projects/FFD3D/Junhui/spark_research`
- **Commit**: `7940daab808584e2a74176f7a15c1f1acd48bdb1`
- **Submodules**:
  - `third_party/LIBERO`: `8f1084e3132a39270c3a13ebe37270a43ece2a01`
  - `third_party/LIBERO-PRO`: `eafdb809426b13153aa1e4c42d6601844217dfec` (dataset `zhouxueyang/LIBERO-Pro` @ `3a33dc4cfbea7ff5eac6764e9c557500972b6259`, SHA256 verified: `165b381759ea2ddd6f13be4c37844e50fe3158c1cfc5525c24c17a4f3e594c31`)
  - `third_party/sam3`: `5eb25fb54b70ec0cb16f949289053be091e16705` (with `pkg_resources` -> `importlib.resources.files` patch equivalent to `scripts/sam3.patch`)
- **Runtime Stack**: Python 3.12.16 (`uv` `.venv`), `torch 2.9.1+cu126`, `mujoco 3.4.0`, `robosuite 1.4.1`, `numpy 2.3.5`.
- **Planner**: Local `MIRALABS/Qwen3.8-27B-W4A16-AutoRound` (`a6754efcde1ea362616353759f0c97507775a5a9`), served via `scripts/serve_planner.sh` (`vllm==0.30.0`, `VLLM_USE_FLASHINFER_SAMPLER=0`) on GPU 0 (NVIDIA RTX A6000 48 GB), `17.71 GiB` VRAM.
- **Simulation + SAM3/DA3**: Executed separately on GPU 1 (NVIDIA RTX A6000 48 GB), Job `8674547` (`gammagpu13`).

## 2. Verification Checkpoints

| Checkpoint | Status | Concrete Evidence |
| :--- | :---: | :--- |
| 1. Freeze previous VoxPoser / RoboStream / RoboMME experiments | **PASS** | Independent directory `/fs/gamma-projects/FFD3D/Junhui/spark_research`, separate `.venv` |
| 2. Official install & `setup.sh` + unit tests (`smoke.sh` 1/6–3/6) | **PASS** | `pytest src/spark_core/tests src/spark_bench/tests -q -m "not slow"` 100% passed; LIBERO-PRO SHA256 verified; EGL context OK; `facebook/sam3` (`3c879f39826c281e95690f02c7821c4de09afae7`) downloaded |
| 3. Official `smoke.sh` (steps 4/6–6/6) | **PASS** | Step 4/6 scripted trial `1.00 (1/1)`; Step 5/6 planner `plan root: sequence`; Step 6/6 headline trials `1.00`; `[smoke] passed` (`runs/slurm/spark-8674547.log`) |
| 4. Official LIBERO-PRO example (`object position 1 0 5 wvrb_or_ph_rgs`) | **PASS** | `object position t0: 5/5 (100.0%)`, 0 timeouts, 0 errors (`results/one/object_position_1_0_5_wvrb_or_ph_rgs/object.json`) |
| 5. Saved success results, BTs, candidates, anchors, logs | **PASS** (no video emitted by official runner) | Official `run_libero_pro.py` / `scripts/run_item.sh` does **not** emit `.mp4` execution videos (`video` recording is not part of the official LIBERO-PRO launcher); all `bt_yaml`, `wrist_verify` candidates, `final_binding` spatial anchors, `grasp_outcomes`, and `step_events` are saved in `object.json` |
| 6. CaP-Bench / Robosuite execution interface check | **PASS (Not in released repo)** | Released repo executes via **Robosuite 1.4.1 inside LIBERO/LIBERO-PRO** (`src/spark_bench/libero_pro/`) and real-robot drivers (`src/spark_real/`); standalone CaP-Bench is **not** included in the released repository |
| 7. Exact source files audit | **PASS** | Verified directly in repo (listed in Section 4) |

## 3. LIBERO-PRO Example Results (`object`, `position`, task 1, states 0–4)
- **Task**: `pick_up_the_cream_cheese_and_place_it_in_the_basket`
- **Trials**: **5 / 5 Success (100.0%)**
- **Per-trial summary**:
  - Trial 0: `success=True`, `sim_steps=576` (`28.80 s`), `t_wall_s=37.56 s`, `n_llm_calls=3`, `n_detect_calls=9`, `wrist_verify` selected cand `5/8` (`[-0.118, -0.230, 0.018]`), `grasp=secured` (`aperture=0.04254 m`).
  - Trial 1: `success=True`, `sim_steps=575` (`28.75 s`), `t_wall_s=30.14 s`, `n_llm_calls=3`, `n_detect_calls=9`, `wrist_verify` selected cand `5/8` (`[-0.123, -0.236, 0.018]`).
  - Trial 2: `success=True`, `sim_steps=579` (`28.95 s`), `t_wall_s=30.91 s`, `n_llm_calls=3`, `n_detect_calls=9`, `wrist_verify` selected cand `5/8` (`[-0.115, -0.237, 0.018]`).
  - Trial 3: `success=True`, `sim_steps=566` (`28.30 s`), `t_wall_s=32.96 s`, `n_llm_calls=3`, `n_detect_calls=9`, `wrist_verify` selected cand `5/8` (`[-0.120, -0.233, 0.018]`).
  - Trial 4: `success=True`, `sim_steps=578` (`28.90 s`), `t_wall_s=30.81 s`, `n_llm_calls=3`, `n_detect_calls=9`, `wrist_verify` selected cand `5/8` (`[-0.116, -0.232, 0.018]`).

## 4. Exact Source Files Implementing Core Components
1. **SAM3 candidate generation & ranking**:
   - `src/spark_core/sam3.py` (`SPARKPerception`, `load_models`, `detect`, `ObjectDetection`)
   - `src/spark_bench/libero_pro/perception/detect.py` (`_detect_one_cam`, `detect_scene`, `bind_across_views`, `redetect_wrist`, `_merge_wrist_dets`)
   - `src/spark_bench/libero_pro/perception/wrist_verify.py` (`wrist_verify_picks`, VLM visual candidate disambiguation across numbered crops)
   - `src/spark_core/dedup.py` (`dedup_candidate_indices`)
2. **Spatial relation grounding**:
   - `src/spark_bench/libero_pro/perception/relations.py` (`_relation_choose`, `relation_bind_pick`, `drop_other_objects`)
   - `src/spark_bench/libero_pro/binding.py` (`BindingMixin`, `_merge_fresh_detections`, `keep_pick_binding`)
   - `src/spark_core/binding.py` (`sticky_associate`, `compute_scene_diff`, `is_self_occluded`)
3. **Behavior tree execution**:
   - `src/spark_core/bt_grammar.py` (`SELECTOR_TYPES`, `RETRY_TYPES`, `SEQUENCE_TYPES`)
   - `src/spark_core/bt_validator.py` (BT schema & cap validation)
   - `src/spark_bench/libero_pro/executor.py` (`LiberoExecutor`, `execute_on_libero`, `_flatten_tree`)
   - `src/spark_bench/libero_pro/primitives/` (`simple.py`, `keypoint.py`, `drawer.py`, `knob.py`, `push.py`)
4. **Runtime verification & recovery**:
   - `src/spark_bench/libero_pro/conditions.py` (`verify_grasp`, `verify_placed`, `search_keypoint`, `tilt_wrist`, `TreeMixin`)
   - `src/spark_bench/libero_pro/grasp_close.py` (`GraspCloseMixin`)
   - `src/spark_bench/dyn/` (`inject.py`, `run.py`, `metrics.py` for LIBERO-Displace)
   - `src/spark_core/grasp_outcome.py` & `src/spark_core/attribution.py`
