# 848xproject

Training-free, language-guided robotic manipulation: from VoxPoser to SPARK. This repository collects the code behind our project.
Everything here is simulation only and uses local open-weight models (no paid APIs).

## Story in one paragraph

We first explored VoxPoser (dependency-scoped recovery, whole-arm collision-aware timing, planner quality) and RoboStream (occlusion memory).
We then chose SPARK (Sequential Planning via Anchored Robotic Keypoints) as the backbone and kept two changes that held up on held-out
LIBERO-PRO Goal states under the Strict protocol: **part-aware grounding** (`--iou-dedupe`) and an **object-centric closed-loop push** (`--push-servo`).
On 250 held-out episodes (states 25-49): our VoxPoser port 26, SPARK 116, ours 141.

## Layout

| Directory | Contents |
|---|---|
| `spark/` | Our changes to SPARK (only changed and new files, plus `spark_changes_vs_upstream.patch` against upstream `CWRU-AISM/sparkbot` @ `7940daa`), reports, research log, Slurm examples |
| `voxposer/` | VoxPoser-on-RLBench research code: evaluation protocol, perturbations, recovery policies (H1), whole-arm timing (H2), verify-and-repair, analysis scripts |
| `planner_study/` | Offline stronger-planner study: frozen prompts, original and Claude-generated programs, replay harness, per-instance results, and the blocked long-horizon H1 screen |
| `robostream/` | Occlusion-memory control experiment without hidden-state leakage (record script, analysis, results, figures) |
| `deployment/` | Environment setup: RLBench + CoppeliaSim + VoxPoser (pixi), vLLM environment, SPARK scripts and submodule list |

## Which code reproduces which experiment

| Experiment | Where |
|---|---|
| SPARK reproduction and Strict baseline (22/50) | `spark/` + `deployment/spark_scripts/`, `spark/docs/SPRINT9_REPORT.md`, `SPRINT10_REPORT.md` |
| Placement verifiers: 3D relation, temporal, adaptive closed loop (84 episodes) | `spark/src/spark_bench/libero_pro/perception/*verif*.py`, `spark/slurm/sprint1[0-2]__*`, `spark/docs/SPRINT11*_REPORT.md`, `SPRINT12_REPORT.md` |
| Drawer grounding: real SAM3 masks, centroid vs IoU dedupe | `spark/html_experiments/drawer_mask_probe/` (`probe.sbatch` runs `probe_dedupe.py` on a GPU) |
| Closed-loop push, push figures, friction stress | `spark/src/spark_bench/libero_pro/primitives/push.py`, `spark/html_experiments/push_figures/`, `spark/slurm/sprint16__r3_phys_*.sbatch` |
| Held-out three-way comparison (states 25-49) and all recomputed numbers | `spark/slurm/sprint16__r3_{base_spark,ours,base_voxposer}.sbatch`, `spark/html_experiments/recompute/recompute.py` (`NUMBERS.md` lists every number with its source) |
| Round-2 ablations (release height, object servo) | `spark/slurm/sprint16__r2_*.sbatch`, `spark/docs/FINAL_REPORT.md` |
| VoxPoser port to LIBERO | `spark/src/spark_bench/voxposer_libero/` |
| VoxPoser on RLBench: baseline 64/215, H1 slip recovery, H2 whole-arm timing, verify-and-repair | `voxposer/` (`suite.sbatch`, `qwen_*.sbatch`, `EVAL_PROTOCOL.md`) |
| Offline stronger-planner study (6/12 vs 8/12) | `planner_study/` (`scripts/run_batch.sh`, `scripts/collect.py`) |
| Long-horizon H1 screen (blocked) | `planner_study/h1_long_horizon_screen/` |
| RoboStream baseline (2/8) | `robostream/baseline_sprint3/` |
| RoboStream memory control without leakage | `robostream/` (`record_occlusion.py`, `analyze.py`, `git_diff.patch`) |

## SPARK: how to reproduce

1. Clone upstream SPARK at `7940daa` and its submodules (`deployment/spark_scripts/gitmodules.txt`: LIBERO, LIBERO-PRO, SAM3; apply `deployment/spark_scripts/sam3.patch`).
2. Apply `spark/spark_changes_vs_upstream.patch`, or copy the files under `spark/src`, `spark/scripts`, `spark/analysis` over the upstream tree.
3. Set up the environment with `deployment/spark_scripts/setup.sh`, serve the planner with `serve_planner.sh` (Qwen3.8-27B W4A16 in our runs), and run an evaluation with the Slurm examples in `spark/slurm/`.
   Final held-out comparison: `spark/slurm/sprint16__official_eval.sbatch` (states 0-4) and `sprint16__r3_*.sbatch` (states 25-49); flags are default-off.
4. Strict protocol: `SPARK_NO_ORACLE=1` (set by default in `fair/__init__.py`); simulator ground truth and the official success predicate never influence a decision.

Key code: `spark/src/spark_bench/libero_pro/perception/prompts.py` (mask-IoU dedupe), `primitives/push.py` and `primitives/_common.py` (closed-loop push),
`fair/config.py` (flags). Full reports: `spark/docs/FINAL_REPORT.md`, `spark/docs/RESEARCH_LOG.md`.

## VoxPoser: how to reproduce

See `deployment/RLBENCH_VOXPOSER_SETUP.md` (RLBench, CoppeliaSim 4.1, VoxPoser clone, vLLM), `voxposer/EVAL_PROTOCOL.md` and `voxposer/README.md`.
`voxposer/suite.sbatch` and `qwen_*.sbatch` are Slurm examples; replace `YOUR_USERNAME` and the cluster paths.

## Planner study

`planner_study/PLANNER_BRIEF.md` is the exact brief given to an isolated offline planner; `prompts/` are the frozen inputs; `sonnet_programs/` and `original/` are the generated programs;
`runs/*/summary.txt` are the replay results (original Qwen programs 6/12, Claude programs 8/12 on 12 instances chosen as 6 successes and 6 failures; a small paired probe, not a benchmark rate).

## Notes and attribution

- `spark/` builds on SPARK (https://github.com/CWRU-AISM/sparkbot, Apache-2.0). `voxposer/voxposer_src` and `spark/src/spark_bench/voxposer_libero/voxposer_src` are modified copies of VoxPoser (https://github.com/huangwl18/VoxPoser, MIT).
  The RoboStream control builds on https://github.com/yu2hi13/RoboStream.
- Personal data (e-mail addresses, home paths) was removed; cluster paths (`/fs/gamma-projects/...`) are kept as examples.
- Negative and inconclusive results are documented as such in the reports. In particular the VoxPoser number in the final comparison is our own single-run adaptation, not a verified reproduction.
