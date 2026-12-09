# 848xproject

Training-free, language-guided robotic manipulation: from VoxPoser to SPARK. This repository collects the code behind our project.
All robot experiments run in simulation. The historical held-out comparison used a local open-weight model. This branch also evaluates SPARK's voxel avoidance map with a metered GPT planner on LIBERO-PRO. [Avoidance results and videos](results/avoidance-gpt/README.md) · [Run instructions](spark/docs/AVOIDANCE.md)

## The 229/250 branch

`spark-229-visual-skills` contains the SPARK implementation that scored **229/250** on the ten LIBERO-PRO Goal tasks. Add `--visual-skills bowl plate_drawer stove rack` to the ordinary runner to enable its four instruction-specific controllers. Five task IDs use those controllers and five use the original Qwen planner. The previous policy scored **141/250** on the same initial states. [Scorecard](results/score-improvement/SCORE.md) · [Side-by-side recordings](results/score-improvement/matched-state25/README.md)

To verify 229 from the published simulator records on a CPU, run:

```bash
python3 spark/scripts/summarize_visual_skills.py --root results/score-improvement --require-complete
```

The separate `moving-destination` branch contains the task-independent interruption and recovery experiments. [Dynamic experiment and results](https://github.com/parthav1/848xproject/tree/moving-destination/results/moving-destination)

Hassan's placement study evaluates geometric alignment on the bowl and rack, then moves the bowl halfway through transport to compare visual retargeting with cached and refreshed avoidance maps. [Official results and figures](results/placement_eval/README.md) · [Simulator recordings](results/placement_eval/media/README.md)


This branch tests interruption recovery on LIBERO. The experiments share the same initial plan, move a destination during a transfer, and compare native SPARK, camera tracking and model-based replanning. [Moving-destination experiment and recordings](results/moving-destination/README.md) · [Evidence for the paper and presentation](spark/docs/PRESENTATION_EVIDENCE.md)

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

## Results and visualizations

All clips are real recorded simulator episodes (annotation labels only are drawn). Held-out LIBERO-PRO Goal states 25-49, Strict protocol, 250 episodes per method.

| VoxPoser port | SPARK | Ours (part-aware grounding + closed-loop push) |
|---|---|---|
| 26/250 | 116/250 | **141/250** |

A follow-up reran all 250 episodes on the same split with four instruction-specific RGB-D skills and the original Qwen planner for other instructions. It scored **229/250 (91.6%)**. The skills accounted for 87 of the 88 additional successes and passed 24/25 trials on five newly sampled layouts. [Follow-up results and simulator recordings](results/score-improvement/README.md)

Per task: [`results/heldout_per_task.csv`](results/heldout_per_task.csv). Paired by state: 26 states where only ours succeeds (t0 6, t3 3, t5 16, t7 1) vs 1 where only SPARK does (t7), sign test p = 4e-7.
Seven of ten tasks have unchanged aggregate counts; the gain is concentrated in t0, t3 and t5. On t5 the "ours" arm also has part-aware grounding on, so +16 is both changes together.
Push controls on development states (t5): exact-length open loop 2/10 vs closed loop 8/10; with a 4 cm injected error 0/10 vs 9/10; friction x0.3 0/16 vs 9/16 (p = 0.0008).
Not shown to help: the VoxPoser H1 recovery (3/4 vs 4/4 for a backtracking baseline, p = 0.25). Every number is listed with its source in `spark/html_experiments/recompute/NUMBERS.md`.

**1. Part-aware grounding, task "open the bottom drawer", state 33.** Original SPARK opens the top drawer; ours opens the bottom one.

![drawer](results/media/drawer_state33_baseline_vs_ours.gif)
![drawer final frames](results/media/s33_wrong_vs_correct_drawer.png)
![SAM3 masks](results/media/grounding_masks.png)

**2. Closed-loop push, t5 "push the cream cheese to the front of the stove", state 38.** Left: fixed-length push; right: stops when the observed cheese is in place.

![push](results/media/push_state38_baseline_vs_ours.gif)
![push keyframes](results/media/push_pair_keyframes.png)
![push top-down](results/media/push_topdown.png)

**3. VoxPoser: execution failure (H1, injected slip) and planning failure.** Same slip applied to both methods (recording from the first integration run, 128 px upscaled); an integration demonstration, not a statistical win.

![H1 slip](results/media/h1_slip_baseline_vs_ours.gif)
![H1 frames](results/media/h1_slip_sequence.png)

TakeLidOffSaucepan seed 1: the LLM writes `grasp the saucepan` instead of the lid; execution follows the program, so this is a planning error, not a recovery problem.

![lid](results/media/lid_planning_failure_seed1.gif)
![lid frames](results/media/lid_planning_failure_sequence.png)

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
| Dense avoidance maps for SPARK (VoxPoser-style voxel cost map + A*, `--avoidance`; how to run with GPT) | `spark/src/spark_bench/libero_pro/avoidance/`, `spark/docs/AVOIDANCE.md`, `spark/scripts/run_avoidance.sh`, `spark/slurm/avoidance_ab.sbatch`, probe and smoke test in `spark/html_experiments/avoidance_probe/` |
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

See [the placement evaluation guide](spark/docs/PLACEMENT_EVAL.md) for the baseline reproduction, static placement ablations and moving-bowl Slurm arrays.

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
