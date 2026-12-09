# Camera-guided SPARK on LIBERO-PRO Goal

**SPARK with camera-guided skills scored 229/250 (91.6%), up from 141/250 (56.4%).** We reran all 250 official episodes. Four instruction-specific RGB-D controllers solved **116 of 125** episodes across five task IDs. Our previous SPARK policy solved **29 of 125** on the same tasks and initial states. The largest gain on a single task was putting the wine bottle in the bowl, from 3 to 25 successes. [Episode audit](audit/summary.json) · [Per-task scores and their sources](per-task.csv)

| Official task | Previous SPARK | Camera-guided SPARK | Newly sampled layouts |
|---|---:|---:|---:|
| 2 · Put the wine bottle in the bowl | 3/25 | 25/25 | 5/5 |
| 4 · Put the plate on top of the drawer | 12/25 | 20/25 | 5/5 |
| 6 · Put the wine bottle in the bowl | 5/25 | 24/25 | 5/5 |
| 7 · Turn off the stove | 7/25 | 25/25 | 5/5 |
| 9 · Put the cream cheese on the rack | 2/25 | 22/25 | 4/5 |
| **Total** | **29/125** | **116/125** | **24/25** |

## Where 141 comes from

The project previously scored three policies on ten LIBERO-PRO Goal tasks, 25 official initial states per task. The VoxPoser port scored 26/250, stock SPARK scored 116/250, and SPARK with a closed-loop push and duplicate detection filtering scored **141/250 (56.4%)**. The new controllers extend the third policy. The separate GPT avoidance experiment measures a different change. [Original per-task counts](../heldout_per_task.csv) · [Original scoring audit](../../spark/html_experiments/recompute/NUMBERS.md)

The five tasks using the new skills gained **87 successes**. On the other five, the original Qwen and SAM3 pipeline scored **113/125**, up one from its archived 112/125. The extra success came on bottle-on-plate. All 250 trials contributing to the **229/250** total were freshly run. The earlier **228/250** estimate used the archived counts for those five tasks. The standard SPARK runner and the independent scoring script agreed on all 125 skill outcomes. [Current scorecard](SCORE.md) · [Machine-readable results](summary.json)

## What the robot does differently

- **Bottle in bowl.** It locates the bottle neck in the RGB-D image, fits a circle to the bowl rim, then grasps the bottle and lowers it into the opening before releasing.
- **Plate on drawer.** It grasps the colored rim, checks the camera for a lifted plate, and adjusts for the offset between the gripper and plate center before releasing it on the drawer. Four of the five official failures had no observed lift. [Actual start, lift and final frames, state 25](plate-state25.png)
- **Stove.** It finds the raised fin on the stove knob, grips it, applies a short wrist turn and withdraws. The simulated knob starts at zero on all official states. A small negative angle satisfies the OFF predicate. An idle controller scored 0/12 in development. [Stove controls and measurements](stove/README.md)
- **Carton on rack.** It locates the blue carton, estimates the upper support plane from the wooden slats and places the carton near the center. Three official attempts failed.

## How to interpret the scores

We selected tasks after inspecting the archived breakdown. We developed the controllers on earlier state IDs and froze their code before scoring all original states 25–49 once per task in the final run. These are previously reported benchmark states. The robot uses calibrated cameras and proprioception. The evaluator reads the LIBERO task predicate after release and settling, within the original 2,000-control horizon. On bottle-on-plate state 39, the original Qwen policy reached the horizon and the standard evaluator counted a success because the final state satisfied its predicate. [Native Qwen episode records](native-qwen/task8/goal.json)

The measured benefit comes from hand-designed skills for these instructions, colors and objects. The benchmark includes two task IDs with the same bottle instruction.

We checked how far other portable objects moved between the start and end of each skill episode. Across 350 object–episode pairs, the largest horizontal displacement was 1.13 cm. This endpoint measure can miss tipping in place and temporary collisions. [Per-object measurements and exclusions](audit/displacement/README.md)

An additional native run used five new layouts sampled with seeds 3100–3104. Each task shared the same five layouts. The frozen skills passed 24/25 attempts. The cheese-on-rack episode at seed 3102 failed. These runs test changed object placements with familiar assets. The new skills use zero language-model calls. OpenAI API cost for this experiment was **$0**. [Randomized episodes](randomized/) · [Reset hashes, frozen controller source and repeatability audit](audit/)

The local rerun used MuJoCo 3.4.0, robosuite 1.4.1 and NumPy 2.3.5. The simulator environment used Python 3.12.15 and PyTorch 2.10.0+cu128. The project's earlier reproduction guide listed Python 3.12.16 and PyTorch 2.9.1+cu126. The benchmark data, Qwen weights and SAM3 revision are pinned. [Runtime and data fingerprints](native-qwen/runtime.json) The cluster run recorded 320 passing simulator and planner tests.

## Recordings and reproduction

We also reran the previous Qwen policy on the same first official state, 25, for two preselected tasks. For the bottle, the previous policy tipped the bowl and failed after 1,009 controls. The new skill left the bottle upright in the bowl and passed after 204. For the plate, both policies succeeded, taking 567 and 312 controls respectively. [Matched videos, terminal frames and reset hashes](matched-state25/README.md)

The four-panel video follows official state 25 for all four distinct instructions. Each panel ends on the actual scored frame. The bottle, plate and stove panels pass, and the rack panel fails. A separate development recording shows a successful rack placement. [Official four-panel video](official-state25.mp4) · [Development rack video](dev/rack/task9-state0.mp4)

From the project root with the documented SPARK runtime and model caches installed, the following commands launch the scored evaluations. Use fresh output directories for replication. The first command checks frozen source fingerprints against the final manifest and saves per-state scores and camera frames. The second uses the normal SPARK entry point on CPU. The third runs the original local Qwen and SAM3 pipeline on the five remaining tasks.

```bash
mkdir -p runs/visual-skill-logs results/score-replication/provenance
cp results/score-improvement/provenance/final-skills.tsv results/score-replication/provenance/
sbatch --array=0-24 spark/slurm/visual_skill_eval.sbatch --manifest \
  results/score-improvement/provenance/final-skills.tsv results/score-replication/eval-final
sbatch --array=2,4,6,7,9 spark/slurm/visual_skill_eval.sbatch --native-suite results/score-replication/native-skills
SPARK_SCORE_OUTPUT_DIR=results/score-replication/native-qwen sbatch spark/slurm/score_native_qwen.sbatch

# After the three job arrays finish
python3 spark/scripts/summarize_visual_skills.py --root results/score-replication --require-complete
```

The Qwen launcher resumes from its selected results directory, validates completed tasks and refuses a duplicate worker. To enable the skills in an ordinary SPARK invocation, add `--visual-skills bowl plate_drawer stove rack`. Unmatched instructions use the configured planner. [Native evaluator integration](../../spark/src/spark_bench/libero_pro/visual_skills.py) · [Frozen source](audit/final-skills-source.tar.gz) · [Results for each scored episode](fresh-episodes.csv)
