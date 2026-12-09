# Cluster reproduction of geometry-aware placement

This evaluation runs Hassan Khan's two changes at geometry-aware-placement commit `4d3fa91`. The prespecified tasks, flags, comparisons, and movement direction are in [Hassan's evaluation instructions](../../PLACEMENT_EVAL.md). The cluster launcher uses his script to produce each argument list. The local Qwen planner and SAM3 run on the allocated GPU. OpenAI API cost is $0.

| Phase | Conditions | Scored rollouts |
|---|---|---:|
| Static baseline | Strict SPARK and SPARK with push servo and IoU deduplication on ten tasks | 500 |
| Static placement | Geometric support-point estimate and the controlled variant on t2, t6, t9 | 150 |
| Bowl movement | Four policies, each with a stationary bowl and a 6 cm shift, on t2 and t6 | 400 |

The primary endpoint is final native LIBERO task success. The same 25 official reset IDs (25–49) are used for every policy on a task. Each trial generates its own plan. Seed matching does not guarantee matching gripper poses before the intervention. The denominator includes missed grasps, failed placements and trials that never reached the midpoint. Static and moving outcomes are reported separately. State 0 is reserved for the eight setup checks.

For static placement, compare each new method with the freshly run push-servo and deduplication baseline on its three target tasks. The separately published 141/250 is a historical reference. For dynamic placement, compare the cached and freshly rebuilt avoidance maps under the same assignment. All four policies use controlled placement. We also compare a frozen target with direct visual retargeting. The map arms both visually retarget the bowl. The bowl is a destination rather than an obstacle deliberately placed in the path.

The cluster adapter adds passive reset hashes, measurements of the bowl and tabletop at the checkpoint, support-estimate diagnostics, per-episode restart records, and first-state video capture. The policy has no access to those records. The historical runtime provides the complete upstream SPARK source plus pinned assets. Each job privately overlays the files under `spark/src`. Qwen uses revision `a6754efcde1ea362616353759f0c97507775a5a9` and SAM3 uses `3c879f39826c281e95690f02c7821c4de09afae7`. The model server accepts requests only on the worker's loopback address. [Source hashes](source.sha256) · [Cluster launcher](../../spark/slurm/cluster_placement.sbatch)

The recorded examples were selected in advance. The moving-bowl videos use state 25 of tasks 2 and 6, including the frozen, cached-map and refreshed-map runs. The static rack comparison uses state 25 of task 9. Evidence is shown regardless of success.

## Execution on the cluster

The three narrow-task baseline groups and all 22 placement and dynamic groups ran on RTX A5000 simulator workers with L40S GPUs serving the pinned Qwen model. The other 17 baseline groups ran Qwen and simulation together on RTX A6000 or L40S GPUs. A development rerun across the two configurations produced the same t2 reset, plan outcome, bowl shift, and camera correction, with a five-control difference in episode length.

Two planner allocations reached their time limit after workers had saved 1,008 official terminal results. The three unfinished groups resumed from their per-state checkpoints with the same simulator and model hardware. The remaining 42 trials used a new L40S allocation. A model health check brackets each new rollout, so an interrupted attempt is rerun before it can contribute a score. The [per-episode job record](audit/rollout-jobs.csv) identifies the simulator and planner allocations that produced each terminal outcome.

From the root of the evaluation checkout on UMIACS, these commands use the cached runtime at `../848x`. For a different installation, set `PLACEMENT_BASE_RUNTIME` to its root.

```bash
mkdir -p runs/placement
smoke=$(sbatch --parsable --time=00:20:00 --array=0-7%8 spark/slurm/cluster_placement.sbatch smoke)
sbatch --time=01:15:00 --dependency=afterok:"$smoke" --kill-on-invalid-dep=yes --array=0-41%12 spark/slurm/cluster_placement.sbatch official
for phase in baseline placement dynamic; do
  python3 spark/analysis/compare_placement.py results/placement_eval "$phase"
done
```
