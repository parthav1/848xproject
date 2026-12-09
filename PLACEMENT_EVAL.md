# Static placement and moving destinations

The cluster evaluation, per-episode scores, and videos are available in the [results report](results/placement_eval/README.md). To check the recorded outcomes without a GPU, run `python3 spark/analysis/audit_placement.py results/placement_eval --require-complete` from the repository root. Use a separate output directory for a new experiment.

Use the prepared upstream SPARK runtime with LIBERO-PRO, SAM3 weights and the project overlay. Follow the root README's reproduction setup, then copy the **current** `spark/src/` over the runtime's `src/`. The archived patch alone predates these changes. Use the existing `scripts/env.sh` and `scripts/serve_planner.sh` inside that runtime. For the original baseline comparison, use the pinned Qwen planner and the same software and asset revisions as the reported runs.

From this repository on the cluster, set `SPARK_RUNTIME` to the absolute path of that checkout. Supply the Slurm account and partition for your cluster if they are required. By default, each array job starts its own local planner. To share a compatible planner endpoint, export `OPENAI_BASE_URL` and `SPARK_LLM_MODEL` before submission.

```bash
export SPARK_RUNTIME=/absolute/path/to/prepared/spark
export OUT_ROOT="$PWD/results/placement_eval"
sbatch --array=0-19%4 spark/slurm/placement_eval.sbatch baseline
sbatch --array=0-5%4 spark/slurm/placement_eval.sbatch placement
sbatch --array=0-15%4 spark/slurm/placement_eval.sbatch dynamic
```

| Phase | Comparisons |
|---|---|
| Baseline | Strict SPARK and the push-servo + IoU-dedupe policy across all ten Goal tasks. The published reference counts are 116/250 and 141/250. |
| Placement | Geometry and controlled descent on t2, t6 and t9. Compare with the same tasks under the baseline `ours` arm. |
| Dynamic | Controlled placement on t2 and t6, with matched static and moving trials for frozen direct transit, visual retargeting with direct transit, visual retargeting with the cached avoidance map, and visual retargeting with an updated map. |

Each arm defaults to official states 25–49. To smoke-test on one development state, set `OFF=0 N=1` and a **different** `OUT_ROOT`. For example, use baseline index `12`, placement indices `0,3`, and dynamic indices `2,6,10,14` to exercise task 2. Use an independent output root when changing the state range, movement distance or model.

At the halfway transport waypoint, the simulator shifts the free bowl by +6 cm along world Y (`MOVE_CM` sets the signed displacement). The static controls call the same checkpoint with a 0 cm shift. The simulator shift occurs once per trial, even if SPARK retries. If a trial never reaches the waypoint, its shift never fires and the trial still counts. Check the logged before/after bowl positions and terminal state during the smoke run to verify the scripted destination stays on the work surface.

Retargeting uses only the before/after agentview observations. The cached map uses the original fusion. The refreshed map uses synchronized post-movement agentview depth and masks because the original wrist frame is stale. Replanning runs for the second half of the transport. The bowl itself remains the destination, so this experiment measures avoidance during a retargeted move. A separate moving-obstacle test would be needed to deliberately block the old route.

After the jobs finish:

```bash
for phase in baseline placement dynamic; do
  python3 spark/analysis/compare_placement.py "$OUT_ROOT" "$phase"
done
```

The comparison reports paired success gains and losses. The dynamic summary also counts checkpoint activations, visual retargets and successful map rebuilds. These are stress-test results, separate from the official static 250-episode benchmark.
