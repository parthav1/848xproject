# Should SPARK check whether the destination moved before enabling its monitor?

The camera-gated policy and the existing SPARK monitor each completed **13/40** assignments. Resuming the previous waypoint completed **8/40**. We ran all **120 physical simulator episodes** with four object pairs, five official starting states per pair, and two conditions per start. These states (30–34) were reserved for this follow-up. The preceding states 25–29 motivated the question. We froze the rule and evaluation protocol before submitting the new jobs. [Prospective protocol](protocol.md) · [Frozen sources](frozen-source.sha256)

| Policy | Pause only | Destination shift assigned | Combined |
|---|---:|---:|---:|
| Resume the existing waypoint | 7/20 | 1/20 | 8/40 |
| Always enable the existing SPARK monitor | 7/20 | 6/20 | 13/40 |
| Camera gate | 7/20 | 6/20 | 13/40 |

Across matched assignments the gate gained six successes and lost one relative to stale resume. Relative to always enabling the native monitor it gained one and lost one. This follow-up reproduces a benefit for monitoring a moved destination. The added gate produced the same overall score as the existing monitor. [Presentation figure](media/terminal-success.png) · [Vector PDF](media/terminal-success.pdf) · [Scores and paired gains](primary.json)

## What the gate saw

During a closed-gripper pause, the robot compared two camera views of the same destination. A confident movement estimate of at most 1.5 cm permitted the original waypoint to resume. A larger estimate or an uncertain match enabled the existing SPARK monitor. The threshold came from SPARK's existing scene-change setting. The policy uses the same rule for every instruction and has no access to the simulator's intervention vector or object poses.

Fourteen of the 20 starts reached the interruption in each condition, and 13 showed both fingertip contact and a source lift of at least 2 cm. In the shift condition the destination physically moved in 13 of the 14 reached cases. The preassigned path was obstructed on one case, so the evaluator applied the same pause without shifting the recipient. Six additional starts never reached the interruption. The primary denominator retains all 20.

The gate selected the monitor in all **13 physically moved** cases. Five selections followed a tracker abstention. It resumed the existing waypoint in all **15 physically stationary** interruptions, including the obstructed shift assignment. Across these 28 reached runs, its terminal success agreed with the separately executed control it selected on every case. A correct motion decision alone does not guarantee a successful grasp or placement. [All episodes](confirm/episodes.csv) · [Per-object-pair breakdown](confirm/groups.csv)

## Evidence and cost

The four preselected recordings show state 30 of each object pair. On cheese into the basket, stale resume failed while both monitored policies succeeded. The other three recordings include failed placements and a case where execution stopped before reaching the interruption. Each panel ends on its actual scored frame. [All four comparisons](media/README.md)

All 20 reset digests matched the native LIBERO starting-state files. The six episodes from each start shared a planner response and matching reset, proposed displacement, and pre-interruption actions and rounded poses wherever the interrupt was reached. GPT-6.2 Sol generated the initial prompts and plan once for each start. The 40 metered requests cost **$0.9841625**. The three recovery methods made zero model calls. [Official reset hashes](official-reset-sha256.json) · [Pairing audit](confirm/case-audit.csv) · [Request ledger](frontier-receipts.csv)

From this checkout, the commands below submit the decision rule and regenerate the scorecard. The Slurm launcher validates both source manifests and resumes complete artifacts. Each new replication should use its own checkout and result directory.

```bash
sbatch spark/slurm/moving_gate.sbatch
python3 spark/scripts/summarize_stationary_gate.py --ledger ../848x/runs/frontier_costs.sqlite --require-complete
```
