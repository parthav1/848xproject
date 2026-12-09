# Geometry-aware placement and halfway bowl movement

All 1,050 assignments produced a simulator terminal record. Each arm used its assigned task IDs and official states 25–49. Every episode's starting state matched the corresponding LIBERO-PRO dataset array byte for byte. [Protocol](PROTOCOL.md) · [Reset hashes](official-resets.json) · [Episode table](audit/episodes.csv)

## Static placement

Fresh Strict SPARK scored **118/250** and the fresh push-servo plus IoU-deduplication baseline scored **139/250**. The published counts for the same benchmark were 116/250 and 141/250. [Historical per-task scores](../heldout_per_task.csv)

| Task | Strict SPARK | Push servo + dedupe | Geometry | Geometry + controlled descent |
|---|---:|---:|---:|---:|
| t2 · Bottle in bowl | 2/25 | 2/25 | 22/25 | 22/25 |
| t6 · Bottle in bowl | 3/25 | 2/25 | 22/25 | 22/25 |
| t9 · Cheese on rack | 2/25 | 2/25 | 12/25 | 12/25 |
| All three | 7/75 | 6/75 | 56/75 | 56/75 |

The controller fits the bowl rim and estimates its interior support height from RGB-D. For the rack, it selects a point on the lower visible slats. The destination label chooses the rule. Across matched starts, alignment gained **50** placements and lost **0** relative to the fresh baseline. Among the 60 starts with byte-identical initial plans, the baseline succeeded 5 times and alignment succeeded 46 times. Adding controlled descent gained 1 and lost 1 relative to alignment alone. [Paired outcomes](audit/paired.csv) · [Static bowl recordings selected after scoring](media/static-bowl-examples.md)

For comparison with the historical 250-trial number, combining the **56/75** measured geometry successes with the **133/175** measured baseline successes on the other seven tasks gives **189/250**. This is a composite across runs. The geometry policy itself was evaluated on the three target tasks.

The software can fall back when the masked point cloud does not support a geometry estimate. Geometry was actually used in **75/75** geometry-only episodes and **75/75** controlled episodes. A controlled descent was recorded in **55/75** controlled episodes.

## Dynamic bowl

At the halfway transport checkpoint the evaluator requested a +6 cm world-Y bowl shift or a zero-distance control. The two task IDs encode identical bottle-in-bowl scene files and different official initial states. The methods see calibrated cameras. All failures that occurred before the checkpoint count in each denominator.

| Recovery | Stationary | Shift assigned | Shift actually applied | Visually retargeted after shift assignment | Midplace map fused after shift assignment |
|---|---:|---:|---:|---:|---:|
| Original waypoint, direct transit | 45/50 | 5/50 | 45 | 0 | 0 |
| Visual retarget, direct transit | 45/50 | 30/50 | 45 | 45 | 0 |
| Visual retarget, cached map | 41/50 | 30/50 | 46 | 46 | 0 |
| Visual retarget, refreshed map | 43/50 | 32/50 | 46 | 46 | 46 |

With direct transit, updating the destination from camera observations gained **25** paired successes and lost **0** on moved-bowl assignments. [Preselected moving-bowl video](media/moving-t6-s25/comparison.mp4)

On moved-bowl assignments, replacing the cached map with a fresh map gained **4** paired successes and lost **2**. Both arms recorded their initial plan on 50 matched starts; 40 had byte-identical plan text. The comparisons pair official starting states. Each arm ran the planner independently. The moved item serves as the destination; these runs do not test avoiding an independently moving obstacle. [Paired gains, losses and plan matches](audit/paired.csv)

The evaluator measured the requested displacement in **182** triggered moving episodes. At the instant of movement, the bowl's model origin was outside the table's XY bounds in **0/182** recorded geometry checks. At the final frame, its origin was outside the tabletop footprint or more than 2 cm below its checkpoint height in **40/182** checks. We use a relative drop because the bowl origin sits near the bottom of the mesh. These endpoint diagnostics cannot detect every transient collision. [Group and per-task diagnostics](audit/groups.csv)

The simulator moves the bowl instantaneously. Immediately afterward, MuJoCo recorded more than 5 mm of overlap with a non-table object in **10/46** applied shifts with the cached map and **10/46** with the refreshed map. Contact resolution can move the objects again during later controls. The reported success counts include these cases.

All language model requests used the pinned local Qwen server. OpenAI API spend was **$0**. [Presentation figure (PDF)](media/terminal-success.pdf) · [Preselected recordings](media/README.md)
