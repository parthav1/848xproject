# OpenAI on SPARK and LIBERO-PRO

## What changed

The original proposal addressed whole-arm collision avoidance in clutter with VoxPoser on RLBench. The team also tested how VoxPoser responds to interrupted motion and moved objects. The main project now asks a narrower question on LIBERO-PRO. When a planner gives a robot the right high-level instruction, can better visual grounding and feedback during execution help it finish the task?

The modified SPARK keeps overlapping object parts when their masks are distinct, which helps the arm select a drawer handle. On push tasks it observes the object's position during motion and stops when the object reaches the region specified relative to the destination. The planner selects skills and targets. SAM3, the motion controller and the simulator execute them. The existing benchmark covers ten Goal tasks on official states 25–49. With local Qwen3.8-27B, the VoxPoser port solved 26/250, original SPARK solved 116/250, and modified SPARK solved 141/250. Gains were concentrated in three tasks. [Per-task counts](../../results/heldout_per_task.csv) · [Experiment details](FINAL_REPORT.md)

## Frontier pilot

GPT-6.2 Sol can supply the text and vision decisions through the same SPARK model interface. Each controller independently queries the model using the benchmark prompts, detected object labels and, where requested, camera images. The plan must come from the selected model. The policy cannot read the simulator's success predicate during execution. LIBERO scores the final state once.

The paired pilot uses the instruction “push the cream cheese to the front of the stove” on Goal task 5, official development state 0. Both controllers start from that state. The modified controller enables `--iou-dedupe --push-servo`. This is a check of model integration and robot execution on one state. An estimate of GPT's success rate or its advantage over Qwen would require both models on multiple matched states.

| Controller with GPT-6.2 Sol | LIBERO final score | Control steps | API cost |
|---|---|---:|---:|
| Original SPARK | Failed | 381 | $0.0437965 |
| Modified SPARK | Succeeded | 411 | $0.0437865 |

GPT selected the same skill (`push_object`) and destination (stove) in both episodes. It called the source “cream cheese carton” in the original run and “blue dairy box” in the modified run. The original controller marked its push complete, but the cheese ended outside the goal. The modified controller left it inside. Grounding and execution both varied, so this pair cannot attribute the difference to the push controller alone. [Side-by-side video](../../results/frontier_pilot/comparison.mp4) · [Last recorded frames](../../results/frontier_pilot/last-recorded-frames.png) · [Paired results](../../results/frontier_pilot/paired-summary.json)

LIBERO defines “in front of the stove” as an invisible 8 × 8 cm square on the tabletop. Its center is about 35 cm from the stove's center in this scene. At a valid height, the carton's body reference point must lie inside that square. In table coordinates the square spans x = −9 to −1 cm and y = 17 to 25 cm. Original SPARK ended at (−9.75, 11.87) cm, about 5.2 cm outside the nearest corner. Modified SPARK ended at (−3.41, 18.14) cm, about 1.1 cm inside the nearest edge. Placing the carton at each saved position in the official scene and rechecking the predicate reproduced both scores. [Scoring square on the final frames](../../results/frontier_pilot/push-goal-explained.png) · [Goal region details](../html_experiments/push_figures/NOTES.md)

A separate planner check used a camera image and real SAM3 detections from task 0, development state 0. GPT chose `open_drawer` on the lowest of the three detected handles (heights 0.954, 1.023 and 1.095 m). Its plan passed the SPARK action and label checks. This check ended before robot motion and cost $0.042216. [Image and measured keypoints](../tests/fixtures/planner/drawer-state0/iou.json) · [Model plan](../../results/frontier_pilot/drawer_state0_plan.json)

The first two push episodes cost $0.087583. Including the drawer check, this initial test used **$0.129799 over five responses**. Earlier VoxPoser runs accounted for $0.4757013. The cumulative project ledger at that point was **$0.6055003**. Costs are calculated from the API's token receipts and the model's rates. [Push receipts](../../results/frontier_pilot/run-api-receipts.json) · [Initial cost breakdown](../../results/frontier_pilot/paired-summary.json)

The prepared checkout uses SPARK commit `7940daa`, the pinned SAM3 checkpoint and the official Goal task/state files. Both pilot arms ran with MuJoCo 3.4.0, robosuite 1.4.1, Torch 2.10.0 and TorchVision 0.25.0. The historical benchmark pins Torch 2.9.1 and TorchVision 0.24.1.

## Does GPT improve task success?

We selected official push state 25, the first state in the historical evaluation block, and ran GPT using each of the two historical controller configurations. The Qwen outcomes were already available when we chose this check. Both models received the same task and official starting state under the Strict protocol.

| Model | Original SPARK | Modified SPARK |
|---|---|---|
| Qwen3.8-27B (historical run) | Failed | Succeeded |
| GPT-6.2 Sol (job 8725180) | Failed | Succeeded |

Both models also failed on state 0 with original SPARK. The state-0 data for historical Qwen predate the final closed-loop push controller. Only state 25 provides all four comparisons here. The full Qwen push benchmark spanned 25 states, with 1/25 successes for original SPARK and 17/25 for modified SPARK. Measuring a between-model difference across the task suite would require more matched states and tasks. [GPT scores and cost receipts](../../results/frontier_pilot/matched-state25.json) · [Qwen state-by-state outcomes](../html_experiments/push_figures/NOTES.md)

In the earlier VoxPoser/RLBench experiment, Qwen2.5-Coder-14B finished 6/20 trials successfully and GPT-6.2 Sol finished 2/20 on the same tasks, instructions, variations and seeds. All successes were on PushButton. Both scored 0/10 on TakeLidOffSaucepan. Those counts include execution errors and timeouts as failures. The frameworks and Qwen models differ between experiments. [Earlier results by task](../../results/frontier_pilot/matched-state25.json)

The state-25 comparison added **$0.0883865**. Total SPARK API cost after both states and the drawer check was **$0.2181855** under the $0.25 pilot cap. Total recorded project spend reached **$0.6938868** with no outstanding reservations. [Ledger snapshot](../../results/frontier_pilot/matched-state25.json)

## Reproduce

From the repository root on UMIACS, the prepared checkout is `.cache/spark-upstream`. The GPU runs SAM3 and MuJoCo. Model inference uses OpenAI. Submit one paired job and inspect the shared ledger with:

```bash
sbatch spark/slurm/frontier_pilot.sbatch 5 0
PYTHONPATH=spark/src python3 -m spark_bench.frontier_openai --costs
```

The launcher writes each controller's log, official `goal.json`, and simulator frames under `runs/frontier-JOBID-task5-state0/`. It uses the project's `.env` key or `OPENAI_API_KEY`. It requires an explicit frontier plan before continuing to the second controller.

For another installation, prepare the pinned SPARK checkout using the [existing setup](../../deployment/spark_scripts/setup.sh) and apply the original project patch. Then install the OpenAI overlay, using the project root as the current directory:

```bash
export SPARK_CHECKOUT=/path/to/prepared/sparkbot
cp spark/src/spark_core/llm.py "$SPARK_CHECKOUT/src/spark_core/"
cp spark/src/spark_bench/frontier_openai.py "$SPARK_CHECKOUT/src/spark_bench/"
export SPARK_FRONTIER_PROJECT="$PWD"
```

Only a fresh installation with no project ledger needs `PYTHONPATH=spark/src python3 -m spark_bench.frontier_openai --init-ledger`. The pilot uses the same ledger across jobs and assigns each request to its run and purpose. Before generating, it counts the input and reserves the maximum estimated cost, including the output limit. Completed calls are priced from the returned usage. An ambiguous network failure retains the reservation. The pilot cap is **$0.25 cumulative** across resubmissions. The existing project ledger cap is **$5**. Those limits apply to this adapter and ledger, independently of the account balance. [Model specification and pricing](https://developers.openai.com/api/docs/models/gpt-6.2-sol)
