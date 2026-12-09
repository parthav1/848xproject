# VoxPoser on RLBench

We used the released VoxPoser RLBench demo to test code generation, target updates after a pause, and whole-arm collision checking. The model writes Python programs that call VoxPoser's planners. The simulator executes those programs and checks the task condition after the final action.

## Language models

Each model tried ten button presses and ten saucepan lids, on the same seeds and task variation. The two larger Qwen checkpoints were quantized to fit a 48 GB L40S. On the lid task, Qwen often lifted the lid and then released it. RLBench requires the robot to keep holding it. The GPT run had 18 execution or generation errors, including one lost simulator display. This pilot used two RLBench tasks. The VoxPoser paper evaluated a separate SAPIEN benchmark.

| Model | Reached the condition during a completed episode | Finished successfully |
|---|---:|---:|
| Qwen2.5-Coder-14B, BF16 | 15/20 | 6/20 |
| Qwen2.5-Coder-32B, AWQ | 15/20 | 6/20 |
| Qwen3-Coder-30B-A3B, FP8 | 6/20 | 0/20 |
| GPT-6.2 Sol | 2/20 | 2/20 |

All six final Qwen-14B successes and both GPT successes came from the button task. The GPT comparison cost $0.2962 for 149 responses. Across the RLBench experiments, the ledger recorded $0.4757 for 220 responses. A separate prompt check for 14B and 30B produced valid Python in all eleven cases and passed all seven map checks. [Qwen trials](reports/language-models/qwen-episodes.csv), [prompt checks](reports/language-models/prompt-checks.csv), [GPT trials and errors](reports/frontier/paired_trials.csv), [costs](reports/dec01/costs.json), [lid recording](reports/dynamic-media/lid-baseline.mp4)

## Button motion and clutter

We froze one generated program per model. After the fourth robot command, the simulator held the arm for half a second and moved the button sideways by 12 cm. Continuing the old motion failed on all six seeds for each model. Refreshing the camera-derived target map completed 4/6 trials with the Qwen program and 6/6 with the GPT program. With a stationary button, both policies scored 4/6 with Qwen and 6/6 with GPT. [48 trials](reports/dec01/button-trials.csv), [moving-button recording](reports/dynamic-media/moving-button.mp4)

On five layouts with four added obstacles, both stock VoxPoser and collision-aware PyRep pressed the button on 4/5 starts. Stock achieved 0/5 contact-free successes and PyRep achieved 1/5. With zero or two obstacles their contact-free counts were 4/5 and 5/5 respectively. When the button also moved in dense clutter, refreshing its target raised contact-free success from 0/5 to 2/5. Each cell used the same five eligible seeds. The sixth candidate had failed the layout check before scoring. [40 trials](reports/dec01/clutter-trials.csv), [layout selection](reports/dec01/clutter-geometry.json), [clutter recording](reports/dynamic-media/static-clutter.mp4)

In the stock rubbish-in-bin task, two tomatoes were already on the table. Freshly generated programs completed 3/3 trials with Qwen and 1/3 with GPT. [Six trials](reports/dec01/native-distractors.csv), [simulator recording](reports/dynamic-media/native-rubbish.mp4)

## Whole-arm planning

In a controlled reach, a sphere moved into an internal Panda link's path while the arm was paused. The original gripper path cleared the sphere by at least 16 cm. Resuming the saved path caused six link-5 collisions. Standard PyRep replanning reached without contact on 6/6 starts. A planner that scored candidate joint trajectories against VoxPoser's updated value map reached on 5/6 and stopped without contact on the sixth. All three finished every uninterrupted and pause-only control. We selected six feasible layouts before comparing policy outcomes. [Scene selection](../../results/dynamic-validated/protocol.json), [54 trials](reports/dynamic-media/trials.csv), [earlier scene checks](reports/dynamic-media/development-reaches.csv), [evaluation recording](reports/dynamic-media/seed-101/interruption.mp4)

We also ran a camera-guided approach to a waypoint 12 cm above the button. In four-obstacle layouts, stock VoxPoser, collision-aware PyRep, and the candidate planner each achieved two contact-free reaches in three attempts. On the third start, the first two reached with link contact and the candidate planner stopped. The whole-arm adapter handles translation-only reaches. A replayed button program selected the original controller, while a lid program used the candidate controller for one reach and still failed the final task condition. [27 approach trials](reports/dec01/native-approach.csv), [approach record](reports/integration/approach.json), [button replay](reports/integration/button.json), [lid replay](reports/integration/lid.json)

## Run on the cluster

Run these commands from this directory. The setup scripts fetch the pinned VoxPoser demo, PyRep, RLBench, and CoppeliaSim 4.1. The client and vLLM use separate environments. The server needs Python 3.11.

```bash
bash tools/setup_qwen.sh client
bash tools/setup_rlbench.sh
LLM_PYTHON=python3.11 bash tools/setup_qwen.sh server
sbatch slurm/rlbench_baseline.sbatch
```

The first group generates fresh programs. The remaining commands include replays with the saved button programs. The whole-arm reach uses the simulator directly.

```bash
sbatch slurm/button_recovery.sbatch experiments/button/qwen14b.json
sbatch slurm/button_recovery.sbatch experiments/button/frontier.json
ref=$(sbatch --parsable slurm/clutter_reference.sbatch)
sbatch --dependency="afterok:$ref" slurm/rlbench_clutter.sbatch "runs/clutter-reference-$ref"
sbatch --dependency="afterok:$ref" slurm/static_approach.sbatch "runs/clutter-reference-$ref"
sbatch slurm/dynamic_reach.sbatch
```

For a fresh paid comparison, export `OPENAI_API_KEY` before submitting `sbatch slurm/frontier_rlbench.sbatch`. The launcher uses the local usage ledger and enforces its $5 cap across jobs. [Model settings](reports/language-models/qwen-settings.json), [frontier receipts](reports/frontier/api_calls.json)
