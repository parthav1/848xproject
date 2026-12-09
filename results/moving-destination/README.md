# Can SPARK finish a placement after the destination moves?

At the start of each episode, GPT‑6.2 Sol generates a SPARK behavior tree from the instruction and camera detections. We reuse that plan and the initial detections across every recovery strategy. When the arm lifts to transport the object, we pause it for eight controls with the jaws closed. During the pause, the evaluation either leaves the destination in place or translates it 8–10 cm along a preassigned feasible direction. A task that fails to reach transport still counts.

## What happened in the 240 confirmation rollouts?

Each cell below covers the same 20 initial states, five per object pair. Twelve starts reached transport with a physically supported grasp and received the disturbance or matched pause in every method. Eight starts failed earlier, including all five bottle-to-plate confirmation starts. All 20 stay in each denominator. The initial state and plan matched across arms. Where the interruption occurred, the action sequence and physical configuration at the pause matched across all six strategies. [Episode table](confirm/episodes.csv) · [Pairing audit](confirm/case-audit.csv)

| Recovery after pause | Destination stationary | Destination moved |
|---|---:|---:|
| Resume the old waypoint | 8/20 | 2/20 |
| Native SPARK monitor | 6/20 | **8/20** |
| Camera tracker | 8/20 | 6/20 |
| GPT‑6.2 Sol waypoint update | 8/20 | 7/20 |
| GPT‑6.2 Astra waypoint update | 8/20 | 5/20 |
| Full GPT‑6.2 Sol behavior-tree replan | **9/20** | 7/20 |

**Refreshing the destination helped when it moved.** Against stale resume, the native monitor gained six shifted successes and lost none. The tracker gained five and lost one. Sol's local update gained five and lost none. All six of the tracker's shifted successes were also achieved by the native monitor. [Paired gains and losses](confirm/paired.csv) · [Presentation figure](media/terminal-success.png) · [PDF](media/terminal-success.pdf)

**The clearest transfer was cream cheese into the basket.** With the basket moved, continuing to the original waypoint succeeded in 1/5 starts. All five recovery methods succeeded in 5/5. On the mug-to-plate task, only two starts reached the interruption; the native monitor and full Sol each completed one. On cheese onto bowl, the native monitor and the Sol waypoint update each completed two of five. The study covers four pairs with the same assets and one abrupt translation. [Task breakdown](confirm/groups.csv) · [Preselected basket video](media/confirmation/libero_object-t1-s25/comparison.mp4) · [All preselected videos, successful and unsuccessful](media/confirmation/README.md)

**Locating the target and completing the placement are different outcomes.** Across the 12 applied translations, the median uncorrected waypoint error was 8.98 cm. After accounting for abstentions as zero correction, the median residual was 0.43 cm for the tracker, 0.47 cm for Sol, and 0.30 cm for Astra. Astra's smaller localization error did not yield the most terminal successes. These residuals measure the waypoint correction against the imposed displacement. The official task predicate measures the final manipulation. [Numeric results](confirm/groups.csv) · [Exploratory final object-distance analysis](confirm/posthoc-endpoint.csv)

**Local versus frontier full replanning.** We also ran 40 additional rollouts with the same saved initial Sol plans and the local Qwen3.8‑27B model generating the remaining behavior tree. Full Qwen scored **5/20 moved and 8/20 stationary**, versus **7/20 and 9/20** for full Sol. All reset IDs, label sets, interruption times and grasp classifications matched. In the separate GPU reruns, only 3 of the 12 reached starts had exactly matching pre-interruption actions and six-decimal poses. Measured pre-interruption height and recipient-position differences stayed below 0.1 mm. The small difference is descriptive. These supplemental rollouts incurred $0 in OpenAI charges. [Full replanner comparison](qwen-full/README.md) · [Paired results](qwen-full/paired.csv)

## Did a camera check improve the existing monitor on fresh starts?

We froze one rule for every object pair. Resume the saved waypoint if the camera confidently measures at most 1.5 cm of movement. Otherwise, enable SPARK's monitor. On 20 fresh starts, the gate and the existing monitor each completed **6/20** assignments with a moved destination and **7/20** with a pause alone. Continuing to the old waypoint completed **1/20** and **7/20**, respectively. The gate chose monitoring in all 13 cases where the destination physically moved. It matched the existing monitor's aggregate task success. [Follow-up report](motion-gate/README.md) · [All four preselected recordings](motion-gate/media/README.md)

Across development (24), the main comparison (240), the Qwen comparison (40), and the fresh-start follow-up (120), we scored **424 simulator rollouts**. These include repeated policies and conditions on the same starts. Metered OpenAI usage totaled **$3.858171 across 168 requests**, with no outstanding reservations. [Costs by model](frontier-costs.json) · [Per-request receipts](frontier-receipts.csv)

## Recovery strategies

| Strategy | What changes when the robot resumes |
|---|---|
| Resume | Continue to the original placement waypoint. |
| Native SPARK monitor | Enable SPARK’s built-in scene-difference and mid-motion retargeting with fresh detections. |
| Camera tracking | Match the visible destination region from the before image to the after image. Use calibrated depth to shift the remaining XY waypoint. Abstain on ambiguous matches. |
| Sol or Astra waypoint update | Show the model the same two camera views, mark a reference point on the first, and ask where it is now. Apply the same coordinate conversion and bounded shift as the tracker. |
| Full Sol replan | Detect the scene again and ask Sol to generate the remaining behavior tree with the current gripper state. Execute that tree from the interruption. |

The recovery code uses the same rule, camera and model prompt across objects. The evaluation uses simulator state to place the disturbance and measure its effect. The controller receives no movement vector or official goal-state indicator. The evaluation applies one horizontal translation during the pause; sustained motion, new object appearances and real hardware remain outside this test. Initial detection phrases come from the instruction and an image-conditioned model call. All arms inherit SPARK's existing manipulation primitives. We leave the earlier instruction-specific skills disabled. [Frozen protocol](protocol.md) · [Source fingerprints](frozen-source.sha256)

## Reproduce on the project cluster

The previous shared checkout supplies the MuJoCo/SAM3 environment, pinned assets and OpenAI cost ledger. Its code and prior results are preserved. The new checkout overlays the frozen source onto the same pinned SPARK installation. The scorer reads the official LIBERO terminal predicate after the last action. The simulation horizon is 2,000 controls. Paid calls across both frontier models share a $6 cap. The ledger records input, cached and output token use and any unresolved charge upper bounds.

From the root of the moving-destination checkout, the following commands run the development set and the separate confirmation set. Finished episodes resume from disk.

```bash
mkdir -p runs/moving-destination
sbatch --array=0-1 spark/slurm/moving_destination.sbatch --split dev
sbatch --array=0-19%7 spark/slurm/moving_destination.sbatch --split confirm

# After the jobs finish
python3 spark/scripts/summarize_moving_destination.py --split confirm --require-complete
python3 spark/scripts/moving_frontier_costs.py --ledger ../848x/runs/frontier_costs.sqlite --output results/moving-destination
../848x/.cache/spark-simenv/bin/python spark/scripts/plot_moving_destination.py
```
