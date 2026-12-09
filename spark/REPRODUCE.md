# Running SPARK

## Check the recorded scores

From the repository root, these commands read the saved simulator outcomes using Python 3. They require no GPU or API key. Placement uses the official LIBERO terminal predicate and the recorded reset hash for each state.

```bash
python3 spark/analysis/audit_placement.py results/placement_eval --require-complete
python3 spark/scripts/summarize_moving_destination.py --split confirm --require-complete
python3 spark/scripts/summarize_visual_skills.py --root results/score-improvement --require-complete
```

## Build the simulator checkout

The project contains changes to upstream SPARK. Apply the patch to its original revision, then copy the current source and cluster scripts. Run these commands from the root of this repository.

```bash
project="$PWD"
git clone https://github.com/CWRU-AISM/sparkbot.git ../spark-runtime
cd ../spark-runtime
git checkout 7940daab808584e2a74176f7a15c1f1acd48bdb1
git apply "$project/spark/spark_changes_vs_upstream.patch"
cp "$project/spark/pyproject.toml" pyproject.toml
cp -R "$project/spark/src/." src/
cp -R "$project/deployment/spark_scripts/." scripts/
bash scripts/setup.sh
export SPARK_CHECKOUT="$PWD"
cd "$project"
```

The setup script installs the simulator and the benchmark dependencies from the project's `pyproject.toml`, initializes the submodules, and fetches the LIBERO-PRO assets. For local inference, start `scripts/serve_planner.sh` in the runtime checkout. The local runs used Qwen3.8-27B-W4A16 at revision `a6754efcde1ea362616353759f0c97507775a5a9` and SAM3 at `3c879f39826c281e95690f02c7821c4de09afae7`. [Runtime scripts](../deployment/spark_scripts) and [LIBERO placement commands](../PLACEMENT_EVAL.md)

## Configure API runs

Both `frontier_pilot.sbatch` and `avoidance_ab.sbatch` use `$SPARK_CHECKOUT/scripts/env.sh` when you export the runtime path above. Jobs read `OPENAI_API_KEY` from the environment or the project's `.env`. All workers for a project share one SQLite ledger at `runs/frontier_costs.sqlite`.

For a new checkout of the ongoing UMIACS project, link its existing ledger before running either job. Run this once from the new project root.

```bash
mkdir -p runs
ln -s /fs/nexus-projects/Drone_VO/848x/runs/frontier_costs.sqlite runs/frontier_costs.sqlite
```

For a separate project starting its own budget, initialize its ledger once with `python3 spark/src/spark_bench/frontier_openai.py --init-ledger`. To inspect spending from either checkout, run `python3 spark/src/spark_bench/frontier_openai.py --costs`. Both commands work with Python's standard library and make zero API requests.

## Replay a frozen experiment on UMIACS

The frozen placement and moving-destination launchers source `.cache/spark-avoidance-env.sh` from the shared runtime below. It activates the cluster simulator environment. The same directory supplies the pinned base source at `.cache/spark-score-141/src` and the Qwen server at `.envs/score-qwen-server`. From a full Git clone, export the recorded files into a **new** run directory before submitting jobs. The exporter checks the original SHA-256 manifests for placement and moving-destination runs.

```bash
export PLACEMENT_BASE_RUNTIME=/fs/nexus-projects/Drone_VO/848x
export SPARK_MOVING_RUNTIME="$PLACEMENT_BASE_RUNTIME"

bash spark/scripts/prepare_replay.sh placement ../placement-repeat
cd ../placement-repeat
smoke=$(sbatch --parsable --time=00:20:00 --array=0-7%8 spark/slurm/cluster_placement.sbatch smoke)
sbatch --dependency=afterok:"$smoke" --time=01:15:00 --array=0-41%12 spark/slurm/cluster_placement.sbatch official
```

Use the same export command with one of the following experiment names. Run each submission from its newly created directory.

| Experiment | Frozen source | Submission |
|---|---|---|
| `placement` | `2bdc683` | The commands above run the static baselines, bowl and rack alignment, and the halfway bowl shift. |
| `moving` | `62c6761` | `sbatch --array=0-19%7 spark/slurm/moving_destination.sbatch --split confirm` |
| `motion-gate` | `62c6761` | `sbatch spark/slurm/moving_gate.sbatch` |
| `moving-qwen` | `62c6761` | `sbatch spark/slurm/moving_qwen_full.sbatch` |
| `visual-skills` | `d62bfe4` | Run the three submissions in the [skill scorecard](../results/score-improvement/README.md#recordings-and-reproduction). |

The `moving` and `motion-gate` submissions call OpenAI and record requests in the runtime's cost ledger. The `moving-qwen` export includes the 20 archived starting plans, so it can rerun the local replanner alone.

For `visual-skills` on UMIACS, put the new run directory next to the original `848x` checkout. Inside the new directory, run `ln -s "$PLACEMENT_BASE_RUNTIME/.cache" .cache` and `ln -s "$PLACEMENT_BASE_RUNTIME/.envs" .envs` to use the existing simulator, local server, and model weights.
