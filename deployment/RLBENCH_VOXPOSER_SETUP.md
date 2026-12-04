# RLBench setup

- `RLBench/`: clone of https://github.com/stepjam/RLBench (commit 02720bb, 2025-01-25), installed editable.
- `CoppeliaSim/`: CoppeliaSim Edu 4.1.0 (Ubuntu 20.04 build), the version the RLBench README requires.
- `pixi.toml`: Python 3.10 environment. Activation sets `COPPELIASIM_ROOT`, `LD_LIBRARY_PATH` and
  `QT_QPA_PLATFORM_PLUGIN_PATH` as in the RLBench README.
  Installed with `pixi run pip install -e "./RLBench[gym]"`: rlbench 1.2.0, pyrep 4.1.0.3 (from git),
  gymnasium 1.0.0a2. The `gym` extra is needed because `rlbench/__init__.py` imports gymnasium.
- `scripts/smoke_test.py`: the README's ReachTarget example, headless, saves `scripts/smoke_test_front_rgb.png`.

## Usage

There is no sudo on the cluster, so instead of the README's `nvidia-xconfig` / `X :99` setup, run under Xvfb
(software rendering) with `headless=True`:

```bash
cd /fs/gamma-projects/FFD3D/Junhui
~/.pixi/bin/pixi run xvfb-run -a -s "-screen 0 1280x1024x24" python scripts/smoke_test.py
```

`pixi shell` gives an activated shell with the CoppeliaSim variables set.

Some CoppeliaSim plugins (BlueZero, Image, ROS2) miss system libraries on RHEL 9 and fail to load; RLBench does
not use them.

# VoxPoser demo on RLBench

- `VoxPoser/`: clone of https://github.com/huangwl18/VoxPoser (commit e3a4c9e, 2025-02-19). Uses RLBench's own object
  masks (no OWL-ViT/SAM/XMem perception), as in the official repo.
- LLM: Qwen3-Coder-30B-A3B-Instruct (HF revision b2cff646), weights in nexusgamma00:/scratch1/YOUR_USERNAME/models, served by
  vLLM 0.33.0 (`vllm/`, its own pixi env) with bf16, tensor parallel 2, max-model-len 32768.
- VoxPoser deps added to the RLBench env: openai==0.28.1 (the code uses the pre-1.0 API), open3d, plotly, transforms3d,
  pygments.
- Changes to VoxPoser: `envs/rlbench_env.py` creates the env with `headless=True`; `LMP.py` routes `Qwen3-Coder` models
  to the chat path (as gpt-4). New `src/run_demo.py` = playground.ipynb as a script (one task per run, instruction
  drawn with seed 0, model overridden the way the notebook's comment shows); success = RLBench reward 1.0 after
  execution, saved to `src/results/<task>.json`.
- `VoxPoser/run_demo.sbatch`: 2 A6000; copies the weights to the node's /scratch0, starts vLLM, runs the 9 tasks with
  object names in `envs/task_object_names.json`. Logs in `VoxPoser/logs/`, value-map visualizations in
  `src/visualizations/`.
