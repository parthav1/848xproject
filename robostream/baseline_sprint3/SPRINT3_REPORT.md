# Sprint 3 — RoboStream Baseline Reproduction & Code Audit

## 1. Environment & Installation
- **Repository**: `https://github.com/yu2hi13/RoboStream`
- **Directory**: `/fs/gamma-projects/FFD3D/Junhui/robostream_research`
- **Upstream Commit**: `a0890d594074d5b14bb0ce2862f31aa611514572`
- **Conda Env**: `/fs/gamma-projects/FFD3D/Junhui/miniconda3/envs/robostream` (Python 3.10, PyTorch 2.6.0+cu124, PyRep 4.1.0.3 @ `8f420be8`, CoppeliaSim 4.1.0 at `/fs/gamma-projects/FFD3D/Junhui/CoppeliaSim`, `trimesh` added)
- **VLM**: Local `Qwen/Qwen3-VL-8B-Instruct` (`--vlm-backend qwen --vlm-model Qwen/Qwen3-VL-8B-Instruct`, `HF_HOME=/fs/gamma-projects/FFD3D/Junhui/.cache/huggingface`)
- **Launch Command**:
  ```bash
  xvfb-run -a -s '-screen 0 1280x1024x24' ./run_rlbench_generic.sh \
    --mode control_record --conda-env robostream \
    --config configs/rlbench/long_horizon/<task>.json \
    --vlm-backend qwen --vlm-model Qwen/Qwen3-VL-8B-Instruct \
    --set ROBOSTREAM_RANDOM_SEED=<seed> --run-id <id> --run-dir <dir>
  ```

## 2. Baseline Episode Results (8 Episodes, GT Perception)

| Task | Seed | Max Reward | Max Frame | VLM Calls | Video | First Key Error / Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `stack_three_colors` | 1 | **1.0** | 31 | 5 | `runs/smoke_stack_s1/video.mp4` | None (Success) |
| `stack_three_colors` | 2 | **1.0** | 31 | 3 | `runs/baseline_8663784/stack_three_colors_s2/video.mp4` | `[Frame 31] Replan requested: step_1_failed` (Success) |
| `cover_bottom_block_with_box` | 1 | 0.0 | 32 | 9 | `runs/baseline_8663784/cover_bottom_block_with_box_s1/video.mp4` | `[Frame 14] Replan requested: step_1_failed` |
| `cover_bottom_block_with_box` | 2 | 0.0 | 32 | 9 | `runs/baseline_8663784/cover_bottom_block_with_box_s2/video.mp4` | `[Frame 14] Replan requested: step_1_failed` |
| `cover_top_block_with_box` | 1 | 0.0 | 42 | 8 | None | `[Frame 14] Replan requested: step_1_failed` |
| `cover_top_block_with_box` | 2 | 0.0 | 76 | 9 | `runs/baseline_8663784/cover_top_block_with_box_s2/video.mp4` | `[Frame 14] Replan requested: step_1_failed` |
| `place_blocks_in_two_containers_hard` | 1 | 0.0 | 29 | 6 | `runs/baseline_8663784/place_blocks_in_two_containers_hard_s1/video.mp4` | `[Frame 14] Replan requested: step_1_failed` |
| `place_blocks_in_two_containers_hard` | 2 | Running | - | - | - | Job `8663979_6` still running at report time |

- **VLM / Scene Graph / Memory Logs**: Saved per episode under `<run_dir>/vlm/` and `<run_dir>/run.log`.

## 3. Targeted Code Audit

1. **当前对象状态与历史状态数据结构**：
   - 对象状态为 `Dict`：包含 `id`、`label`、`centroid` (3D `np.ndarray`)、`size` (`[dx, dy, dz]`)、`shape` (`x/y/z` 统计)、`bbox`、`mask`。
   - 历史状态在 `STCMMemory`（`RoboStream/robostream/planning/memory.py`）中以 `self.history: List[List[Dict]]`（逐帧对象列表）和 `self.event_log: List[Dict]`（`INIT`, `MOVE`, `DISAPPEAR`, `APPEAR` 事件）保存；`serialize_scene_graph`（`planning/scene_graph.py`）通过 `stf_token`（`planning/stf_token.py`）记录 `temporal: [frame_idx, frame_idx]` 与 `object_sequences`。
2. **跨帧对象身份保持**：
   - `Sparse4DSGBuilder`（`perception/perception.py`）通过 `match_threshold=0.40` 的 3D 质心/几何匹配分配并维持 `obj['id']`；`STCMMemory.update` 直接以 `obj['id']` 追踪 `MOVE` / `DISAPPEAR` / `APPEAR`。
3. **目标被遮挡时 CSTG 的处理**：
   - 当 `obj_id` 在当前帧消失时，`STCMMemory.update`（`memory.py:342-363`）记录 `DISAPPEAR` 事件并附带最近邻物体上下文（`Last seen near ...`），但**不保留被遮挡物体的持续状态或位置估计**。
4. **是否保存多个可能状态或显式不确定性**：
   - **否**。`stf_token` 与 `STCMMemory` 仅保存单点确定性 `centroid` 与 `size`，无多峰假设、协方差或显式不确定性字段。
5. **GT Perception 是否泄露不可见物体真实位置**：
   - **是**。`simulation/rlbench/rlbench/tasks/robostream_perception.py:730` 直接调用 `block.get_position()` 读取仿真器真值并覆盖 `aligned["centroid"]`，即使物体被遮挡也会泄露真实位置。
6. **如何判断动作成功或失败**：
   - `STCMMemory.check_step_completion`（`memory.py:392`）结合当前空间关系与 `event_log` 判断子目标是否完成；失败时触发 `Replan requested: step_k_failed`。
7. **VLM 如何利用 CSTG 选择下一步动作**：
   - `VLMPlanner`（`planning/planner.py`）调用 `serialize_scene_graph` 生成结构化 JSON 场景图（含 `stf_token` 与 `compute_spatial_edges`），结合带框标注图像与 `<OBJECT_IMAGE_id>` 裁剪图输入 `prompt_builder.py`，由 VLM 输出下一步高层动作 JSON。
8. **高层动作是否可转换为通用 `ee_pose` / `waypoint` 接口**：
   - **是**。`execution/runner/control.py` 与 `execution/grasp_planner.py` 将高层 `pick` / `place` 动作解析为目标 3D 抓取/放置位姿，并通过 IK（`ROBOSTREAM_ARM_MODE=ik`）转换为末端执行器 waypoint 序列执行。

## 4. Additional Requirement — Lightweight Training Interfaces

- **Object-level & Scene-graph Feature Dimensions**:
  - 几何特征：`centroid` (3D), `size` (3D), `bbox` (4D), `shape` (axis stats)；边特征：`distance` (1D), `direction` (3D), `relative_position` (3D)。
  - 视觉特征：`object_vision_tokens` 为 `<OBJECT_IMAGE_id>` 裁剪图（`planner.py:396-405`），经 Qwen3-VL 视觉编码器可提取对应 vision embeddings。
- **Historical Observation/Action Trajectories**:
  - `STCMMemory.history` 与 `event_log` 完整记录每帧对象列表与动作/事件序列；`run_dir` 保存 `video.mp4`、`vlm/` 输入输出及 `run.log`。
- **Ground-Truth Object States for Offline Supervision**:
  - RLBench 仿真器在每步可通过 `block.get_position()`（见 `robostream_perception.py:730`）直接获取所有物体的 3D 真值位姿，可用于离线监督训练。
- **Intermediate Feature Caching**:
  - 可行。每个 episode 的 `<run_dir>/vlm/` 已保存每步输入图像与 prompt，GT perception 下的几何/空间边特征也可直接序列化缓存，无需在训练时重复运行 CoppeliaSim。
- **Insertion Points for a Learnable Belief-State Estimator**:
  - **推荐接入点 1**：`STCMMemory.update(frame_idx, current_objects)`（`memory.py:301`）之后、`serialize_scene_graph`（`scene_graph.py:67`）之前，将单点 `centroid` 扩展为带分布/不确定性的 belief state（即使物体 `DISAPPEAR` 仍保留并更新其 belief）。
  - **推荐接入点 2**：`robostream_perception.py` 中 GT 对齐与遮挡掩码之间，用于在非 GT / 部分可观测条件下替代 `block.get_position()` 泄露。
