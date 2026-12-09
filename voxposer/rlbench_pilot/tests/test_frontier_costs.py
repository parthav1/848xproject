"""Regression tests for spending limits and cache token billing."""

import pytest

import frontier_llm as llm


def test_crash_reservation_blocks_new_requests(tmp_path):
    path = tmp_path / "ledger.sqlite"
    receipt = llm.reserve(path, llm.BUDGET, "smoke-test", "hash")
    with pytest.raises(RuntimeError, match="cap"):
        llm.reserve(path, 1, "other", "hash2")
    llm.settle(path, receipt, "metered", 700)
    llm.reserve(path, llm.BUDGET - 700, "other", "hash2")


def test_charge_counts_cache_read_and_write_separately():
    usage = {"input_tokens": 45, "input_tokens_details": {"cached_tokens": 15, "cache_write_tokens": 10},
             "output_tokens": 3}
    assert llm.usage_cost(usage) == 20 * 2000 + 15 * 100 + 10 * 2500 + 3 * 10000


def test_rotation_prompt_helper_points_gripper_z_axis_at_target(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import numpy as np
    from transforms3d.quaternions import quat2mat

    monkeypatch.syspath_prepend(str(llm.ROOT / "VoxPoser/src"))
    monkeypatch.chdir(tmp_path)
    from arguments import load_config
    from interfaces import setup_LMP
    from local_llm import qwen_config
    cfg = qwen_config(load_config(llm.ROOT / "VoxPoser/src/configs/rlbench_config.yaml"))
    env = SimpleNamespace(workspace_bounds_min=np.zeros(3), workspace_bounds_max=np.ones(3))
    lmps, _ = setup_LMP(env, cfg)
    rotation = lmps["get_rotation_map"]
    direction = np.array([1.0, 2.0, -3.0])
    quat = rotation._fixed_vars["vec2quat"](direction)
    np.testing.assert_allclose(quat2mat(quat)[:, 2], direction / np.linalg.norm(direction), atol=1e-6)
    assert "vec2quat" not in rotation._variable_vars
