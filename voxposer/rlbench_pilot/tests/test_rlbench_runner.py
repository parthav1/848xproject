import json
from unittest.mock import patch

import pytest

from local_llm import MODEL_14B, MODEL_32B_AWQ, MODEL_30B_FP8, cached_program, qwen_config, validate_gpu_memory
from tools.run_rlbench_suite import summarize


def test_failures_remain_in_task_success_denominator():
    result = summarize([
        {"status": "completed", "success": True},
        {"status": "completed", "success": False},
        {"status": "error", "success": False},
        {"status": "timeout", "success": False},
        {"status": "error", "success": True},
    ])
    assert result["successes"] == 1
    assert result["success_rate"] == 0.2
    assert result["observed_successes"] == 2
    assert result["errors"] == 2
    assert result["timeouts"] == 1


def test_14b_override_reaches_config_and_memory_guard(monkeypatch):
    monkeypatch.setenv("VOXPOSER_LLM_MODEL", MODEL_14B)
    cfg = qwen_config({"lmp_config": {"lmps": {"planner": {}}}})
    assert cfg["lmp_config"]["lmps"]["planner"]["model"] == MODEL_14B
    validate_gpu_memory(40 * 1024**3, MODEL_14B)
    with pytest.raises(RuntimeError):
        validate_gpu_memory(24 * 1024**3, MODEL_14B)


def test_invalid_llm_response_is_logged_for_episode_diagnosis(tmp_path):
    from LLM_cache import DiskCache
    trace = tmp_path / "trace.jsonl"
    cfg = {"api_base": "http://localhost:8000/v1", "cache_namespace": "test",
           "trace_path": str(trace)}
    with patch("local_llm.request_program", return_value={"content": "bad code!"}):
        with pytest.raises(SyntaxError):
            cached_program(cfg, DiskCache(str(tmp_path / "cache")), model=MODEL_14B, prompt="# Query: test")
    record = json.loads(trace.read_text())
    assert record["content"] == "bad code!"
    assert record["error"].startswith("SyntaxError")
    assert record["request"]["model"] == MODEL_14B


def test_transient_success_is_not_reported_as_final_success():
    result = summarize([
        {"status": "completed", "success": True, "final_success": False},
        {"status": "completed", "success": True, "final_success": True},
        {"status": "error", "success": True, "final_success": True},
    ])
    assert result["successes"] == 2
    assert result["final_successes"] == 1
    assert result["final_success_rate"] == 1 / 3


@pytest.mark.parametrize("model", [MODEL_32B_AWQ, MODEL_30B_FP8])
def test_quantized_models_are_not_subject_to_bf16_80gb_guard(model):
    validate_gpu_memory(40 * 1024**3, model)
    with pytest.raises(RuntimeError):
        validate_gpu_memory(24 * 1024**3, model)
