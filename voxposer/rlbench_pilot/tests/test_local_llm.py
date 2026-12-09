import io
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "VoxPoser/src")]

from local_llm import MODEL, MODEL_PROFILES, cached_program, chat_messages, extract_code, qwen_config, request_program, validate_gpu_memory


def test_memory_guard_rejects_40gb_before_model_loading():
    with pytest.raises(RuntimeError, match="80 GB-class"):
        validate_gpu_memory(40 * 1024**3)
    validate_gpu_memory(85094825984)  # Memory reported by the previous A100 80 GB run.


@pytest.mark.parametrize("model", list(MODEL_PROFILES))
def test_server_launcher_uses_same_model_as_client(tmp_path, model):
    # Intercept the server executable; exercise the real shell launcher without a GPU.
    (tmp_path / "python").symlink_to(sys.executable)
    fake_server = tmp_path / "vllm"
    fake_server.write_text(f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")
    fake_server.chmod(0o755)
    env = dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ.get("PATH", ""),
               VOXPOSER_LLM_MODEL=model)
    result = subprocess.run(["bash", str(ROOT / "tools/serve_qwen.sh")],
                            env=env, capture_output=True, text=True, check=True)
    argv = json.loads(result.stdout)
    assert argv[:2] == ["serve", model]
    assert argv[argv.index("--dtype") + 1] == MODEL_PROFILES[model]["dtype"]
    quantization = MODEL_PROFILES[model]["quantization"]
    if quantization:
        assert argv[argv.index("--quantization") + 1] == quantization
    else:
        assert "--quantization" not in argv


def test_scene_objects_stay_with_current_query():
    messages = chat_messages("# Query: old.\nx = 1\nobjects = ['bowl']\n# Query: new.")
    assert messages[-1]["content"] == "objects = ['bowl']\n# Query: new."
    assert "# Query: old." in messages[1]["content"]
    assert "objects =" not in messages[1]["content"]


def test_fence_removal_preserves_python_in_strings():
    assert extract_code('```python\nret_val = "python block"\n```') == 'ret_val = "python block"'


@pytest.mark.parametrize("code", ["", "# comment only", "Here is code:\nx = 1",
                                 "import os", "ret_val = obj.__dict__"])
def test_invalid_programs_are_rejected(code):
    with pytest.raises((ValueError, SyntaxError)):
        extract_code(code)


def test_config_copies_all_language_modules():
    from arguments import load_config
    base = load_config(ROOT / "VoxPoser/src/configs/rlbench_config.yaml")
    updated = qwen_config(base)
    assert len(updated["lmp_config"]["lmps"]) == 8
    assert all(cfg["model"] == MODEL for cfg in updated["lmp_config"]["lmps"].values())
    assert base["lmp_config"]["lmps"]["composer"]["model"] == "gpt-4"
    assert updated["planner"] == base["planner"]


def test_notebook_configdict_is_supported():
    from arguments import get_config
    base = get_config(config_path=str(ROOT / "VoxPoser/src/configs/rlbench_config.yaml"))
    updated = qwen_config(base)
    assert updated["lmp_config"]["lmps"]["planner"]["model"] == MODEL
    assert base.lmp_config.lmps.planner.model == "gpt-4"
    assert updated.planner.obstacle_map_gaussian_sigma == base.planner.obstacle_map_gaussian_sigma
    assert updated.controller.num_samples == base.controller.num_samples
    assert json.loads(json.dumps(updated))["planner"]["max_steps"] == base.planner.max_steps


def test_local_config_runs_upstream_motion_planner():
    import numpy as np
    from arguments import get_config
    from planners import PathPlanner

    base = get_config(config_path=str(ROOT / "VoxPoser/src/configs/rlbench_config.yaml"))
    config = qwen_config(base)
    planner = PathPlanner(config.planner, map_size=100)
    affordance = np.zeros((100, 100, 100))
    affordance[60, 50, 50] = 1
    path, info = planner.optimize(np.array([40, 50, 50]), affordance, np.zeros_like(affordance))
    assert len(path) > 0
    assert np.linalg.norm(np.asarray(path[-1]) - [60, 50, 50]) < 2


def test_truncated_response_is_not_accepted():
    response = {"choices": [{"finish_reason": "length", "message": {"content": "x = 1"}}]}
    with patch("local_llm.urlopen", return_value=io.BytesIO(json.dumps(response).encode())):
        with pytest.raises(ValueError, match="Incomplete"):
            request_program({"api_base": "http://localhost:8000/v1"}, prompt="# Query: test", model=MODEL)


def test_real_lmp_routes_qwen_to_chat_and_namespaces_cache(tmp_path, monkeypatch):
    from LMP import LMP
    from arguments import load_config
    monkeypatch.chdir(tmp_path)
    cfg = qwen_config(load_config(ROOT / "VoxPoser/src/configs/rlbench_config.yaml"))
    cfg = cfg["lmp_config"]["lmps"]["get_velocity_map"]
    lmp = LMP("get_velocity_map", cfg, {}, {})
    seen = []

    def respond(request, timeout):
        seen.append(json.loads(request.data))
        assert request.full_url.endswith("/v1/chat/completions")
        response = {"choices": [{"finish_reason": "stop", "message": {"content": "ret_val = 0.6"}}]}
        return io.BytesIO(json.dumps(response).encode())

    kwargs = dict(prompt="# Query: slow down.", model=MODEL, temperature=0, max_tokens=512, stop=[])
    with patch("local_llm.urlopen", side_effect=respond):
        assert lmp._cached_api_call(**kwargs) == "ret_val = 0.6"
        assert lmp._cached_api_call(**kwargs) == "ret_val = 0.6"
        cfg["cache_namespace"] = "other-checkpoint"
        lmp._cached_api_call(**kwargs)
        cfg["api_base"] = "http://localhost:9000/v1"
        lmp._cached_api_call(**kwargs)
    assert len(seen) == 3
    assert all("messages" in payload and "prompt" not in payload for payload in seen)


def test_failed_generation_is_not_cached(tmp_path):
    from LLM_cache import DiskCache
    cfg = {"api_base": "http://localhost:8000/v1", "cache_namespace": "test"}
    cache = DiskCache(cache_dir=str(tmp_path))
    with patch("local_llm.request_program", return_value={"content": "broken code!"}):
        with pytest.raises(SyntaxError):
            cached_program(cfg, cache, prompt="# Query: test", model=MODEL)
    assert not cache.data
    assert not list(tmp_path.iterdir())


def test_semantic_check_rejects_wrong_axis():
    from tools.smoke_qwen import evaluate_program
    template = "m = get_empty_affordance_map()\nm[{}, {}, {}] = 1\nret_val = m"
    assert evaluate_program(template.format(30, 24, 30), [30, 24, 30])
    assert not evaluate_program(template.format(24, 30, 30), [30, 24, 30])


def test_semantic_check_requires_explicit_result():
    from tools.smoke_qwen import evaluate_program
    with pytest.raises(KeyError):
        evaluate_program("m = get_empty_gripper_map()", 1)
