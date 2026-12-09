"""Local chat inference and configuration for VoxPoser language programs."""

import ast
import copy
import json
import os
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen


MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
MODEL_14B = "Qwen/Qwen2.5-Coder-14B-Instruct"
MODEL_32B_AWQ = "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ"
MODEL_30B_FP8 = "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8"
MIN_GPU_MEMORY_GIB = 75
MODEL_PROFILES = {
    MODEL: dict(dtype="bfloat16", quantization=None, min_gpu_memory_gib=75),
    MODEL_14B: dict(dtype="bfloat16", quantization=None, min_gpu_memory_gib=35),
    MODEL_32B_AWQ: dict(dtype="half", quantization="awq_marlin", min_gpu_memory_gib=28),
    MODEL_30B_FP8: dict(dtype="bfloat16", quantization="fp8", min_gpu_memory_gib=35),
}
ROOT = Path(__file__).resolve().parent


class AttributeConfig(dict):
    """JSON-compatible settings supporting VoxPoser's mapping and attribute reads."""

    def __init__(self, values: dict):
        super().__init__((key, AttributeConfig(value) if isinstance(value, dict) else value)
                         for key, value in values.items())

    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def validate_gpu_memory(total_bytes: int, model: str = MODEL) -> None:
    """Check the selected model's memory floor, allowing for driver reservations."""
    minimum = MODEL_PROFILES[model]["min_gpu_memory_gib"]
    if total_bytes < minimum * 1024**3:
        raise RuntimeError(
            f"{model} requires a {'80' if minimum == 75 else '40'} GB-class GPU for this trial "
            f"(minimum {minimum} GiB); "
            f"allocated GPU has {total_bytes / 1024**3:.1f} GiB."
        )


def qwen_config(base_config: dict) -> dict:
    """Copy a VoxPoser config and select local Qwen for every language program."""
    # Upstream ConfigDict raises KeyError on deepcopy's magic-method probes;
    # its `config` attribute retains the original ordinary YAML dictionary.
    config = copy.deepcopy(getattr(base_config, "config", base_config))
    for name, lmp in config["lmp_config"]["lmps"].items():
        if name == "config":
            continue
        lmp.update(
            backend="local_chat",
            model=os.environ.get("VOXPOSER_LLM_MODEL", MODEL),
            temperature=0,
            max_tokens=512,
            api_base=os.environ.get("VOXPOSER_LLM_URL", "http://127.0.0.1:8000/v1"),
            cache_namespace=os.environ.get("VOXPOSER_LLM_RUN", "qwen3-coder30b-bf16-v1"),
            request_timeout=180,
            trace_path=os.environ.get("VOXPOSER_LLM_TRACE"),
        )
        if os.environ.get("VOXPOSER_LLM_PROVIDER") == "openai":
            from frontier_llm import BASE, MODEL as FRONTIER_MODEL, MAX_OUTPUT
            lmp.update(provider="openai", api_base=BASE, model=FRONTIER_MODEL,
                       max_tokens=MAX_OUTPUT, temperature=None)
    return AttributeConfig(config)


def chat_messages(prompt: str) -> list:
    """Convert VoxPoser's few-shot Python prompt into chat messages."""
    context, marker, query = prompt.rpartition("# Query:")
    if not marker:
        raise ValueError("Expected a VoxPoser '# Query:' prompt")
    # Object names belong to the current scene, not to the last demonstration.
    lines = context.rstrip().splitlines()
    object_context = ""
    if lines and lines[-1].startswith("objects = ["):
        object_context = lines.pop() + "\n"
    context = "\n".join(lines).strip()
    return [
        {"role": "system", "content": (
            "You are a helpful assistant that pays attention to the user's instructions "
            "and writes good python code for operating a robot arm in a tabletop environment."
        )},
        {"role": "user", "content": (
            "I would like you to help me write Python code to control a robot arm operating "
            "in a tabletop environment. Please complete the code every time when I give you "
            "new query. Pay attention to appeared patterns in the given context code. "
            "Be thorough and thoughtful in your code. Do not include any import statement. "
            "Do not repeat my question. Do not provide any text explanation (comment in code "
            "is okay). I will first give you the context of the code below:\n\n"
            f"```\n{context}\n```\n\n"
            "Note that x is back to front, y is left to right, and z is bottom to up."
        )},
        {"role": "assistant", "content": "Got it. I will complete what you give me next."},
        {"role": "user", "content": object_context + "# Query:" + query},
    ]


def extract_code(content: str) -> str:
    """Accept raw Python or one fenced block; reject empty or invalid programs."""
    code = content.strip()
    match = re.fullmatch(r"```(?:python|py)?\s*\n(.*?)\n```", code, flags=re.DOTALL)
    if match:
        code = match.group(1).strip()
    if not code:
        raise ValueError("Model returned an empty program")
    tree = ast.parse(code)
    if not tree.body:
        raise ValueError("Model returned only comments")
    # Match the execution contract in upstream LMP.exec_safe.
    if "import" in code or "__" in code:
        raise ValueError("Generated program violates VoxPoser's import/dunder restriction")
    return code


def request_program(cfg: dict, **kwargs) -> dict:
    """Request uncached code and retain response metadata for evaluation."""
    payload = dict(kwargs)
    payload["messages"] = chat_messages(payload.pop("prompt"))
    if cfg.get("provider") == "openai":
        from frontier_llm import request_frontier
        return request_frontier(payload["messages"], cfg, payload.get("stop"))
    payload["seed"] = 0
    base = cfg["api_base"].rstrip("/")
    request = Request(
        base + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=cfg.get("request_timeout", 180)) as response:
        result = json.load(response)
    choice = result["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise ValueError(f"Incomplete generation: finish_reason={choice.get('finish_reason')!r}")
    content = choice["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("Model did not return text")
    return {"content": content, "usage": result.get("usage", {}),
            "model": result.get("model"), "finish_reason": choice["finish_reason"]}


def cached_program(cfg: dict, cache, **kwargs) -> str:
    """Cache by endpoint, run identity, prompt and generation settings."""
    key = {"backend": "local_chat_v1", "api_base": cfg["api_base"].rstrip("/"),
           "run": cfg["cache_namespace"], "seed": 0, **kwargs}
    started = time.perf_counter()
    record = {"request": kwargs, "cached": key in cache}
    try:
        if record["cached"]:
            record["content"] = cache[key]
            return cache[key]
        record.update(request_program(cfg, **kwargs))
        code = extract_code(record["content"])
        cache[key] = code
        return code
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if cfg.get("trace_path"):
            record["latency_seconds"] = time.perf_counter() - started
            with Path(cfg["trace_path"]).open("a") as stream:
                stream.write(json.dumps(record) + "\n")
