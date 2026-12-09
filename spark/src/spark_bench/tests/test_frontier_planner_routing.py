"""The paid backend must receive the same SPARK inputs and reach its usage log."""

import base64
import io

from PIL import Image
from spark_core.llm import LLMClient
from spark_bench import frontier_openai


def test_frontier_routes_phase_one_image_and_accounts_for_reasoning(monkeypatch):
    monkeypatch.setenv("SPARK_LLM_BACKEND", "openai_frontier")
    monkeypatch.setenv("SPARK_LLM_MODEL", frontier_openai.MODEL)
    seen = {}

    def generate(messages, **options):
        seen.update(messages=messages, options=options)
        return dict(content='["handle"]', response_id="offline-fixture", model=options["model"],
                    cost_usd=0.002, usage={"input_tokens": 20, "output_tokens": 10,
                                           "output_tokens_details": {"reasoning_tokens": 4}})

    monkeypatch.setattr(frontier_openai, "request_frontier", generate)
    client = LLMClient()
    text = client.generate(["find the handle", Image.new("RGB", (18, 14))],
                           tag="prompt_generation", model=client.PHASE1_MODEL, json_only=True)
    assert text == '["handle"]'
    parts = seen["messages"][0]["content"]
    assert parts[0]["text"] == "find the handle" and "JSON only" in parts[-1]["text"]
    raw = base64.b64decode(parts[1]["image_url"]["url"].split(",")[1])
    assert Image.open(io.BytesIO(raw)).size == (18, 14)
    assert seen["options"]["model"] == frontier_openai.MODEL
    assert client.usage_log[0]["tag"] == "prompt_generation"
    assert client.usage_log[0]["thought_tokens"] == 4
    assert client.usage_log[0]["estimated_usd"] == .002
