"""Budgeted OpenAI Responses backend for the existing VoxPoser prompts."""

import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from urllib.error import HTTPError
from urllib.request import build_opener, HTTPRedirectHandler, Request
import uuid

ROOT = Path(__file__).resolve().parent
MODEL = "gpt-6.2-sol"
BASE = "https://api.openai.com/v1"
LEDGER = ROOT / "runs" / "frontier_costs.sqlite"
# Standard, short-context USD per million tokens, converted to nanodollars per token.
# https://developers.openai.com/api/docs/models/gpt-6.2-sol (2026-12-01)
ORDINARY, CACHED, WRITE_30M, OUTPUT = 2000, 100, 2500, 10000
BUDGET = 5_000_000_000
MAX_OUTPUT = 1024  # includes hidden reasoning
SCHEMA = """CREATE TABLE IF NOT EXISTS calls (
    id TEXT PRIMARY KEY, started REAL, run TEXT, episode TEXT, prompt_sha256 TEXT,
    model TEXT, state TEXT, amount_nano INTEGER, usage TEXT, response_id TEXT)"""


def api_key() -> str:
    """Read only the project key. Never source a dotenv file as shell code."""
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            match = re.fullmatch(r"\s*(?:export\s+)?OPENAI_API_KEY\s*=\s*([^\s#]+)\s*(?:#.*)?", line)
            if match:
                value = match[1].strip("'\"")
                if value:
                    return value
    raise RuntimeError("Set OPENAI_API_KEY in the project .env file or environment")


def usage_cost(usage: dict) -> int:
    """Price the API token counts, including hidden reasoning in output tokens."""
    details = usage["input_tokens_details"]
    total, out = usage["input_tokens"], usage["output_tokens"]
    cached, written = details.get("cached_tokens", 0), details.get("cache_write_tokens", 0)
    ordinary = total - cached - written
    if min(cached, written, ordinary, out) < 0:
        raise ValueError("Invalid OpenAI usage counts")
    return ordinary * ORDINARY + cached * CACHED + written * WRITE_30M + out * OUTPUT


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute(SCHEMA)
    return db


def reserve(path: Path, maximum: int, run: str, prompt_hash: str) -> str:
    """Serialize budget checks and keep the reservation across timeouts or crashes."""
    call = uuid.uuid4().hex
    with connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        used = db.execute("SELECT COALESCE(SUM(amount_nano),0) FROM calls").fetchone()[0]
        if used + maximum > BUDGET:
            raise RuntimeError("Frontier pilot has reached its shared $5 spending cap")
        db.execute("INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (call, time.time(), run, Path.cwd().name, prompt_hash, MODEL,
                    "reserved", maximum, None, None))
    return call


def settle(path: Path, call: str, state: str, cost: int, usage=None, response_id=None) -> None:
    with connect(path) as db:
        db.execute("UPDATE calls SET state=?, amount_nano=?, usage=?, response_id=? WHERE id=?",
                   (state, cost, json.dumps(usage), response_id, call))


class NoRedirect(HTTPRedirectHandler):
    """Keep the Authorization header confined to the configured official endpoint."""
    def redirect_request(self, *args):
        return None


def request_frontier(messages: list, cfg: dict, stop: list) -> dict:
    """Generate Python, applying VoxPoser's stop markers to the returned text."""
    if cfg["model"] != MODEL or cfg["api_base"] != BASE:
        raise ValueError("Unrecognized frontier model or endpoint")
    key = api_key()
    payload = {"model": MODEL, "input": messages, "max_output_tokens": MAX_OUTPUT,
               "reasoning": {"effort": "low"}, "service_tier": "default", "store": False,
               "prompt_cache_options": {"ttl": "30m"}}
    data = json.dumps(payload).encode()
    # BPE tokens cannot outnumber UTF-8 bytes; include generous message framing overhead.
    maximum_input = len(data) + 1024
    if maximum_input > 64_000:
        raise ValueError("Prompt exceeds pilot's short-context limit")
    max_cost = maximum_input * WRITE_30M + MAX_OUTPUT * OUTPUT
    prompt_hash = hashlib.sha256(data).hexdigest()
    call = reserve(LEDGER, max_cost, cfg["cache_namespace"], prompt_hash)
    request = Request(BASE + "/responses", data=data, method="POST",
                      headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    try:
        with build_opener(NoRedirect()).open(request, timeout=cfg.get("request_timeout", 150)) as response:
            result = json.load(response)
    except HTTPError as exc:
        # A request explicitly rejected before inference has zero generation cost.
        if exc.code in (400, 401, 403, 404, 422, 429):
            settle(LEDGER, call, "rejected_http_" + str(exc.code), 0)
        raise RuntimeError(f"OpenAI returned HTTP {exc.code}") from None
    usage = result["usage"]
    cost = usage_cost(usage)
    settle(LEDGER, call, "metered", cost, usage, result["id"])
    if result.get("status") != "completed":
        raise RuntimeError(f"OpenAI generation status: {result.get('status')}, {result.get('incomplete_details')}")
    content = "".join(part["text"] for item in result["output"] if item["type"] == "message"
                      for part in item["content"] if part["type"] == "output_text")
    for marker in ([stop] if isinstance(stop, str) else stop or []):
        content = content.split(marker, 1)[0]
    return {"content": content, "usage": usage, "model": result["model"], "finish_reason": "stop",
            "response_id": result["id"], "cost_usd": cost / 1e9,
            "reasoning_effort": "low", "max_output_tokens": MAX_OUTPUT}
