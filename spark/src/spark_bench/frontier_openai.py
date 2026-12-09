"""Metered text and vision requests with an atomic, shared project ledger.

Standard short-context, 30-minute cache prices verified 2026-12-08.
https://developers.openai.com/api/docs/models/gpt-6.2-sol
https://developers.openai.com/api/docs/models/gpt-6.2-astra
"""

from concurrent.futures import Future
from contextlib import closing
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import threading
import time
import uuid

MODEL = "gpt-6.2-sol"
ROOT = Path(os.environ.get("SPARK_FRONTIER_PROJECT", Path(__file__).resolve().parents[3])).resolve()
LEDGER = ROOT / "runs/frontier_costs.sqlite"
ENDPOINT = "https://api.openai.com/v1/responses"
PILOT_PREFIX = "spark-libero-v1/"
AVOIDANCE_PREFIX = "spark-avoidance-v1/"
# Nanodollars per token at Standard, short-context, 30-minute cache retention.
RATES = {"gpt-6.2-sol": (2000, 100, 2500, 10000),
         "gpt-6.2-astra": (8000, 400, 10000, 40000)}
PROJECT_CAP, PILOT_CAP, AVOIDANCE_CAP = 5_000_000_000, 250_000_000, 3_750_000_000
MOVING_CAP = 6_000_000_000
BUDGETS = {"pilot": (PILOT_PREFIX, PILOT_CAP), "avoidance": (AVOIDANCE_PREFIX, AVOIDANCE_CAP),
           "moving": ("spark-moving-v1/", MOVING_CAP)}
SCHEMA = """CREATE TABLE IF NOT EXISTS calls (
    id TEXT PRIMARY KEY, started REAL, run TEXT, episode TEXT, prompt_sha256 TEXT,
    model TEXT, state TEXT, amount_nano INTEGER, usage TEXT, response_id TEXT)"""


def _key():
    key = os.environ.get("OPENAI_API_KEY")
    if key and key != "EMPTY":
        return key
    path = ROOT / ".env"
    if path.is_file():
        for line in path.read_text().splitlines():
            match = re.fullmatch(r"\s*(?:export\s+)?OPENAI_API_KEY\s*=\s*([^\s#]+)\s*(?:#.*)?", line)
            if match and (key := match[1].strip("'\"")):
                return key
    raise RuntimeError("Missing OPENAI_API_KEY in environment or project .env")


def _input(messages):
    items = []
    for message in messages:
        role, content = message["role"], message["content"]
        if role not in {"system", "developer", "user", "assistant"}:
            raise ValueError(f"Unsupported message role {role!r}")
        if isinstance(content, list):
            parts = []
            for block in content:
                if block["type"] in {"text", "input_text"}:
                    parts.append({"type": "input_text", "text": block["text"]})
                elif block["type"] in {"image_url", "input_image"}:
                    source = block["image_url"]
                    url = source["url"] if isinstance(source, dict) else source
                    detail = (source if isinstance(source, dict) else block).get("detail", "auto")
                    if role != "user" or not re.match(r"^data:image/(?:jpeg|png|webp|gif);base64,", url):
                        raise ValueError("Expected inline user image data from the simulator")
                    parts.append({"type": "input_image", "image_url": url, "detail": detail})
                else:
                    raise ValueError(f"Unsupported message content {block['type']!r}")
            content = parts
        elif not isinstance(content, str):
            raise ValueError("Expected text or multimodal message content")
        items.append({"role": role, "content": content})
    return items


def initialize_ledger():
    """Atomically publish an empty schema only at a previously unused path."""
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".frontier-init-", dir=LEDGER.parent)
    os.close(fd)
    try:
        with closing(sqlite3.connect(name)) as db, db:
            db.execute(SCHEMA)
        # Hard-link creation never replaces a file, even during simultaneous init.
        os.link(name, LEDGER)
    finally:
        Path(name).unlink()


def _connect():
    # Reuse the existing project ledger. Do not silently start a fresh budget
    # on a compute node with a missing shared mount.
    return sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=rw", uri=True, timeout=5)


def _selected_budget():
    name = os.environ.get("SPARK_FRONTIER_BUDGET", "pilot")
    if name not in BUDGETS:
        raise ValueError("SPARK_FRONTIER_BUDGET must be pilot or avoidance or moving")
    return name


def spend_summary():
    """Report metered costs, uncertain requests and upper bounds under all three caps."""
    with closing(_connect()) as db:
        rows = db.execute("SELECT state,run,SUM(amount_nano) FROM calls GROUP BY state,run").fetchall()
    def subtotal(state, prefix=""):
        return sum(amount for status, run, amount in rows
                   if status == state and run.startswith(prefix)) / 1e9
    result = {"project_cap_usd": (PROJECT_CAP + MOVING_CAP) / 1e9,
              "historical_project_cap_usd": PROJECT_CAP / 1e9}
    for state in ("metered", "reserved", "upper_bound"):
        result[state + "_usd"] = subtotal(state)
    for name, (prefix, cap) in BUDGETS.items():
        result[name + "_cap_usd"] = cap / 1e9
        for state in ("metered", "reserved", "upper_bound"):
            result[f"{name}_{state}_usd"] = subtotal(state, prefix)
    return result


def _reserve(maximum, run, episode, digest, *, budget=None, model=MODEL, call_id=None):
    # All historical labels, all model families and unresolved reservations
    # count toward the project ceiling inside the same sqlite transaction.
    name = _selected_budget() if budget is None else budget
    prefix, cap = BUDGETS[name]
    call_id = call_id or uuid.uuid4().hex
    ceiling = PROJECT_CAP + MOVING_CAP if name == "moving" else PROJECT_CAP
    with closing(_connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        project, bucket = db.execute("""SELECT COALESCE(SUM(amount_nano),0),
            COALESCE(SUM(CASE WHEN run LIKE ? THEN amount_nano ELSE 0 END),0)
            FROM calls""", (prefix+"%",)).fetchone()
        if maximum + bucket > cap or maximum + project > ceiling:
            raise RuntimeError(f"Refused before generation: {name} or project spending cap would be exceeded")
        db.execute("INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (call_id, time.time(), prefix+run, episode, digest, model,
                    "reserved", maximum, None, None))
    return call_id


def _settle(call_id, state, amount, usage=None, response_id=None):
    with closing(_connect()) as db, db:
        db.execute("UPDATE calls SET state=?, amount_nano=?, usage=?, response_id=? WHERE id=?",
                   (state, amount, json.dumps(usage), response_id, call_id))


def _price(usage, model=MODEL):
    counts = usage.get("input_tokens_details") or {}
    # If write/read counts are unavailable, retain a conservative maximum
    # using the requested 30-minute write price for unclassified input.
    cached = counts.get("cached_tokens", 0)
    written = counts.get("cache_write_tokens", usage["input_tokens"] - cached)
    ordinary, out = usage["input_tokens"] - cached - written, usage["output_tokens"]
    if min(ordinary, cached, written, out) < 0:
        raise ValueError("Invalid OpenAI usage")
    input_rate, cached_rate, write_rate, output_rate = RATES[model]
    return ordinary*input_rate + cached*cached_rate + written*write_rate + out*output_rate


def read_receipt(call_id):
    """Read the cost status for one request, including a reservation after lost transport."""
    with closing(_connect()) as db:
        db.row_factory = sqlite3.Row
        row = db.execute("SELECT id,model,state,amount_nano,usage,response_id,prompt_sha256 "
                         "FROM calls WHERE id=?", (call_id,)).fetchone()
    if row is None:
        return None
    receipt = dict(row)
    receipt["usage"] = json.loads(receipt["usage"]) if receipt["usage"] else None
    return receipt


def _post(path, payload, key, deadline):
    # A standard-library HTTPS connection never follows redirects or retries.
    # Bound wall time as well as socket inactivity, including DNS and slow reads.
    if path not in ("", "/input_tokens"):
        raise ValueError("Unsupported OpenAI endpoint")
    result = Future()
    def send_once():
        try:
            body = json.dumps(payload).encode()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Frontier request deadline reached")
            with closing(http.client.HTTPSConnection("api.openai.com", timeout=remaining)) as conn:
                conn.connect()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Frontier request deadline reached before dispatch")
                conn.sock.settimeout(remaining)
                conn.request("POST", "/v1/responses" + path, body,
                             {"Content-Type":"application/json", "Authorization":"Bearer "+key})
                resp = conn.getresponse()
                result.set_result((resp.status, json.load(resp) if resp.status == 200 else {}))
        except Exception as exc:
            result.set_exception(exc)

    thread = threading.Thread(target=send_once, daemon=True)
    thread.start()
    return result.result(timeout=max(0, deadline-time.monotonic()))


def request_frontier(messages, *, model=MODEL, max_tokens=1024, run="spark-libero-frontier",
                     episode="", stop=None, timeout=90, budget=None, call_id=None, response_schema=None):
    """Return generated content and provider receipts. Ambiguous failures keep their reservation."""
    if model not in RATES or not isinstance(max_tokens, int) or not 16 <= max_tokens <= 4096:
        raise ValueError("Expected a model with a price schedule and 16–4096 maximum output tokens")
    if not 0 < timeout <= 300:
        raise ValueError("Invalid frontier deadline")
    budget = _selected_budget() if budget is None else budget
    if budget not in BUDGETS:
        raise ValueError(f"Unknown frontier budget {budget!r}")
    started = time.monotonic()
    deadline = started + timeout
    key = _key()
    inp = {"model": model, "input": _input(messages)}
    if response_schema is not None:
        inp["text"] = {"format": {"type": "json_schema", "name": "visual_replan", "strict": True,
                                  "schema": response_schema}}
    # Count the same simulator image bytes and serialized messages used for generation.
    # Token counting does not run inference. Only the subsequent generation is a paid request.
    code, counted = _post("/input_tokens", inp, key, deadline)
    if code != 200:
        raise RuntimeError(f"OpenAI input token counting returned HTTP {code}")
    n = counted["input_tokens"]
    if not isinstance(n, int) or not 0 < n <= 64000:
        raise ValueError("Prompt exceeds pilot's short-context limit or count is invalid")
    payload = dict(inp, max_output_tokens=max_tokens, reasoning={"effort":"low"},
                   service_tier="default", store=False, prompt_cache_options={"ttl":"30m"})
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    # Include a framing allowance beyond the provider count. Every input token
    # may be charged at the cache-write rate; every output token may be used.
    _, _, write_rate, output_rate = RATES[model]
    maximum = (n+256)*write_rate + max_tokens*output_rate
    call_id = _reserve(maximum, run, episode, digest, budget=budget, model=model, call_id=call_id)
    code, result = _post("", payload, key, deadline)
    if code != 200:
        if code in (400, 401, 403, 404, 422, 429):
            _settle(call_id, f"rejected_http_{code}", 0)
        raise RuntimeError(f"OpenAI generation returned HTTP {code}")
    usage = result["usage"]
    amount = _price(usage, model)
    details = usage.get("input_tokens_details") or {}
    exact = {"cached_tokens", "cache_write_tokens"}.issubset(details)
    _settle(call_id, "metered" if exact else "upper_bound", amount, usage, result["id"])
    if result.get("status") != "completed":
        raise RuntimeError(f"OpenAI returned {result.get('status')}: {result.get('incomplete_details')}")
    text = "".join(p["text"] for item in result["output"] if item["type"]=="message"
                   for p in item["content"] if p["type"]=="output_text")
    if not text.strip():
        raise RuntimeError("OpenAI returned empty text")
    for marker in ([stop] if isinstance(stop, str) else stop or []):
        text = text.split(marker, 1)[0]
    return {"model":result["model"], "response_id":result["id"], "usage":usage, "content":text, "ledger_id":call_id,
            "cost_usd":amount/1e9, "cost_basis":"usage" if exact else "upper_bound", "latency_seconds":time.monotonic()-started}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--init-ledger", action="store_true", help="Create a ledger for a new deployment")
    action.add_argument("--costs", action="store_true", help="Show project and pilot cost estimates")
    args = parser.parse_args()
    if args.init_ledger:
        try:
            initialize_ledger()
        except FileExistsError:
            parser.exit(1, f"Ledger already exists at {LEDGER}\n")
    print(json.dumps(spend_summary(), indent=2))
