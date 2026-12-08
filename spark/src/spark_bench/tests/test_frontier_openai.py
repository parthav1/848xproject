"""Cost accounting across crashes/concurrent workers and multimodal request conversion."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import sqlite3

import pytest

from spark_bench import frontier_openai as api


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.delenv("SPARK_FRONTIER_BUDGET", raising=False)
    path = tmp_path / "frontier_costs.sqlite"
    monkeypatch.setattr(api, "LEDGER", path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-fixture")
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(api.SCHEMA)
        db.execute("INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?,?)", (
            "history", 1., "earlier-RLBench", "seed0", "h", api.MODEL,
            "metered", 475701300, "{}", "old-response"))
    return path


def test_vision_and_ledger(ledger, monkeypatch):
    url = "data:image/png;base64,ZmFrZQ=="
    seen = []
    usage = {"input_tokens": 950, "input_tokens_details": {"cached_tokens": 50, "cache_write_tokens": 10},
             "output_tokens": 20}

    def fake(path, payload, key, deadline):
        seen.append((path, payload))
        if path:
            return 200, {"input_tokens": 950}
        return 200, {"id":"result", "model":api.MODEL, "status":"completed", "usage":usage,
                     "output":[{"type":"message","content":[{"type":"output_text","text":"MOVE\n#END"}]}]}

    monkeypatch.setattr(api, "_post", fake)
    answer = api.request_frontier([{"role":"user","content":[{"type":"text","text":"Move the blue cup"},
        {"type":"image_url","image_url":{"url":url,"detail":"high"}}]}], stop=["\n#END"])
    assert answer["content"] == "MOVE"
    assert seen[0][0] == "/input_tokens" and seen[1][0] == ""
    assert seen[0][1]["input"] == seen[1][1]["input"]
    assert seen[1][1]["input"][0]["content"][1] == {"type":"input_image","image_url":url,"detail":"high"}
    charge = (890*2000 + 50*100 + 10*2500 + 20*10000) / 1e9
    assert answer["cost_usd"] == charge
    assert api.spend_summary()["metered_usd"] == pytest.approx(.4757013 + charge)
    assert api.spend_summary()["pilot_metered_usd"] == charge


def test_uncertain_transport_keeps_reservation(ledger, monkeypatch):
    def disconnect(path, payload, key, deadline):
        if path:
            return 200, {"input_tokens":100}
        raise TimeoutError("disconnected")
    monkeypatch.setattr(api, "_post", disconnect)
    with pytest.raises(TimeoutError):
        api.request_frontier([{"role":"user","content":"hello"}])
    assert api.spend_summary()["pilot_reserved_usd"] > 0


def test_atomic_pilot_cap_crosses_run_labels(ledger):
    def try_reserve(label):
        try:
            return api._reserve(140_000_000, label, "episode0", "abc")
        except RuntimeError:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(bool(call) for call in pool.map(try_reserve, ["runA","runB"])) == 1
    with pytest.raises(RuntimeError):
        api._reserve(120_000_000, "runC", "episode0", "def")


def test_project_cap_includes_earlier_methods(ledger):
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("UPDATE calls SET amount_nano=4999999999 WHERE id='history'")
    with pytest.raises(RuntimeError):
        api._reserve(2, "new", "episode0", "abc")


def test_bad_endpoint_source_and_model_never_make_requests(ledger, monkeypatch):
    def unreachable(*args):
        pytest.fail("unexpected network access")
    monkeypatch.setattr(api, "_post", unreachable)
    with pytest.raises(ValueError):
        api.request_frontier([], model="gpt-unpriced")
    with pytest.raises(ValueError):
        api.request_frontier([{"role":"user","content":[{"type":"image_url",
                                                         "image_url":{"url":"https://other.example/image.jpg"}}]}])


def test_explicit_init_preserves_existing_database(ledger, monkeypatch, tmp_path):
    with pytest.raises(FileExistsError):
        api.initialize_ledger()
    assert api.spend_summary()["metered_usd"] == .4757013
    monkeypatch.setattr(api, "LEDGER", tmp_path / "new" / "costs.sqlite")
    api.initialize_ledger()
    assert api.spend_summary()["metered_usd"] == 0


def test_omitted_cache_write_usage_prices_remaining_input_at_upper_bound():
    assert api._price({"input_tokens":530,"input_tokens_details":{"cached_tokens":30},
                       "output_tokens":10}) == 500*2500+30*100+10*10000


def test_avoidance_cap_is_shared_between_jobs_but_separate_from_pilot(ledger, monkeypatch):
    api._reserve(api.PILOT_CAP, "old-pilot", "planner", "p1")
    monkeypatch.setenv("SPARK_FRONTIER_BUDGET", "avoidance")
    first = api._reserve(2_000_000_000, "job-A", "planner", "a1")
    api._settle(first, "metered", 1_750_000_000)
    api._reserve(2_000_000_000, "job-B", "planner", "a2")
    with pytest.raises(RuntimeError):
        api._reserve(1, "job-C", "planner", "a3")
    assert api.spend_summary()["avoidance_metered_usd"] == 1.75
    assert api.spend_summary()["avoidance_reserved_usd"] == 2
    assert api.spend_summary()["pilot_reserved_usd"] == .25
    with closing(sqlite3.connect(ledger)) as db:
        assert db.execute("SELECT run FROM calls WHERE id=?", (first,)).fetchone()[0] == "spark-avoidance-v1/job-A"


def test_avoidance_also_respects_project_cap(ledger, monkeypatch):
    monkeypatch.setenv("SPARK_FRONTIER_BUDGET", "avoidance")
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("UPDATE calls SET amount_nano=4999999999 WHERE id='history'")
    with pytest.raises(RuntimeError):
        api._reserve(2, "job", "planner", "hash")


def test_unknown_budget_never_contacts_api(ledger, monkeypatch):
    monkeypatch.setenv("SPARK_FRONTIER_BUDGET", "avodiance")
    monkeypatch.setattr(api, "_post", lambda *args: pytest.fail("unexpected request"))
    with pytest.raises(ValueError, match="pilot or avoidance"):
        api.request_frontier([{"role":"user","content":"plan"}])


def test_second_model_is_reserved_and_charged_at_its_own_rate(ledger, monkeypatch):
    usage = {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 50, "cache_write_tokens": 5},
             "output_tokens": 100}
    model = "gpt-6.2-astra"
    call_id = "fixed-id"
    def send(path, payload, key, deadline):
        assert payload["model"] == model
        if path:
            return 200, {"input_tokens": 1000}
        pending = api.read_receipt(call_id)
        assert pending["model"] == model
        assert pending["amount_nano"] == (1000+256)*10000 + 512*40000
        return 200, {"status":"completed","id":"resp-test","usage":usage,"model":model,
                     "output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}]}
    monkeypatch.setattr(api, "_post", send)
    reply = api.request_frontier([{"role":"user","content":"test"}], model=model, max_tokens=512,
                                 budget="moving", call_id=call_id)
    assert reply["cost_usd"] == api._price(usage)*4/1e9
    assert api.read_receipt(call_id)["response_id"] == "resp-test"
    assert api.spend_summary()["moving_metered_usd"] == reply["cost_usd"]


def test_moving_cap_applies_across_both_models(ledger):
    api._reserve(api.MOVING_CAP - 1, "sol", "e0", "abc", budget="moving")
    with pytest.raises(RuntimeError, match="ceiling|cap"):
        api._reserve(2, "astra", "e1", "def", budget="moving", model="gpt-6.2-astra")
