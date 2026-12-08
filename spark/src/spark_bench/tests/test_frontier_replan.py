"""Check model output coordinates, abstention, input symmetry, and duplicate-call protection."""
from pathlib import Path
import json
import numpy as np
import pytest

from spark_bench.libero_pro import frontier_replan as replan


@pytest.mark.parametrize("action,expected", [("keep",(42.,32.)), ("move",(75.,100.)), ("abstain",None)])
def test_landmark_replanning_in_camera_pixels(tmp_path, monkeypatch, action, expected):
    rgb = np.zeros((201,301,3), dtype=np.uint8)
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[15:35,30:60] = True
    calls = []
    def infer(messages, **options):
        calls.append(options)
        assert options["budget"] == "moving" and options["response_schema"] is replan.SCHEMA
        parts = messages[0]["content"]
        assert [p["type"] for p in parts] == ["text","text","image_url","text","image_url"]
        return {"content":json.dumps({"action":action,"x":250,"y":500}),
                "usage":{}, "response_id":"test", "cost_usd":0.}
    monkeypatch.setattr(replan.frontier_openai, "request_frontier", infer)
    monkeypatch.setattr(replan.frontier_openai, "read_receipt", lambda cid: {"id":cid,"state":"metered"})
    plan = replan.FrontierReplan("gpt-6.2-sol", "pilot", "episode", tmp_path)
    for _ in range(2):
        assert plan(rgb, rgb, mask, "Carry the item onto the support.", "support", (42,32)) == expected
    assert len(calls) == 1
    assert plan.last_record["status"] == action
    path = Path(plan.last_record["decision"])
    assert json.loads(path.read_text())["before_pixel"] == [42.,32.]
    assert (path.parent/"before.png").is_file() and (path.parent/"after.png").is_file()


def test_before_marker_not_visible_in_after():
    rgb = np.zeros((120,180,3), dtype=np.uint8)
    before = replan._annotated(rgb, np.ones(rgb.shape[:2],dtype=bool), (20,20))
    after = replan._annotated(rgb)
    from io import BytesIO
    from PIL import Image
    u,v = 20+replan.MARGIN_X,20+replan.MARGIN_Y
    assert Image.open(BytesIO(before)).getpixel((u,v)) == (255,50,210)
    assert Image.open(BytesIO(after)).getpixel((u,v)) == (0,0,0)
