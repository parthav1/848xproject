"""Replan an interrupted placement by finding the same visible goal landmark in a new frame."""
from __future__ import annotations

import base64
import fcntl
import hashlib
import io
import json
import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from spark_bench import frontier_openai


SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["keep", "move", "abstain"]},
        "x": {"type": "integer", "minimum": 0, "maximum": 1000},
        "y": {"type": "integer", "minimum": 0, "maximum": 1000},
    },
    "required": ["action", "x", "y"], "additionalProperties": False,
}
PROMPT = """The robot is carrying an object and paused before placement.
Instruction: {instruction}
Destination referred to by the current plan: {label}
Before the pause, the magenta cross marked a landmark on the destination. The green outline in the BEFORE photograph shows the initial visible region. The AFTER photograph is the current view from the same fixed camera.
Find the same physical landmark on the same destination now. Follow it if it moved; retain its original position if it stayed put. Ignore motion of the robot or the carried object. If you cannot identify the landmark in the current view, abstain.
Return action 'keep' if you judge the landmark unchanged, 'move' for a changed landmark, or 'abstain' if uncertain. For 'move', report the current landmark as integer coordinates on the photograph's 0–1000 rulers, x increasing rightward, y downward. For 'keep' or 'abstain', set x and y to zero."""
MARGIN_X, MARGIN_Y = 36, 18


def _annotated(rgb: np.ndarray, mask=None, point=None) -> bytes:
    """Draw coordinate rulers outside the camera image and mark only the pre-pause reference."""
    frame = np.asarray(rgb)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected RGB uint8 camera image")
    height, width = frame.shape[:2]
    image = Image.new("RGB", (width + MARGIN_X + 16, height + MARGIN_Y + 8), "#26343e")
    image.paste(Image.fromarray(frame), (MARGIN_X, MARGIN_Y))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    step = 100 if width >= 450 else 200
    for tick in range(0, 1001, step):
        u = MARGIN_X + round((width - 1)*tick/1000)
        v = MARGIN_Y + round((height - 1)*tick/1000)
        draw.text((u, MARGIN_Y-5), str(tick), fill="white", anchor="mb", font=font)
        draw.text((MARGIN_X-5, v), str(tick), fill="white", anchor="rm", font=font)
        draw.line((u, MARGIN_Y-4, u, MARGIN_Y+2), fill="white")
        draw.line((MARGIN_X-4, v, MARGIN_X+2, v), fill="white")
        if 0 < tick < 1000:
            for y in range(10, height, 24):
                draw.point((u, MARGIN_Y+y), fill="#b4babd")
            for x in range(10, width, 24):
                draw.point((MARGIN_X+x, v), fill="#b4babd")
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (height, width):
            raise ValueError("Destination mask shape differs from camera image")
        padded = np.pad(mask, 1)
        inside = (padded[:-2,1:-1] & padded[2:,1:-1] & padded[1:-1,:-2] & padded[1:-1,2:])
        outline = Image.fromarray(np.uint8(mask & ~inside)*255)
        image.paste("#49e68b", (MARGIN_X, MARGIN_Y, MARGIN_X+width, MARGIN_Y+height), outline)
    if point is not None:
        u, v = round(point[0])+MARGIN_X, round(point[1])+MARGIN_Y
        draw.ellipse((u-5, v-5, u+5, v+5), outline="#ff32d2", width=2)
        draw.line((u-8, v, u+8, v), fill="#ff32d2")
        draw.line((u, v-8, u, v+8), fill="#ff32d2")
    buff = io.BytesIO()
    image.save(buff, format="PNG")
    return buff.getvalue()


def _write_record(path: Path, record: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class FrontierReplan:
    """Return the image point for the updated placement, retaining an auditable provider receipt."""

    def __init__(self, model: str, run: str, episode: str, record_dir: Path):
        if model not in frontier_openai.RATES:
            raise ValueError(f"No cost schedule for model {model}")
        self.model = model
        self.run = str(run)
        self.episode = str(episode)
        self.record_dir = Path(record_dir)
        self.last_record = None

    def __call__(self, before_rgb, after_rgb, before_mask, instruction: str, label: str,
                 before_pixel=None) -> tuple[float, float] | None:
        if np.shape(before_rgb) != np.shape(after_rgb):
            raise ValueError("Fixed-camera views must have identical dimensions")
        if before_pixel is None:
            ys, xs = np.nonzero(before_mask)
            if not len(xs):
                raise ValueError("No reference landmark in the pre-pause frame")
            i = np.argmin((xs-np.median(xs))**2 + (ys-np.median(ys))**2)
            before_pixel = (xs[i], ys[i])
        h, w = before_rgb.shape[:2]
        u, v = map(float, before_pixel)
        if not (0 <= u <= w-1 and 0 <= v <= h-1):
            raise ValueError("Reference landmark outside the photograph")
        before = _annotated(before_rgb, before_mask, (u,v))
        after = _annotated(after_rgb)
        prompt = PROMPT.format(instruction=instruction, label=label)
        digest = hashlib.sha256(prompt.encode()+before+after).hexdigest()
        dest = self.record_dir / self.model / digest
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / "decision.json"
        with (dest/"request.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                record = json.loads(path.read_text())
                if record["status"] == "dispatched":
                    record["receipt"] = frontier_openai.read_receipt(record["ledger_id"])
                    record["status"] = "interrupted_after_dispatch"
                    _write_record(path, record)
            else:
                (dest/"before.png").write_bytes(before)
                (dest/"after.png").write_bytes(after)
                record = dict(status="dispatched", model=self.model, run=self.run, episode=self.episode,
                              ledger_id=uuid.uuid4().hex, input_sha256=digest, instruction=instruction,
                              label=label, before_pixel=[u,v], after_pixel=None, prompt=prompt)
                _write_record(path, record)
                parts = [{"type":"text", "text":prompt}]
                for title, png in (("BEFORE",before), ("AFTER",after)):
                    uri = "data:image/png;base64,"+base64.b64encode(png).decode("ascii")
                    parts.extend([{"type":"text", "text":title},
                                  {"type":"image_url","image_url":{"url":uri,"detail":"high"}}])
                try:
                    reply = frontier_openai.request_frontier([{"role":"user","content":parts}],
                        model=self.model, run=self.run, episode=self.episode, max_tokens=512,
                        budget="moving", call_id=record["ledger_id"], response_schema=SCHEMA)
                    record["reply"] = reply
                    decision = json.loads(reply["content"])
                    action = decision["action"]
                    if action not in ("keep","move","abstain"):
                        raise ValueError("Unrecognized action")
                    if action == "move":
                        x, y = decision["x"], decision["y"]
                        if not all(type(t) is int and 0 <= t <= 1000 for t in (x,y)):
                            raise ValueError("Landmark outside coordinate rulers")
                        record["after_pixel"] = [x*(w-1)/1000, y*(h-1)/1000]
                    elif action == "keep":
                        record["after_pixel"] = [u,v]
                    record["status"] = action
                except (RuntimeError, TimeoutError, ConnectionError, OSError, ValueError, KeyError) as exc:
                    record["status"] = "error"
                    record["error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    record["receipt"] = frontier_openai.read_receipt(record["ledger_id"])
                    _write_record(path, record)
        self.last_record = {"status":record["status"],"ledger_id":record["ledger_id"],"decision":str(path)}
        return tuple(record["after_pixel"]) if record["after_pixel"] is not None else None
