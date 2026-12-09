"""Render static PushButton clutter from the native RLBench simulator recordings."""

import argparse
import json
from pathlib import Path

from PIL import Image

from render_dynamic_media import MUTED, PAPER, action_frames, camera, label, movie


def load_trials(root: Path, seed: int) -> list:
    """Read both planners for each static layout, checking the trial identities."""
    trials = []
    for count_index, count in enumerate((0, 2, 4)):
        for planner in (False, True):
            folder = root / f"trial-{8*seed + 2*count_index + int(planner)}"
            row = json.loads((folder / "episode.json").read_text())
            if (row["task"], row["seed"], row["clutter"]["count"]) != ("PushButton", seed, count):
                raise ValueError(f"Unexpected trial in {folder}")
            if ("collision_planner" in row) != planner or row.get("condition"):
                raise ValueError(f"Unexpected planner or disturbance in {folder}")
            if not (folder / "clutter-final.png").exists():
                raise ValueError(f"Missing final scene capture in {folder}")
            frames = action_frames(folder / "action_keyframes.gif")
            if len(frames) != row["action_count"] + 1:
                raise ValueError(f"GIF does not cover the logged actions in {folder}")
            geom = row["clutter"]["obstacles"]
            if planner and geom != trials[-1]["geometry"]:
                raise ValueError(f"Planner pair has different obstacles in {folder}")
            with Image.open(folder / "final.png") as image:
                frames.append(image.convert("RGB"))
            trial = dict(folder=folder, row=row, count=count, planner=planner, geometry=geom, frames=frames)
            for stage in ("initial", "contact", "final"):
                src = folder / f"clutter-{stage}.png"
                if src.exists():
                    with Image.open(src) as image:
                        trial[stage] = image.convert("RGB")
            trials.append(trial)
    if len({t["row"]["frozen_trace_sha256"] for t in trials}) != 1:
        raise ValueError("Trials used different language programs")
    return trials


def render(root: Path, seed: int, output: Path) -> None:
    trials = load_trials(root, seed)
    output.mkdir(parents=True, exist_ok=True)
    def page(mode, index=0):
        canvas = Image.new("RGB", (1204, 814), PAPER)
        label(canvas, (14, 10), "RLBench  /  Push Button with static clutter", 28, True)
        if mode == "camera":
            legend = "Whole-arm camera   ·   First obstacle contact when present, otherwise terminal state"
        elif mode == "initial":
            legend = "Whole-arm camera   ·   Initial obstacle layouts"
        else:
            legend = "Front camera   ·   Synchronized by logged action index"
        label(canvas, (14, 52), f"Seed {seed}   ·   Frozen Qwen2.5-Coder-14B program   ·   {legend}", 16, color=MUTED)
        for t in trials:
            row = t["row"]
            measured = row["clutter"]
            x = 14 + 400 * (t["count"] // 2)
            y = 94 + 358 * int(t["planner"])
            policy = "PyRep planner" if t["planner"] else "Original planner"
            label(canvas, (x, y), f"{t['count']} obstacles   ·   {policy}", 18, True)
            if mode == "camera":
                img = t.get("contact", t["final"])
                tick = measured["first_contact_tick"]
                caption = f"First obstacle contact at tick {tick}" if tick is not None else "Final state"
            elif mode == "initial":
                img, caption = t["initial"], "Initial state"
            else:
                j = min(index, len(t["frames"]) - 1)
                img = t["frames"][j]
                caption = "Final observation" if j == len(t["frames"]) - 1 else f"Action {j}"
            camera(canvas, (x, y+33, 378, 244), img)
            label(canvas, (x, y+282), caption, 16, True)
            if mode == "camera" or (mode == "action" and j == len(t["frames"]) - 1):
                state = "success" if row.get("final_success") else "failure"
                arm = "Arm contact" if measured["arm_contact"] else "Arm clear"
                grip = "Gripper contact" if measured["gripper_contact"] else "Gripper clear"
                caption = f"Final {state}   ·   {arm}   ·   {grip}"
                if row["status"] != "completed":
                    caption = f"Trial {row['status']}   ·   {arm}   ·   {grip}"
                label(canvas, (x, y+311), caption, 14, color=MUTED)
        return canvas
    page("camera").save(output / "static-clutter.png")
    def sequence():
        yield from [page("initial")] * 6
        for j in range(max(len(t["frames"]) for t in trials)):
            yield page("action", j)
        yield from [page("camera")] * 9
    movie(output / "static-clutter.mp4", sequence(), 5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("reports/dynamic-media"))
    args = parser.parse_args()
    render(args.run, args.seed, args.output)
