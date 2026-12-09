"""Render paired simulator observations or a recorded RLBench lid trial."""

import argparse
import csv
import json
import math
import os
import shutil
import statistics
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageStat

INK = "#183141"
MUTED = "#436174"
PAPER = "#faf9f6"
CONDITIONS = {"obstacle": "Moving obstacle", "pause": "Pause only", "uninterrupted": "Uninterrupted"}
LABELS = {"resume": "Resume saved path", "standard": "PyRep planner", "replan": "Value-map replan"}
FONTS = Path("/usr/share/fonts/dejavu-sans-fonts")


def font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(str(FONTS / name), size)
    except OSError:
        return ImageFont.load_default(size=size)


def label(canvas, xy, value, size=18, bold=False, color=INK):
    ImageDraw.Draw(canvas).text(xy, value, fill=color, font=font(size, bold))


def camera(canvas, bounds, frame):
    frame = frame.convert("RGB")
    if sum(ImageStat.Stat(frame).stddev) < 1:
        raise ValueError("Simulator camera produced an effectively blank frame")
    left, top, width, height = bounds
    fitted = ImageOps.contain(frame, (width, height), Image.Resampling.LANCZOS)
    canvas.paste(fitted, (left + (width - fitted.width) // 2, top + (height - fitted.height) // 2))


def movie(path, frames, fps):
    ffmpeg = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Put ffmpeg on PATH or set FFMPEG to its executable")
    iterator = iter(frames)
    first = next(iterator)
    temp = path.with_suffix(".partial.mp4")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{first.width}x{first.height}", "-r", str(fps),
               "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
               "-threads", "2", "-movflags", "+faststart", str(temp)]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            proc.stdin.write(first.tobytes())
            for frame in iterator:
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Video encoding failed")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def action_frames(path):
    # GIF encoders merge consecutive identical images by extending their duration.
    frames = []
    with Image.open(path) as gif:
        for j in range(gif.n_frames):
            gif.seek(j)
            duration = gif.info["duration"]
            if duration % 200:
                raise ValueError("Unexpected keyframe duration")
            frames.extend([gif.convert("RGB")] * (duration // 200))
    return frames


def baseline(args):
    run = args.episode
    result = json.loads((run / "episode.json").read_text())
    actions = [json.loads(line) for line in (run / "actions.jsonl").read_text().splitlines()]
    success = [result["initial_success"]] + [bool(record["reward"]) for record in actions]
    frames = action_frames(run / "action_keyframes.gif")
    if len(success) != len(frames):
        raise ValueError("GIF and action log disagree on length")
    title = "RLBench  /  Take lid off saucepan"
    subtitle = f"{result['model'].split('/')[-1]}   ·   Seed {result['seed']}   ·   Front camera"

    def panel(j):
        canvas = Image.new("RGB", (500, 480), PAPER)
        label(canvas, (18, 10), title, 24, True)
        label(canvas, (18, 44), subtitle, 15, color=MUTED)
        camera(canvas, (18, 76, 464, 332), frames[j])
        state = "satisfied" if success[j] else "unsatisfied"
        label(canvas, (18, 418), f"Task condition {state}", 21, True)
        label(canvas, (18, 448), f"Logged action {j} of {len(actions)}   ·   Action keyframes", 16, color=MUTED)
        return canvas

    movie(args.output / "lid-baseline.mp4", (panel(j) for j in range(len(frames))), 5)
    first_success = success.index(True)
    first_loss = success.index(False, first_success)
    canvas = Image.new("RGB", (966, 444), PAPER)
    label(canvas, (18, 10), title, 28, True)
    label(canvas, (18, 50), subtitle, 18, color=MUTED)
    for n, (j, status) in enumerate([(0, "Initial state"), (first_success, "Condition satisfied"),
                                     (first_loss, "Condition lost")]):
        x = 18 + n * 316
        camera(canvas, (x, 80, 300, 282), frames[j])
        label(canvas, (x, 372), status, 21, True)
        label(canvas, (x, 406), f"Logged action {j}", 17, color=MUTED)
    canvas.save(args.output / "lid-baseline.png")


def dynamic(args):
    records = []
    for method in args.methods:
        path = args.run / args.condition / method / f"seed-{args.seed}"
        result = json.loads((path / "episode.json").read_text())
        captures = sorted(result["frames"], key=lambda frame: frame["step"])
        if not captures:
            raise ValueError(f"{path} has no camera frames")
        records.append((method, path, result, captures))
    # Display captures on a shared step axis. When one trial ends early, hold its
    # final observation and mark the step at which it was recorded.
    steps = sorted({f["step"] for _, _, _, frames in records for f in frames})
    width = 448 * len(records)
    dt = records[0][2]["timestep_s"]
    if not all(math.isclose(r[2]["timestep_s"], dt) for r in records):
        raise ValueError("Trials use different simulation time steps")

    def panel(step):
        canvas = Image.new("RGB", (width, 624), PAPER)
        label(canvas, (14, 9), f"Controlled reach  /  {CONDITIONS.get(args.condition, args.condition)}", 26, True)
        label(canvas, (14, 47), f"Seed {args.seed}   ·   {step * dt:.2f} s of simulation   ·   Red-orange obstacle   ·   Green target", 17, color=MUTED)
        for n, (method, path, result, frames) in enumerate(records):
            capture = next((f for f in reversed(frames) if f["step"] <= step), None)
            if capture is None:
                continue
            x = n * 448 + 15
            label(canvas, (x, 83), LABELS.get(method, method), 21, True)
            source = Path(capture["file"])
            with Image.open(path / source) as frame:
                camera(canvas, (x, 116, 416, 416), frame)
            if capture == frames[-1]:
                event = ("Goal reached" if result["success"] else "Goal missed")
                if result["arm_collision"]:
                    event = "Arm hit obstacle"
                elif result.get("planning_failure"):
                    event = "Planner found no path"
            else:
                event = str(capture.get("event") or "Moving").replace("_", " ").capitalize()
            label(canvas, (x, 546), event, 22, True)
            caption = f"Camera step {capture['step']}"
            if capture == frames[-1]:
                caption += f"   ·   Goal error {1000*result['final_distance_m']:.0f} mm"
            label(canvas, (x, 582), caption, 16, color=MUTED)
        return canvas

    fps = args.fps
    nframes = int(math.ceil(steps[-1] * dt * fps)) + 1
    def sequence():
        last_step = None
        picture = None
        for index in range(nframes):
            step = min(steps[-1], round(index / (dt * fps)))
            if step != last_step:
                picture = panel(step)
            yield picture
            last_step = step

    movie(args.output / "interruption.mp4", sequence(), fps)
    panel(steps[-1]).save(args.output / "interruption.png")
    provenance = dict(condition=args.condition, seed=args.seed, methods=args.methods, capture_steps=steps,
                      playback="Simulation clock with latest captured observation per method; final observations held",
                      frames_per_second=args.fps)
    (args.output / "interruption-media.json").write_text(json.dumps(provenance, indent=2) + "\n")


def button(args):
    def read_trial(path, policy):
        row = json.loads((path / "episode.json").read_text())
        if row["condition"] != "shift" or row["policy"] != policy or row["status"] != "completed":
            raise ValueError(f"Unexpected trial {path}")
        actions = [json.loads(line) for line in (path / "actions.jsonl").read_text().splitlines()]
        stop = row["interruption"]["after_action"]
        frames = action_frames(path / "action_keyframes.gif")
        if len(frames) != len(actions) + 2:
            raise ValueError(f"Expected an extra camera observation at the pause: {path}")
        captions = ["Initial observation"] + [
            f"Action {i}   ·   Reward {int(a['reward'])}" for i, a in enumerate(actions, start=1)
        ]
        captions.insert(stop + 1, "After pause   ·   Target displaced")
        with Image.open(path / "final.png") as last:
            frames.append(last.convert("RGB"))
        status = "Task succeeded" if row["final_success"] else "Task failed"
        captions.append("Final observation   ·   " + status)
        return row, actions, frames, captions

    trials = [read_trial(args.resume, "resume"), read_trial(args.refresh, "refresh")]
    r = trials[0][0]
    other = trials[1][0]
    for key in ["seed", "task", "model", "variation", "frozen_trace_sha256", "interruption"]:
        if r[key] != other[key]:
            raise ValueError(f"Trials differ in {key}")
    interrupt = r["interruption"]
    after = interrupt["after_action"]
    delta = math.dist(interrupt["target_before_m"], interrupt["target_after_m"])
    names = ["Resume saved path", "Refresh target and replan"]
    title = "RLBench  /  Push the moving button"
    sub = (f"Frozen {r['model'].split('/')[-1]} program   ·   Seed {r['seed']}   ·   "
           f"{delta*100:.0f} cm shift after action {after}")

    def panel(index):
        canvas = Image.new("RGB", (852, 560), PAPER)
        label(canvas, (15, 11), title, 27, True)
        label(canvas, (15, 49), sub, 16, color=MUTED)
        for col, (_, _, frames, captions) in enumerate(trials):
            j = min(index, len(frames) - 1)
            x = 16 + 424*col
            label(canvas, (x, 88), names[col], 21, True)
            camera(canvas, (x, 124, 400, 360), frames[j])
            label(canvas, (x, 493), captions[j], 16, True)
        label(canvas, (15, 530), "Front camera   ·   Playback follows logged action keyframes", 15, color=MUTED)
        return canvas

    length = max(len(trial[2]) for trial in trials)
    movie(args.output / "moving-button.mp4", (panel(j) for j in range(length)), 5)
    approach = 1 + min(range(len(trials[0][1])), key=lambda i: trials[0][1][i]["ee_pose"][2])
    hit = 1 + next(i for i, a in enumerate(trials[1][1]) if a["reward"])
    def action_camera(trial, action):
        return trial[2][action + int(action > after)]
    captures = [
        (trials[0][2][after], "Before shift", f"Action {after}"),
        (trials[0][2][after+1], "After shift", f"Button moved {delta*100:.0f} cm"),
        (action_camera(trials[0], approach), "Resume saved path", f"Action {approach}   ·   Reward 0"),
        (action_camera(trials[1], hit), "Refresh and replan", f"Action {hit}   ·   Reward 1"),
    ]
    canvas = Image.new("RGB", (1208, 454), PAPER)
    label(canvas, (15, 11), title, 28, True)
    label(canvas, (15, 50), sub, 18, color=MUTED)
    for i, (frame, phase, caption) in enumerate(captures):
        x = 14 + 300*i
        camera(canvas, (x, 84, 280, 280), frame)
        label(canvas, (x, 377), phase, 20, True)
        label(canvas, (x, 414), caption, 16, color=MUTED)
    canvas.save(args.output / "moving-button.png")


def native_trash(args):
    path = args.episode
    row = json.loads((path / "episode.json").read_text())
    if row["task"] != "PutRubbishInBin" or row["status"] != "completed":
        raise ValueError("Expected a completed native PutRubbishInBin episode")
    frames = action_frames(path / "action_keyframes.gif")
    actions = [json.loads(line) for line in (path / "actions.jsonl").read_text().splitlines()]
    if len(frames) != len(actions) + 1:
        raise ValueError("GIF and action log disagree on length")
    grasp = next(i for i, a in enumerate(actions, 1) if a["action"][-1] == 0)
    hit = next(i for i, a in enumerate(actions, 1) if a["reward"])
    title = "RLBench  /  Put rubbish in bin"
    sub = f"Native task   ·   {row['model']}   ·   Seed {row['seed']}   ·   Front camera"
    with Image.open(path / "final.png") as final:
        final_view = final.convert("RGB")
    end_state = "Task succeeded" if row["final_success"] else "Task failed"

    def panel(img, phase):
        frame = Image.new("RGB", (614, 552), PAPER)
        label(frame, (16, 10), title, 25, True)
        label(frame, (16, 46), sub, 15, color=MUTED)
        camera(frame, (16, 79, 582, 382), img)
        label(frame, (16, 476), phase, 19, True)
        label(frame, (16, 513), "Scene objects   ·   Black bin, gray rubbish and two tomatoes", 16, color=MUTED)
        return frame

    def sequence():
        yield panel(frames[0], "Initial state")
        for j, action in enumerate(actions, 1):
            yield panel(frames[j], f"Action {j}   ·   Task reward {int(action['reward'])}")
        yield from [panel(final_view, f"Final observation   ·   {end_state}")] * 5
    movie(args.output / "native-rubbish.mp4", sequence(), 5)
    shots = [(frames[0], "Initial scene", "Bin, rubbish and two tomatoes"),
             (frames[grasp], "Gripper closes", f"Action {grasp}"),
             (frames[hit], "Rubbish reaches bin", f"Action {hit}   ·   Reward 1"),
             (final_view, "Final observation", end_state)]
    sheet = Image.new("RGB", (1210, 452), PAPER)
    label(sheet, (16, 10), title, 28, True)
    label(sheet, (16, 48), sub, 18, color=MUTED)
    for n, (img, phase, desc) in enumerate(shots):
        x = 15 + n*300
        camera(sheet, (x, 85, 280, 280), img)
        label(sheet, (x, 378), phase, 20, True)
        label(sheet, (x, 413), desc, 16, color=MUTED)
    sheet.save(args.output / "native-rubbish.png")


def summary(args):
    """Summarize every paired episode and retain one machine-readable row per trial."""
    records = {}
    for path in sorted(args.run.glob("*/*/seed-*/episode.json")):
        row = json.loads(path.read_text())
        key = (row["condition"], row["method"], row["seed"])
        if key in records:
            raise ValueError(f"Duplicate trial: {key}")
        records[key] = row
    if not records:
        raise ValueError(f"No episode JSON found under {args.run}")
    protocol = json.loads((args.run / "protocol.json").read_text())
    conditions, methods, seeds = (protocol[k] for k in ("conditions", "methods", "seeds"))
    expected = {(c, m, s) for c in conditions for m in methods for s in seeds}
    if set(records) != expected:
        raise ValueError(f"Trial files disagree with protocol. Missing {expected - set(records)}, "
                         f"unexpected {set(records) - expected}")
    matched_scenes = {}
    for (_, _, seed), row in records.items():
        if row.get("goal") is None:
            continue
        signature = [row["goal"], row["obstacle_final"], row["start"]]
        previous = matched_scenes.setdefault(seed, signature)
        if any(math.dist(a, b) > 0.001 for a, b in zip(previous, signature)):
            raise ValueError(f"Seed {seed} has different scene geometry between methods")
    columns = ["condition", "method", "seed", "status", "success", "arm_collision", "final_distance_m",
               "goal_tolerance_m", "step_count", "timestep_s", "replan_seconds",
               "nominal_tip_clearance_m", "accepted_draw", "collision_links", "planning_failure"]
    with (args.output / "trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records.values())
    lines = ["# Controlled reach experiment", "",
             f"The simulator ran {len(records)} trials with matched seeds {seeds}. "
             "Each cell includes every trial with that condition and method.", "",
             "Success requires reaching within 35 mm of the target without arm–obstacle "
             "contact or planning failure. Collision counts use completed trials with an observed "
             "contact flag. Error and planning time are medians over available measurements. "
             "Planning time covers the replanning call after a pause.", "",
             "| Condition | Method | Success | Arm collision | Median final error | Median planning time | Errors or timeouts |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for condition in conditions:
        for method in methods:
            rows = [records[condition, method, seed] for seed in seeds]
            completed = [r for r in rows if r["status"] == "completed"]
            successes = sum(r["success"] for r in completed)
            observed = [r for r in completed if r.get("arm_collision") is not None]
            collisions = sum(r["arm_collision"] for r in observed)
            errors = [1000*r["final_distance_m"] for r in completed if r.get("final_distance_m") is not None]
            timings = [r["replan_seconds"] for r in completed if r.get("replan_seconds")]
            error = f"{statistics.median(errors):.1f} mm" if errors else "—"
            timing = f"{statistics.median(timings):.2f} s" if timings else "—"
            lines.append(f"| {CONDITIONS.get(condition, condition)} | {LABELS.get(method, method)} | "
                         f"{successes}/{len(rows)} | {collisions}/{len(observed)} | {error} | {timing} | "
                         f"{len(rows)-len(completed)} |")
    lines.extend(["", "[Per-trial measurements (CSV)](trials.csv)", ""])
    (args.output / "measurements.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    before = sub.add_parser("baseline", help="Render the recorded transient-success lid trial")
    before.add_argument("episode", type=Path)
    after = sub.add_parser("dynamic", help="Render matched trials from camera captures")
    after.add_argument("run", type=Path)
    after.add_argument("--condition", default="obstacle")
    after.add_argument("--seed", type=int, default=0)
    after.add_argument("--methods", nargs="+", default=["resume", "standard", "replan"])
    after.add_argument("--fps", type=int, default=10)
    metrics = sub.add_parser("summary", help="Summarize the complete paired trial grid")
    metrics.add_argument("run", type=Path)
    btn = sub.add_parser("button", help="Render a matched pair of moving-button trials")
    btn.add_argument("resume", type=Path)
    btn.add_argument("refresh", type=Path)
    trash = sub.add_parser("trash", help="Render a completed native rubbish trial")
    trash.add_argument("episode", type=Path)
    for subcommand in (before, after, metrics, btn, trash):
        subcommand.add_argument("--output", type=Path, default=Path("reports/dynamic-media"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    {"baseline": baseline, "dynamic": dynamic, "summary": summary, "button": button, "trash": native_trash}[args.mode](args)


if __name__ == "__main__":
    main()
