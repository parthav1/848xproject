"""Export one matched SPARK frontier pilot using recorded scores, traces and API receipts."""

import argparse
from bisect import bisect_right
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont

MODEL = "gpt-6.2-sol"
PREFIX = "spark-libero-v1/"
ARMS = ("stock", "adapted")
LABELS = {"stock":"Stock SPARK", "adapted":"SPARK + IoU dedupe and push servo"}


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def accounting(ledger, label):
    uri = ledger.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        rows = list(db.execute("SELECT * FROM calls ORDER BY started,id"))
    totals = {}
    calls = []
    groups = {}
    for row in rows:
        if row["run"].startswith(PREFIX):
            key = (row["run"][len(PREFIX):], row["episode"], row["state"])
            group = groups.setdefault(key, [0, 0])
            group[0] += 1
            group[1] += row["amount_nano"]
    for name in ("project", "spark_pilot", "selected_run"):
        if name == "project":
            group = rows
        elif name == "spark_pilot":
            group = [r for r in rows if r["run"].startswith(PREFIX)]
        else:
            group = [r for r in rows if r["run"].startswith(PREFIX+label+"/")]
            for r in group:
                usage = json.loads(r["usage"]) if r["usage"] else None
                calls.append(dict(id=r["id"], run=r["run"], purpose=r["episode"], model=r["model"],
                                  state=r["state"], amount_nanodollars=r["amount_nano"], usage=usage,
                                  response_id=r["response_id"], request_sha256=r["prompt_sha256"]))
        totals[name] = {"metered_usd":sum(r["amount_nano"] for r in group if r["state"]=="metered")/1e9,
                        "upper_bound_usd":sum(r["amount_nano"] for r in group if r["state"]=="upper_bound")/1e9,
                        "reserved_usd":sum(r["amount_nano"] for r in group if r["state"]=="reserved")/1e9,
                        "rows_by_status":dict(Counter(r["state"] for r in group))}
    totals["all_spark_runs_by_purpose"] = [
        dict(run=run, purpose=purpose, state=state, calls=count, usd=amount/1e9)
        for (run,purpose,state),(count,amount) in sorted(groups.items())]
    return totals, calls


def load_arm(run, arm, calls):
    result_path = run / arm / "goal.json"
    data = json.loads(result_path.read_text())
    details = data["perturbations"]["task"]["task_details"]
    if len(details) != 1:
        raise ValueError(f"Expected one task under {result_path}")
    task = details[0]
    if len(task.get("trial_meta", [])) != 1 or len(task.get("trials", [])) != 1:
        raise ValueError(f"Expected one completed trial record under {result_path}")
    meta = task["trial_meta"][0]
    if type(meta.get("success")) is not bool or meta["success"] != task["trials"][0]:
        raise ValueError(f"Terminal score disagreement under {result_path}")
    target = PREFIX+run.name+"/"+arm
    receipts = [r for r in calls if r["run"]==target]
    if (meta.get("planner") != "openai_frontier:"+MODEL or not any(
            r["response_id"] and r["model"]==MODEL and r["state"] in {"metered","upper_bound"} for r in receipts)):
        raise ValueError(f"{arm} missing confirmed frontier planner and matching API receipt")
    state = task["trial_offset"] + meta["trial"]
    trace = run / arm / "trace" / f"T{state}.npz"
    with np.load(trace, allow_pickle=False) as record:
        info = json.loads(record["info"].item())
    frames = {int(f.stem):f for f in sorted(trace.with_suffix("").glob("*.jpg"))}
    if not frames or info.get("sample_error"):
        raise ValueError(f"Missing/incomplete camera trace in {trace}")
    subtotals = []
    for purpose in sorted({r["purpose"] for r in receipts}):
        selected = [r for r in receipts if r["purpose"]==purpose]
        subtotals.append({"purpose":purpose, "rows_by_status":dict(Counter(r["state"] for r in selected)),
                          "metered_usd":sum(r["amount_nanodollars"] for r in selected if r["state"]=="metered")/1e9,
                          "upper_bound_usd":sum(r["amount_nanodollars"] for r in selected if r["state"]=="upper_bound")/1e9,
                          "reserved_usd":sum(r["amount_nanodollars"] for r in selected if r["state"]=="reserved")/1e9})
    metrics = {k:meta[k] for k in ("t_wall_s","sim_steps","sim_time_s","n_llm_calls","n_detect_calls",
                                    "n_sam3_prompts","t_perception_s","t_plan_s","tree_ok","error") if k in meta}
    summary = dict(arm=arm, planner=meta["planner"], task_id=task["task_id"], instruction=task["instruction"],
                   task_name=task["task_name"], state=state, terminal_success=meta["success"],
                   metrics=metrics, generated_plan_yaml=meta.get("bt_yaml"),
                   executed_actions=[{k:e[k] for k in ("i","type","label","step0","step1","ok") if k in e}
                                     for e in meta.get("step_events",[])],
                   tree_runs=meta.get("tree_runs",[]), trace_notes=info["notes"], sampled_images=len(frames),
                   final_image_control_step=max(frames), final_simulator_step=info["final_timestep"],
                   costs_by_purpose=subtotals, score_source=str(result_path), score_sha256=hash_file(result_path),
                   trace_source=str(trace), trace_sha256=hash_file(trace),
                   last_image_sha256=hash_file(frames[max(frames)]))
    return summary, frames, info


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def render_panels(run, summaries, frames, out):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Load the ffmpeg module before rendering")
    steps = [sorted(x) for x in frames]
    with Image.open(frames[0][steps[0][0]]) as pic:
        side_w, side_h = pic.size
    # Keep both native camera views in each panel. Use nearest preceding sample
    # on a common simulation-step clock; explicitly mark a shorter finished run.
    width = max(480, min(680, side_w))
    height = int(side_h*width/side_w)
    canvas = (2*width, (height+156+1)//2*2)

    def paired_frame(step):
        img = Image.new("RGB", canvas, (18,26,37))
        draw = ImageDraw.Draw(img)
        draw.text((12,7), f"LIBERO-PRO Goal   |   task {summaries[0]['task_id']}   |   initial state {summaries[0]['state']}",
                  fill="white", font=font(19))
        title = textwrap.fill(summaries[0]["instruction"], width=max(45, canvas[0]//10))
        draw.text((12,35),title,fill=(211,224,235),font=font(16))
        for i, arm in enumerate(ARMS):
            x = i*width
            idx = bisect_right(steps[i],step)-1
            if idx < 0:
                draw.text((x+12,110),"Awaiting first camera sample",font=font(15),fill="white")
                continue
            actual = steps[i][idx]
            with Image.open(frames[i][actual]) as pic:
                img.paste(pic.convert("RGB").resize((width,height), Image.Resampling.LANCZOS),(x,95))
            draw.text((x+10,68),LABELS[arm],fill=(153,221,234),font=font(17))
            tag = f"Recorded step {actual}"
            if actual==steps[i][-1]:
                tag += "   |   last frame   |   task " + ("succeeded" if summaries[i]["terminal_success"] else "failed")
            draw.text((x+10,102+height),tag,fill="white",font=font(15))
        draw.text((10,131+height),"Camera views within each panel: external and wrist. Playback synchronized by simulator control step.",
                  fill=(184,197,207),font=font(13))
        return img

    first, last = min(k[0] for k in steps), max(k[-1] for k in steps)
    # Keep at most 20 seconds at 12 fps, preserving the final recorded sample.
    timeline = np.unique(np.r_[np.linspace(first,last,min(240,max(len(k) for k in steps)),dtype=int),last]).tolist()
    paired_frame(last).save(out/"last-recorded-frames.png")
    video = out/"comparison.mp4"
    with subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
                           "-s",f"{canvas[0]}x{canvas[1]}","-r","12","-i","pipe:0","-an","-c:v","libx264",
                           "-pix_fmt","yuv420p","-crf","23","-movflags","+faststart",str(video)],
                          stdin=subprocess.PIPE) as encoder:
        for step in timeline:
            encoder.stdin.write(paired_frame(step).tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed to encode the paired episode")
    return {"image":"last-recorded-frames.png","video":"comparison.mp4","fps":12,
            "frames":len(timeline),"start_control_step":first,"last_control_step":last}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/frontier_pilot"))
    parser.add_argument("--ledger", type=Path, default=Path("runs/frontier_costs.sqlite"))
    args = parser.parse_args()
    if not all((args.run/arm/"goal.json").is_file() for arm in ARMS):
        parser.error("Both simulator result files are required")
    totals, calls = accounting(args.ledger, args.run.name)
    summaries, frames, infos = zip(*(load_arm(args.run, arm, calls) for arm in ARMS))
    if any(summaries[0][field] != summaries[1][field] for field in ("task_id","state","instruction","task_name")):
        raise ValueError("The two arms did not run the same task and initial-state ID")
    if infos[0]["body_names"] != infos[1]["body_names"] or not np.allclose(
            infos[0]["initial_bodies"],infos[1]["initial_bodies"],atol=1e-5,rtol=0):
        raise ValueError("Recorded initial free-object positions differ between arms")
    args.output.mkdir(parents=True, exist_ok=True)
    media = render_panels(args.run, summaries, frames, args.output)
    summary = dict(run=args.run.name, generated_utc=datetime.now(timezone.utc).isoformat(),
                   source_ledger=str(args.ledger), cumulative_as_of_export=totals,
                   arms=summaries, media=media)
    (args.output/"paired-summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    (args.output/"run-api-receipts.json").write_text(json.dumps(calls,indent=2)+"\n")
    print(json.dumps({"result_dir":str(args.output),"terminal_success":{s["arm"]:s["terminal_success"] for s in summaries},
                      "costs":totals, "media":media}, indent=2))


if __name__ == "__main__":
    main()
