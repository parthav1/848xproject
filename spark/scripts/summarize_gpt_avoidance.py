"""Audit paired GPT avoidance episodes. Run from the project root after the Slurm jobs finish."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PREFIX = "spark-avoidance-v1/"
MODEL = "gpt-6.2-sol"
PLANNER = "openai_frontier:" + MODEL
ARMS = ("base", "avoid")
MEASURED = {"scored_gpt", "model_plan_failure", "perception_failure"}
STANDARD_TASKS = (1, 2, 8, 9)
KEY = re.compile(r"^(standard|clutter)/(base|avoid)/task(\d+)/state(\d+)$")


def read_receipts(ledger: Path) -> tuple[list[dict], dict]:
    """Snapshot every call, including rejected requests and unresolved reservations."""
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        totals = dict(db.execute("SELECT state,SUM(amount_nano) FROM calls GROUP BY state"))
        records = db.execute("SELECT * FROM calls WHERE run LIKE ? ORDER BY started,id", (PREFIX + "%",)).fetchall()
    calls = []
    for record in records:
        usage = json.loads(record["usage"]) if record["usage"] else {}
        usage = usage or {}
        details = usage.get("input_tokens_details") or {}
        calls.append(dict(run=record["run"][len(PREFIX):], purpose=record["episode"], model=record["model"],
                          state=record["state"], input_tokens=usage.get("input_tokens"),
                          cached_tokens=details.get("cached_tokens"), cache_write_tokens=details.get("cache_write_tokens"),
                          output_tokens=usage.get("output_tokens"), amount_nanodollars=record["amount_nano"],
                          response_id=record["response_id"], request_sha256=record["prompt_sha256"]))
    return calls, {k: v / 1e9 for k, v in totals.items()}


def straight_line_check(folder: Path, moves: list[dict]) -> tuple[int, int, str]:
    """Check 200 samples along the requested direct line for matched, in-grid, path-found maps."""
    remaining = [m for m in moves if m["path_found"]]
    in_grid = hits = 0
    examples = []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as record:
            move = json.loads(record["info"].item())["record"]
            if move not in remaining:
                continue
            remaining.remove(move)
            start, end = np.array(move["start"]), np.array(move["target"])
            points = np.linspace(start, end, 200)
            voxels = np.floor((points - record["origin"]) / record["voxel_size"]).astype(int)
            blocked = record["blocked"]
            if np.all((voxels >= 0) & (voxels < blocked.shape)):
                in_grid += 1
                intersects = bool(blocked[tuple(voxels.T)].any())
                hits += int(intersects)
                picture = path.with_suffix(".png")
                if picture.is_file():
                    examples.append((not intersects, moves.index(move), str(picture)))
    return in_grid, hits, min(examples)[2] if examples else ""


def inspect_episode(path: Path, root: Path, receipts: list[dict]) -> dict:
    """Verify one result against its requested state, planner logs and API receipts."""
    suffix = path.parent.relative_to(root).as_posix()
    match = KEY.fullmatch(suffix)
    if not match:
        raise ValueError(f"Unrecognized result directory {suffix}")
    scene, arm, task_s, state_s = match.groups()
    task, state = int(task_s), int(state_s)
    raw = path.read_bytes()
    result = json.loads(raw)
    details = result["perturbations"]["task"]["task_details"]
    if result["suite"] != "goal" or result["num_trials"] != 1 or len(details) != 1:
        raise ValueError(f"Expected a single LIBERO-PRO goal/task episode in {path}")
    d = details[0]
    if bool(result.get("avoidance_distractor")) != (scene == "clutter"):
        raise ValueError(f"Scene metadata disagrees with the directory in {path}")
    if d["task_id"] != task or d["trial_offset"] != state or result["trial_offset"] != state:
        raise ValueError(f"Path disagrees with simulator task/state in {path}")
    trials = d.get("trial_meta", [])
    if len(trials) > 1:
        raise ValueError(f"Multiple episodes in {path}")
    m = trials[0] if trials else {}
    score = m.get("success")
    if m and (m.get("trial") != 0 or type(score) is not bool or d["trials"] != [score] or d["success_rate"] != int(score)):
        raise ValueError(f"Invalid trial index or conflicting simulator scores in {path}")
    error = d.get("error") or m.get("error") or ""
    log_path = path.with_name("log.txt")
    log = log_path.read_text(errors="replace") if log_path.is_file() else None
    plan_calls = [r for r in receipts if r["purpose"] == "bt_generation" and r["response_id"]
                  and r["model"] == MODEL and r["state"] in {"metered", "upper_bound"}]
    planner = m.get("planner", "")
    if m and any(t.get("planner") != PLANNER for t in m.get("bt_yaml_recovery", [])):
        raise ValueError(f"Unexpected recovery planner in {path}")
    if error and "terminated episode" not in error:
        status = "runner_error"
    elif planner == PLANNER and m.get("bt_yaml") and plan_calls:
        status = "scored_gpt"
    elif not planner and not score and plan_calls and m:
        status = "model_plan_failure"
    elif not planner and not score and m and not receipts and m.get("n_detect_calls", 0) and not m.get("n_llm_calls", 0):
        status = "perception_failure"
    else:
        status = "unverified"
    nodes = m.get("avoidance", [])
    maps = m.get("avoidance_maps", [])
    found = [move for move in nodes if move["path_found"]]
    clearance = [move["min_clearance"] for move in found if move.get("min_clearance") is not None]
    aborts = m.get("scene_aborts", []) + [m.get("scene_abort") or {}]
    reasons = Counter(move["reason"] for move in nodes if not move["path_found"])
    if arm == "base" and (maps or nodes):
        raise ValueError(f"Avoidance unexpectedly active for base in {path}")
    in_grid, hits, example = straight_line_check(path.parent / "maps", nodes)
    fixture = m.get("distractor", {})
    if status in MEASURED and (scene == "clutter") != bool(fixture):
        raise ValueError(f"Missing or unexpected physical-contact telemetry in {path}")
    contact_steps = fixture.get("robot_bottle_contact_steps")
    if fixture:
        if not 0 <= contact_steps <= fixture["observed_control_steps"]:
            raise ValueError(f"Invalid robot–bottle contact count in {path}")
        xy_shift = np.linalg.norm(np.subtract(fixture["bottle_final_m"][:2], fixture["bottle_start_m"][:2]))
    return dict(scene=scene, task=task, state=state, arm=arm, instruction=d["instruction"],
                success=score, status=status, planner=planner, error=error,
                verify_block_rejected=("rejecting the whole verify block" in log) if log is not None else None,
                verify_boolean_predicate_warning=("unknown pred True" in log) if log is not None else None,
                sim_steps=m.get("sim_steps"), t_wall_s=m.get("t_wall_s"),
                llm_calls=m.get("n_llm_calls"), gpt_plan_receipts=len(plan_calls),
                gpt_plan_models=json.dumps(sorted({r["model"] for r in plan_calls})),
                gpt_plan_response_ids=json.dumps([r["response_id"] for r in plan_calls]),
                map_builds=sum("error" not in rec for rec in maps),
                map_build_errors=sum("error" in rec for rec in maps), path_calls=len(nodes), paths_found=len(found),
                no_path_aborts=sum(event.get("reason") == "no_path" for event in aborts),
                outside_workspace_direct=reasons["no_path: goal_outside_workspace"],
                path_failures=json.dumps(reasons, sort_keys=True), min_planned_clearance_m=min(clearance, default=None),
                found_paths_with_in_grid_direct_line=in_grid, direct_lines_touching_blocked_voxels=hits,
                example_map=example,
                contact_observed_steps=fixture.get("observed_control_steps"), robot_bottle_contact_steps=contact_steps,
                any_robot_bottle_contact=(contact_steps > 0) if contact_steps is not None else None,
                first_contact_step=fixture.get("first_contact_step"),
                bottle_final_xy_displacement_cm=round(xy_shift * 100, 3) if fixture else None,
                bottle_max_3d_displacement_cm=round(fixture["max_displacement_m"] * 100, 3) if fixture else None,
                bottle_start_m=json.dumps(fixture["bottle_start_m"]) if fixture else "",
                plate_start_m=json.dumps(fixture["plate_start_m"]) if fixture else "",
                metered_usd=sum(r["amount_nanodollars"] for r in receipts if r["state"] == "metered") / 1e9,
                raw=str(path), sha256=hashlib.sha256(raw).hexdigest())


def paired_summary(rows: list[dict]) -> dict:
    groups = defaultdict(dict)
    for row in rows:
        groups[row["scene"],row["task"],row["state"]][row["arm"]] = row
    output = {}
    for scene in sorted({key[0] for key in groups}):
        by_task = {}
        for task in sorted({key[1] for key in groups if key[0] == scene}):
            pairs = [arms for (s,t,_),arms in groups.items()
                     if s == scene and t == task and set(arms) == set(ARMS)
                     and all(r["status"] in MEASURED for r in arms.values())]
            for arms in pairs:
                if arms["base"]["instruction"] != arms["avoid"]["instruction"]:
                    raise ValueError("Task instructions differ between arms")
                if scene == "clutter":
                    for field in ("bottle_start_m", "plate_start_m"):
                        if not np.allclose(json.loads(arms["base"][field]), json.loads(arms["avoid"][field]), atol=1e-5, rtol=0):
                            raise ValueError(f"Different {field} in paired clutter state {arms['base']['state']}")
            tally = Counter((p["base"]["success"],p["avoid"]["success"]) for p in pairs)
            by_task[task] = dict(pairs=len(pairs), both=tally[True,True], base_only=tally[True,False],
                                 avoid_only=tally[False,True], neither=tally[False,False])
            if scene == "clutter":
                by_task[task]["paired_bottle_contact"] = {
                    arm: dict(episodes_with_contact=sum(p[arm]["any_robot_bottle_contact"] for p in pairs),
                              contact_steps=sum(p[arm]["robot_bottle_contact_steps"] for p in pairs),
                              observed_steps=sum(p[arm]["contact_observed_steps"] for p in pairs))
                    for arm in ARMS}
        output[scene] = by_task
    return output


def write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def sample_media(rows: list[dict], out: Path) -> dict | None:
    """Use the first eligible paired trace in scene/task/state order, without filtering on success."""
    from PIL import ImageOps
    for row in sorted(rows, key=lambda r: (r["scene"] != "clutter", r["task"], r["state"])):
        if row["arm"] != "avoid" or row["status"] != "scored_gpt":
            continue
        folder = Path(row["raw"]).parent
        base = next((r for r in rows if r["arm"] == "base" and r["status"] == "scored_gpt"
                     and (r["scene"], r["task"], r["state"]) == (row["scene"], row["task"], row["state"])), None)
        if not base or not row["example_map"]:
            continue
        frame_sets = []
        trace_info = []
        bowl_distances_cm = {}
        for r in (base,row):
            stem = Path(r["raw"]).parent / "trace" / f"T{r['state']}"
            frames = {int(p.stem):p for p in sorted(stem.glob("*.jpg"))}
            if not frames or not stem.with_suffix(".npz").is_file():
                break
            with np.load(stem.with_suffix(".npz"), allow_pickle=False) as f:
                trace_info.append(json.loads(f["info"].item()))
            frame_sets.append(frames)
            if row["scene"] == "standard" and row["task"] == 2:
                detail = json.loads(Path(r["raw"]).read_text())["perturbations"]["task"]["task_details"][0]
                bodies = detail["trial_meta"][0]["terminal_state"]["bodies"]
                delta = np.subtract(bodies["wine_bottle_1_main"][:2], bodies["akita_black_bowl_1_main"][:2])
                bowl_distances_cm[r["arm"]] = round(float(np.linalg.norm(delta)) * 100, 2)
        if len(frame_sets) != 2:
            continue
        a,b = trace_info
        if a.get("sample_error") or b.get("sample_error"):
            continue
        if a["body_names"] != b["body_names"] or not np.allclose(a["initial_bodies"],b["initial_bodies"],atol=1e-5,rtol=0):
            raise ValueError(f"Initial body positions differ in paired traces for {folder}")
        png = Path(row["example_map"])
        shutil.copyfile(png, out / "map.png")
        steps = [sorted(f) for f in frame_sets]
        times = np.linspace(min(s[0] for s in steps),max(s[-1] for s in steps),min(200,len(set.union(*(set(s) for s in steps)))),dtype=int)
        width,height = 960,486
        font = ImageFont.truetype("DejaVuSans.ttf",18)
        small = ImageFont.truetype("DejaVuSans.ttf",15)
        video = out / "comparison.mp4"
        command = ["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{width}x{height}",
                   "-r","12","-i","pipe:0","-c:v","libx264","-crf","23","-pix_fmt","yuv420p","-movflags","+faststart",str(video)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for step in times:
                canvas = Image.new("RGB",(width,height),"#17242e")
                draw = ImageDraw.Draw(canvas)
                draw.text((10,6),f"LIBERO-PRO Goal  |  {row['scene']}  |  task {row['task']}  |  state {row['state']}",font=small)
                draw.text((10,28),row["instruction"],font=font)
                for i,(frames,r,s) in enumerate(zip(frame_sets,(base,row),steps)):
                    x = i*480
                    draw.text((x+10,58),("SPARK baseline","SPARK + voxel avoidance")[i],font=small,fill="#a6dce2")
                    index = bisect_right(s,step) - 1
                    if index < 0:
                        continue
                    stamp = s[index]
                    with Image.open(frames[stamp]) as im:
                        external = im.crop((0,0,im.width//2,im.height))
                        canvas.paste(ImageOps.contain(external,(480,360)),(x,80))
                    label = f"Step {stamp}"
                    if stamp == s[-1]:
                        label += "  |  final recorded frame  |  " + ("passed" if r["success"] else "failed")
                    draw.text((x+10,439),label,font=small)
                    if stamp == s[-1] and r["robot_bottle_contact_steps"] is not None:
                        draw.text((x+10,460),f"Bottle contact on {r['robot_bottle_contact_steps']} of {r['contact_observed_steps']} sampled steps",font=small,fill="#a6dce2")
                    if stamp == s[-1] and bowl_distances_cm:
                        draw.text((x+10,460),f"Bottle–bowl XY distance {bowl_distances_cm[r['arm']]:.2f} cm  |  limit < 3 cm",
                                  font=small, fill="#a6dce2")
                pixels = canvas.tobytes()
                encoder.stdin.write(pixels)
            for _ in range(12):
                encoder.stdin.write(pixels)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Could not encode the recorded traces")
        return dict(scene=row["scene"],task=row["task"],state=row["state"],map_source=str(png),
                    map="map.png",video=video.name,
                    **({"bottle_bowl_final_xy_distance_cm":bowl_distances_cm} if bowl_distances_cm else {}),
                    selection="First scored pair by task ID and state with matched trace starts and a saved in-grid map, preferring clutter. Within that episode use the earliest found path whose direct line hit an inflated blocked voxel, else the earliest found path. Independent of terminal scores.")
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/avoidance-gpt-v1"))
    parser.add_argument("--ledger", type=Path, default=Path("runs/frontier_costs.sqlite"))
    parser.add_argument("--output", type=Path, default=Path("results/avoidance-gpt"))
    parser.add_argument("--media", action="store_true", help="Also render one actual trace pair (requires ffmpeg)")
    args = parser.parse_args()
    paths = sorted(args.run.glob("*/*/task*/state*/goal.json"))
    if not paths:
        parser.error("No completed simulator goal.json files found")
    calls, project_costs = read_receipts(args.ledger)
    by_run = defaultdict(list)
    for call in calls:
        by_run[call["run"]].append(call)
    rows = [inspect_episode(p,args.run,by_run[p.parent.relative_to(args.run).as_posix()]) for p in paths]
    rows.sort(key=lambda r:(r["scene"] != "standard",r["task"],r["state"],r["arm"]))
    expected = {("standard", t, s, a) for t in STANDARD_TASKS for s in range(5) for a in ARMS}
    observed = {(r["scene"],r["task"],r["state"],r["arm"]) for r in rows}
    budget = Counter()
    for call in calls:
        budget[call["state"]] += call["amount_nanodollars"]
    by_task = paired_summary(rows)
    scene_totals = {}
    for scene, tasks in by_task.items():
        tally = {field: sum(x[field] for x in tasks.values())
                 for field in ("pairs", "both", "base_only", "avoid_only", "neither")}
        tally["base_successes"] = tally["base_only"] + tally["both"]
        tally["avoid_successes"] = tally["avoid_only"] + tally["both"]
        scene_totals[scene] = tally
    summary = dict(standard_expected=len(expected),standard_missing=sorted(expected - observed),
                   experiment=dict(project_branch="Spark-Voxel-Avoidance-Map",
                                   project_base="fb22a598484fc4a54e2de5d8d9820ccfabf2dcf9",
                                   upstream_spark="7940daab808584e2a74176f7a15c1f1acd48bdb1",
                                   model=MODEL, provider="OpenAI Responses",
                                   suite="LIBERO-PRO Goal", perturbation="task",
                                   launcher="spark/slurm/avoidance_ab.sbatch", run_wrapper="spark/scripts/run_avoidance.sh"),
                   source_sha256_at_export={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (
                       "spark/slurm/avoidance_ab.sbatch","spark/scripts/run_avoidance.sh",
                       "spark/src/spark_bench/frontier_openai.py","spark/src/spark_bench/fair/avoidance_distractor.py",
                       "spark/src/spark_bench/libero_pro/avoidance/map_builder.py",
                       "spark/src/spark_bench/libero_pro/avoidance/path_planner.py",
                       "spark/src/spark_bench/libero_pro/avoidance/executor_hook.py",
                       "spark/src/spark_bench/libero_pro/executor.py")},
                   statuses=dict(Counter(r["status"] for r in rows)), paired_totals=scene_totals, pairs_by_scene_task=by_task,
                   episodes_with_verify_block_rejection={
                       scene:{arm:sum(r["verify_block_rejected"] is True for r in rows if r["scene"]==scene and r["arm"]==arm)
                              for arm in ARMS} for scene in by_task},
                   mechanism_by_scene={scene:{key:sum(r[key] for r in rows if r["scene"]==scene and r["arm"]=="avoid")
                       for key in ("map_builds","map_build_errors","path_calls","paths_found","no_path_aborts",
                                   "outside_workspace_direct","found_paths_with_in_grid_direct_line","direct_lines_touching_blocked_voxels")}
                       for scene in sorted({r["scene"] for r in rows})},
                   other_direct_bypasses="Not instrumented for explicit direct/avoid:none and missing-map transits.",
                   direct_line_test="200 equally spaced XYZ samples from saved start to requested target; denominator includes path-found nodes with matching saved grids and entirely in-grid samples. A hit indicates the inflated map rejected at least one sample.",
                   avoidance_ledger_usd={k:v/1e9 for k,v in budget.items()}, project_ledger_usd=project_costs,
                   captured_ledger_calls=len(calls))
    args.output.mkdir(parents=True,exist_ok=True)
    write_csv(args.output / "episodes.csv",rows)
    normalized = []
    for call in calls:
        item = call.copy()
        item["billing_status"] = item.pop("state")
        item["usd"] = item["amount_nanodollars"] / 1e9
        normalized.append(item)
    write_csv(args.output / "api-usage.csv",normalized)
    if args.media:
        summary["media"] = sample_media(rows,args.output)
        if not summary["media"]:
            raise ValueError("No verified map and matched trace pair found")
        # This named illustration was selected after observing the outcome.
        example = [r for r in rows if (r["scene"], r["task"], r["state"]) == ("standard", 2, 4)]
        if len(example) == 2:
            directory = args.output / "bottle-bowl-example"
            directory.mkdir(exist_ok=True)
            clip = sample_media(example, directory)
            if clip:
                clip.update(map="bottle-bowl-example/map.png", video="bottle-bowl-example/comparison.mp4",
                            selection="Post-hoc illustration of a baseline failure and avoidance success with similar initial action trees.")
                summary["bottle_bowl_example"] = clip
    (args.output / "summary.json").write_text(json.dumps(summary,indent=2) + "\n")
    print(f"Exported {len(rows)} episode records and {len(calls)} ledger entries to {args.output}")


if __name__ == "__main__":
    main()
