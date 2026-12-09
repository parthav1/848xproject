"""Check one observation with the patched upstream LIBERO-PRO planner and parser.

Provide a fixture with a pre-action RGB image and/or keypoint labels. The
fixture's provenance is retained in the report and never sent to the model.
A local reply file exercises the same prompt, parser, and validators offline.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from spark_bench.libero_pro.planning.llm import plan_llm
from spark_core.bt_grammar import CONTROL_FLOW_TYPES
from spark_core.bt_validator import validate_bt_labels
from spark_core.planner import SPARKPlanner
from spark_core.util import walk_nodes


def read_scene(path):
    data = json.loads(path.read_text())
    labels = data["labels"]
    if not labels or len(labels) != len(set(labels)) or not all(isinstance(v, str) and v for v in labels):
        raise ValueError("Expected distinct, nonempty detection labels")
    detections = {}
    for label, det in data.get("detections", {}).items():
        if label not in labels or set(det) - {"confidence", "position_3d", "width_cm"}:
            raise ValueError(f"Malformed detection for {label}")
        detections[label] = SimpleNamespace(confidence=float(det["confidence"]),
                                             position_3d=det.get("position_3d"), width_cm=det.get("width_cm"))
    if not data.get("instruction") or not data.get("provenance"):
        raise ValueError("Missing instruction or provenance")
    picture = (path.parent / data["image"]).resolve() if data.get("image") else None
    return data, detections, picture


def run_case(fixture, reply_file=None):
    data, det_map, image_path = read_scene(fixture)
    labels = data["labels"]
    report = {"fixture": fixture.name, "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
              "instruction": data["instruction"], "labels": labels, "provenance": data["provenance"],
              "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest() if image_path else None,
              "mode": "offline_parser_check" if reply_file else "live_planner_check",
              "task_id": data.get("task_id"), "state": data.get("state"),
              "prompt_variant": os.getenv("SPARK_PROMPT", ""), "skillset": os.getenv("SPARK_SKILLSET","")}
    if data.get("frame_sha256") and data["frame_sha256"] != report["image_sha256"]:
        raise ValueError("Fixture image differs from the recorded pre-action frame")
    os.environ["SPARK_REQUIRE_PLANNER"] = "1"
    if reply_file:
        # Patch the transport boundary only. The actual program constructs the prompt,
        # extracts YAML from the reply, parses it and sanitizes its extension fields.
        transport = patch.object(SPARKPlanner, "generate", return_value=reply_file.read_text())
    else:
        if os.getenv("SPARK_LLM_BACKEND") != "openai_frontier" or not os.getenv("SPARK_LLM_MODEL"):
            raise ValueError("Set SPARK_LLM_BACKEND=openai_frontier and SPARK_LLM_MODEL for a live run")
        transport = nullcontext()
    with transport, Image.open(image_path) if image_path else nullcontext(None) as img:
        score = plan_llm(data["instruction"], labels, det_map=det_map,
                         rgb_image=img.convert("RGB") if img else None, no_bddl_hints=True)
    report["score"] = score
    if not score or score.get("__planner") == "scripted":
        report.update(valid_plan=False, issues=["Planner returned no model-generated tree"])
        return report
    corrections = score.get("label_corrections") or {}
    allowed = set(labels) | {dst for src,dst in corrections.items() if src in labels and isinstance(dst,str)}
    planner = SPARKPlanner()
    issues = planner.validate_score(score, keypoint_labels=list(allowed))
    _, bad_labels = validate_bt_labels(score, allowed)
    controls = set(CONTROL_FLOW_TYPES) | {"sequence", "parallel", "sync_barrier"}
    leaves = [node for _, node in walk_nodes(score.get("tree", {}))
              if node.get("type") and node["type"] not in controls and not node.get("children")]
    if not leaves:
        issues.append("No action leaves")
    report.update(valid_plan=not issues and not bad_labels, issues=issues, unknown_labels=bad_labels,
                  actions=[{"type":n["type"], "params":n.get("params",{})} for n in leaves])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reply-file", type=Path)
    mode.add_argument("--live", action="store_true", help="Request an actual frontier plan via the metered backend")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve a fresh result file before a potentially billed call.
    with args.output.open("x") as out:
        report = run_case(args.fixture, args.reply_file)
        json.dump(report, out, indent=2)
        out.write("\n")
    print(f"{report['mode']}: valid_plan={report['valid_plan']}, result={args.output}")
    return 0 if report["valid_plan"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
