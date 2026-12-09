"""Exercise real VoxPoser prompts; this is not an RLBench task benchmark."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "VoxPoser/src")]

from local_llm import chat_messages, extract_code, qwen_config, request_program


# Novel numeric variations of the upstream prompt demonstrations.
CASES = [
    ("front", "get_affordance_map", "a point 7cm in front of [30, 30, 30]", [37, 30, 30]),
    ("left", "get_affordance_map", "a point 6cm to the left of [30, 30, 30]", [30, 24, 30]),
    ("above", "get_affordance_map", "a point 8cm above [30, 30, 30]", [30, 30, 38]),
    ("avoid", "get_avoidance_map", "7cm around the bowl", "avoid"),
    ("open", "get_gripper_map", "open everywhere", 1),
    ("close", "get_gripper_map", "close everywhere", 0),
    ("speed", "get_velocity_map", "use 0.6 times the normal speed everywhere", 0.6),
    ("rotation", "get_rotation_map", "keep the current gripper rotation", None),
    ("object", "parse_query_obj", "blue block", None),
    ("compose", "composer", "move to 8cm above the blue block and avoid the bowl", None),
    ("plan", "planner", "place the blue block on the yellow block and avoid the bowl", None),
]


def evaluate_program(code: str, expected) -> bool:
    """Check a generated map in a synthetic 64-cube world with 1cm voxels.

    Used in a timeout-limited child process. Like upstream exec_safe, this is
    a code contract check, not a security sandbox.
    """
    import numpy as np
    from types import SimpleNamespace

    tree = ast.parse(extract_code(code))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("Private attribute access is not part of the map API")
    shape = (64, 64, 64)

    def parse_object(name):
        if name != "bowl":
            raise ValueError(f"Unexpected object query: {name}")
        return SimpleNamespace(position=np.array([30, 30, 30]),
                               aabb=np.array([[28, 28, 28], [32, 32, 32]]))

    def set_radius(voxel_map, voxel_xyz, radius_cm=0, value=1):
        # Same axis-aligned box convention as VoxPoser.set_voxel_by_radius.
        point = np.asarray(voxel_xyz, dtype=int)
        radius = int(radius_cm)
        slices = tuple(slice(max(0, int(p) - radius), min(64, int(p) + radius + 1))
                       for p in point)
        voxel_map[slices] = value
        return voxel_map

    scope = {
        "__builtins__": {"range": range, "len": len, "int": int, "float": float,
                         "min": min, "max": max, "abs": abs, "enumerate": enumerate},
        "np": np, "parse_query_obj": parse_object,
        "cm2index": lambda cm, direction: int(cm), "set_voxel_by_radius": set_radius,
        "get_empty_affordance_map": lambda: np.zeros(shape),
        "get_empty_avoidance_map": lambda: np.zeros(shape),
        "get_empty_gripper_map": lambda: np.ones(shape),
        "get_empty_velocity_map": lambda: np.ones(shape),
    }
    exec(compile(tree, "<model-program>", "exec"), scope)
    actual = np.asarray(scope["ret_val"])
    target = np.zeros(shape)
    if isinstance(expected, list):
        target[tuple(expected)] = 1
    elif expected == "avoid":
        target[23:38, 23:38, 23:38] = 1
    else:
        target.fill(expected)
    return actual.shape == shape and bool(np.allclose(actual, target))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/qwen-smoke")
    parser.add_argument("--prepare-only", action="store_true", help="Build prompts without inference")
    parser.add_argument("--evaluate-code", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.evaluate_code:
        data = json.loads(args.evaluate_code.read_text())
        return 0 if evaluate_program(data["code"], data["expected"]) else 1

    from arguments import load_config
    from LMP import LMP

    config = qwen_config(load_config(ROOT / "VoxPoser/src/configs/rlbench_config.yaml"))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Upstream DiskCache is relative to CWD; keep all generated data in the run.
    os.chdir(output)
    rows = []
    for case_id, name, query, expected in CASES:
        cfg = dict(config["lmp_config"]["lmps"][name], load_cache=False)
        lmp = LMP(name, cfg, {}, {})
        lmp._context = "objects = ['blue block', 'yellow block', 'bowl', 'table']"
        prompt, _ = lmp.build_prompt(query)
        row = {"id": case_id, "lmp": name, "query": query, "model": cfg["model"],
               "api_base": cfg["api_base"], "run": cfg["cache_namespace"],
               "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
               "messages": chat_messages(prompt), "semantic_checked": expected is not None,
               "temperature": cfg["temperature"], "max_tokens": cfg["max_tokens"],
               "stop": cfg["stop"], "seed": 0}
        if not args.prepare_only:
            start = time.perf_counter()
            row.update(syntax_pass=False, semantic_pass=None)
            try:
                result = request_program(cfg, prompt=prompt, model=cfg["model"],
                                         temperature=cfg["temperature"], max_tokens=cfg["max_tokens"],
                                         stop=cfg["stop"])
                row.update(result)
                row["latency_seconds"] = time.perf_counter() - start
                code = extract_code(result["content"])
                row["syntax_pass"] = True
                (output / f"{case_id}.py").write_text(code + "\n")
                if expected is not None:
                    fixture = output / f"{case_id}.json"
                    fixture.write_text(json.dumps({"code": code, "expected": expected}))
                    completed = subprocess.run(
                        [sys.executable, str(Path(__file__).resolve()), "--evaluate-code", str(fixture)],
                        capture_output=True, text=True, timeout=15,
                    )
                    row["semantic_pass"] = completed.returncode == 0
                    if completed.returncode:
                        row["semantic_error"] = completed.stderr[-2000:]
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                row["transport_error"] = isinstance(exc, (URLError, TimeoutError, ConnectionError))
                row.setdefault("latency_seconds", time.perf_counter() - start)
            print(f"{case_id}: syntax={row['syntax_pass']} semantics={row['semantic_pass']}", flush=True)
        rows.append(row)
        (output / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
        # A dead endpoint should fail once, not incur eleven request timeouts.
        if row.get("transport_error"):
            break
    summary = {"prepare_only": args.prepare_only, "cases": len(rows),
               "planned_cases": len(CASES),
               "syntax_pass": sum(row.get("syntax_pass", False) for row in rows),
               "semantic_pass": sum(row.get("semantic_pass") is True for row in rows),
               "semantic_cases": sum(expected is not None for _, _, _, expected in CASES)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Results: {output}")
    if args.prepare_only:
        return 0
    return 0 if len(rows) == len(CASES) and all(
        row.get("syntax_pass") and row.get("semantic_pass") is not False for row in rows
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
