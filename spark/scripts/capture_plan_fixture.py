"""Capture genuine pre-action LIBERO-PRO RGB and SPARK detections for planner isolation.

Uses the official state reset, the same eleven zero actions before planning,
fixed concept prompts, the policy's centroid/IoU deduplication and real SAM3.
No language call or manipulation action is made. State is used only for reset.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from spark_bench.fair.config import FairConfig
from spark_bench.fair.env import ProSuite, get_perturbation_suite, make_env
from spark_bench.libero_pro.perception import detect, noise
from spark_bench.libero_pro.perception.prompts import _dedupe_chosen, _score_variants

CONCEPTS = {0: ["bottom drawer handle", "bottom drawer", "drawer handle", "drawer"],
            5: ["cream cheese", "stove"]}


def capture(suite, task, state, output):
    folder = output / f"task{task}-state{state}"
    folder.mkdir(parents=True, exist_ok=False)
    cfg = FairConfig(suite="goal", perturbation="task", no_bddl_hints=True, adaptive_prompts=True)
    instruction = suite.get_task(task).language
    cfg._current_instruction = instruction
    env = make_env(suite.get_task_bddl_file_path(task), cfg)
    try:
        env.seed(state)
        env.reset()
        env.set_init_state(suite.get_task_init_states(task)[state])
        for _ in range(11):
            obs, _, _, _ = env.step(np.zeros(7))
        rgb = noise.view_obs(obs, cfg)["agentview_image"][::-1].copy()
        frame = folder/"agentview.png"
        Image.fromarray(rgb).save(frame)
        chosen = _score_variants(rgb, {p: [] for p in CONCEPTS[task]}, 3, instruction=instruction)
        # The task 5 push servo only changes execution. Both methods give its
        # planner the same image when these prompts produce the same labels.
        for name, cutoff in (("centroid", None), ("iou", .5)):
            kept = _dedupe_chosen(chosen, instruction=instruction, iou_min=cutoff)
            detection = detect.detect_scene(env, detect.get_sam3(), kept, obs, cfg)
            objects = {label: {"confidence": float(item.confidence),
                               "position_3d": None if item.position_3d is None
                               else np.asarray(item.position_3d).tolist()}
                       for label,item in detection.det_map.items()}
            if not objects:
                raise RuntimeError(f"No SAM3 keypoints in {folder}, {name} rule")
            manifest = dict(task_id=task,state=state,instruction=instruction,image=frame.name,
                            labels=list(objects),detections=objects, concepts=CONCEPTS[task],
                            selected_prompts=kept, deduplication=name,
                            provenance="Recorded development state. Fixed concept prompts, real SAM3 and "
                                       "SPARK detections from reset RGB-D; no generated prompt variants "
                                       "or simulated task outcomes provided to planner.",
                            frame_sha256=hashlib.sha256(frame.read_bytes()).hexdigest())
            (folder/f"{name}.json").write_text(json.dumps(manifest, indent=2,allow_nan=False)+"\n")
    finally:
        env.close()


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--tasks", nargs="+", type=int, choices=CONCEPTS, default=[0,5])
    args.add_argument("--state", type=int, default=0)
    args.add_argument("--output", type=Path, required=True)
    cfg = args.parse_args()
    if os.environ.get("SPARK_NO_ORACLE") != "1":
        raise RuntimeError("Set SPARK_NO_ORACLE=1 for capture")
    suite = ProSuite("libero_goal", get_perturbation_suite("libero_goal", "task"))
    for task in cfg.tasks:
        capture(suite, task, cfg.state, cfg.output)
