"""Run native Qwen residual behavior-tree planning on frozen moving-destination comparisons."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlparse

import numpy as np

import moving_destination as frozen


MODEL = 'MIRALABS/Qwen3.8-27B-W4A16-AutoRound'
PIN = 'a6754efcde1ea362616353759f0c97507775a5a9'


def qwen_plan(cfg, instruction, detection, info, prompts):
    """Call the local policy for the remaining plan, using the frozen planner's validator."""
    args = (instruction, detection.det_map, detection.rgb, info['pick'], info['place'])
    plan = frozen._plan(cfg, *args, prompts=prompts)
    if plan:
        plan = frozen._run_label_validator(cfg, plan, detection.det_map, instruction, detection.rgb,
                                           info['pick'], info['place'], trial_meta={})
    if plan and plan.get('__planner') != f'openai:{MODEL}':
        raise ValueError(f'Unexpected planner tag {plan.get("__planner")!r}')
    return plan


def run_case(pair: dict, index: int) -> None:
    suite_name, task = pair['data_suite'], pair['task_id']
    case = f'confirm/{suite_name}-t{task}/s{index}'
    source = frozen.ROOT/case/'initial-plan.json'
    shared = json.loads(source.read_text())
    plan = shared['plan']
    if plan and plan.get('__planner') != 'openai_frontier:gpt-6.2-sol':
        raise ValueError(f'Stored plan is not from the shared Sol policy in {source}')
    folder = frozen.ROOT/'qwen-full'/case
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        remaining = [shift for shift in (True, False) if not
                     (folder/('shift' if shift else 'pause')/'full/episode.json').is_file()]
        if not remaining:
            return
        suite = frozen.ProSuite(pair['base_suite'], suite_name)
        bddl = suite.get_task_bddl_file_path(task)
        state = np.asarray(suite.get_task_init_states(task)[index])
        info = frozen.language_only_task_info(suite.get_task(task).language)
        if info['instruction'] != shared['instruction'] or frozen.digest(state) != shared['init_sha256']:
            raise ValueError(f'Official state/instruction mismatch for {source}')
        cfg = frozen.config()
        env = frozen.make_env(bddl, cfg)
        try:
            obs = frozen.reset(env, state, index)
            cfg._current_instruction = info['instruction']
            sam = frozen.get_sam3()
            det = frozen.detect_scene(env, sam, shared['prompts'], obs, cfg)
        finally:
            env.close()
        shared_sha = hashlib.sha256(source.read_bytes()).hexdigest()
        save = frozen.save

        def save_supplement(path: Path, data: dict) -> None:
            data.update(arm='qwen_full', preregistered=False, supplement='post-protocol Qwen comparison',
                        shared_plan_sha256=shared_sha, qwen_model=MODEL, qwen_revision=PIN,
                        perception_keys=sorted(det.det_map), shared_perception_keys=shared['keys'])
            save(path, data)

        with patch.object(frozen, 'make_plan', qwen_plan), patch.object(frozen, 'save', save_supplement):
            for shift in remaining:
                frozen.rollout(case, folder, bddl, index, state, info, shared['prompts'], det,
                               plan, sam, shift, 'full', index == pair['evaluation_states'][0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair-index', required=True, type=int, nargs='+')
    args = parser.parse_args()
    if (os.getenv('SPARK_NO_ORACLE') != '1' or os.getenv('SPARK_REQUIRE_PLANNER') != '1'
            or os.getenv('SPARK_LLM_BACKEND') != 'openai' or os.getenv('SPARK_LLM_MODEL') != MODEL
            or os.getenv('QWEN_REVISION') != PIN
            or urlparse(os.getenv('OPENAI_BASE_URL', '')).hostname != '127.0.0.1'):
        parser.error('Expected strict mode, genuine pinned local Qwen and loopback-only API')
    manifest = json.loads(frozen.MANIFEST.read_text())['cases']
    for idx in args.pair_index:
        pair = manifest[idx]
        for index in pair['evaluation_states']:
            run_case(pair, index)


if __name__ == '__main__':
    main()
