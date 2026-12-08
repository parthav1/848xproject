"""Evaluate one camera-guided skill on official LIBERO-PRO Goal/task reset states."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from spark_bench.fair.config import FairConfig
from spark_bench.fair.env import ProSuite, check_upstream_libero, make_env
from spark_bench.libero_pro.bddl import get_task_prompts_for_suite
import spark_bench.libero_pro as libero_pro

# This repository ships its changes as an overlay on the pinned upstream package.
SOURCE = Path(__file__).resolve().parents[1] / 'src/spark_bench/libero_pro'
libero_pro.__path__.insert(0, str(SOURCE))
from spark_bench.libero_pro import visual_skills


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=int, required=True)
    parser.add_argument('--states', type=int, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, help='Record camera frames for this state')
    parser.add_argument('--expected-sha', help='Require an exact policy and evaluator fingerprint')
    args = parser.parse_args()
    if os.getenv('SPARK_NO_ORACLE') != '1':
        parser.error('Set SPARK_NO_ORACLE=1 to use the strict protocol')
    check_upstream_libero('libero_goal_task')
    suite = ProSuite('libero_goal', 'libero_goal_task')
    bddl = suite.get_task_bddl_file_path(args.task)
    states = suite.get_task_init_states(args.task)
    if not args.states or len(set(args.states)) != len(args.states) or not all(0 <= s < len(states) for s in args.states):
        parser.error('Supply distinct, real state indices')
    instruction = get_task_prompts_for_suite('libero_goal', args.task, suite.get_task(args.task),
                                              bddl_path=bddl)['instruction']
    skill = visual_skills.route(instruction, tuple(visual_skills.SKILLS))
    if not skill:
        parser.error(f'No visual skill registered for {instruction!r}')
    policy = SOURCE / (visual_skills.SKILLS[skill][0] + '.py')
    digest = hashlib.sha256()
    for source in (policy, Path(visual_skills.__file__), Path(__file__)):
        digest.update(source.read_bytes())
    fingerprint = digest.hexdigest()
    if args.expected_sha and args.expected_sha != fingerprint:
        parser.error('Controller source fingerprint differs from the frozen version')
    cfg = FairConfig(suite='goal', perturbation='task', only_task_id=args.task, iou_dedupe=True, push_servo=True)
    env = make_env(bddl, cfg)
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        for state in args.states:
            dest = args.output / f'task{args.task}-state{state}.json'
            if dest.exists():
                prev = json.loads(dest.read_text())
                if prev['fingerprint'] != fingerprint or prev['state'] != state or prev['task'] != args.task:
                    raise ValueError(f'{dest} belongs to a different run')
                continue
            env.seed(state)
            env.reset()
            env.set_init_state(states[state])
            camera_keys = [k for k, v in env.env._observables.items()
                           if k.endswith(('_image', '_depth')) and v.is_enabled()]
            for key in camera_keys:
                env.env.modify_observable(key, 'enabled', False)
            for _ in range(10):
                env.step(np.zeros(7))
            for key in camera_keys:
                env.env.modify_observable(key, 'enabled', True)
            observation, _, _, _ = env.step(np.zeros(7))
            # Robosuite can return an all-zero placeholder on the first sensor refresh
            # after re-enabling a camera. Read the calibrated cameras at the same pose.
            for camera in ('agentview', 'robot0_eye_in_hand'):
                rgb, depth = env.sim.render(width=cfg.cam_width, height=cfg.cam_height,
                                            camera_name=camera, depth=True)
                observation[camera + '_image'] = rgb
                observation[camera + '_depth'] = depth
            meta = {}
            original_step = env.step
            if args.frames == state:
                frames = args.output / dest.stem
                frames.mkdir(exist_ok=True)
                def capture():
                    rgb = env.sim.render(width=480, height=360, camera_name='agentview')
                    Image.fromarray(rgb[::-1]).save(frames / f'{int(env.env.timestep):04d}.jpg', quality=90)
                def recording_step(action):
                    result = original_step(action)
                    if env.env.timestep % 5 == 0:
                        capture()
                    return result
                capture()
                env.step = recording_step
            try:
                success = visual_skills.execute(skill, env, observation, cfg, instruction, meta)
            finally:
                env.step = original_step
            if args.frames == state:
                capture()
            result = dict(task=args.task, state=state, instruction=instruction, policy=skill,
                          fingerprint=fingerprint, init_state_sha256=hashlib.sha256(np.asarray(states[state]).tobytes()).hexdigest(),
                          success=success, controls=int(env.env.timestep), details=meta)
            tmp = dest.with_suffix(f'.{os.getpid()}.tmp')
            tmp.write_text(json.dumps(result, indent=2, default=lambda x: np.asarray(x).tolist()) + '\n')
            tmp.replace(dest)
            print(dest.stem, success, result['controls'], flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
