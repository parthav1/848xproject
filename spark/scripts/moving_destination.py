"""Paired native SPARK rollouts for the interrupted-transfer experiment."""
from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from spark_bench.fair.config import FairConfig
from spark_bench.fair.env import ProSuite, make_env
from spark_bench.fair.execution import _execute, _settle
from spark_bench.fair.planning import _plan, _run_label_validator
from spark_bench.libero_pro.bddl import language_only_task_info
from spark_bench.libero_pro.frontier_replan import FrontierReplan
from spark_bench.libero_pro.moving_policy import interrupt_destination
from spark_bench.libero_pro.moving_scene import MovingScene
from spark_bench.libero_pro.perception import detect_scene, get_sam3, redetect_agentview, select_prompts

ARMS = ('stale', 'native', 'track', 'sol', 'astra', 'full')
ROOT = Path('results/moving-destination')
MANIFEST = Path(__file__).resolve().parents[1]/'configs/moving_destination_tasks.json'


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def save(path, data):
    staging = path.with_suffix('.tmp')
    staging.write_text(json.dumps(data, indent=2, default=lambda x: np.asarray(x).tolist()) + '\n')
    staging.replace(path)


def reset(env, state, seed):
    env.seed(seed)
    env.reset()
    env.set_init_state(state)
    for _ in range(11):
        obs, _, _, _ = env.step(np.zeros(7))
    return obs


def config():
    return FairConfig(no_bddl_hints=True, post_conditions=True, language_only=True,
                      use_gemini_prompts=True, blind_replan=False, push_servo=True,
                      scene_diff=False, freshness_steps=5, iou_dedupe=True)


def make_plan(cfg, instruction, det, info, prompts):
    args = (instruction, det.det_map, det.rgb, info['pick'], info['place'])
    plan = _plan(cfg, *args, prompts=prompts)
    if plan:
        plan = _run_label_validator(cfg, plan, det.det_map, instruction, det.rgb,
                                    info['pick'], info['place'], trial_meta={})
    if plan and plan.get('__planner') != 'openai_frontier:gpt-6.2-sol':
        raise ValueError(f"Unexpected native planner: {plan.get('__planner')}")
    return plan


class ReplacePlan(Exception):
    def __init__(self, executor):
        self.executor = executor


def execute_new_plan(executor, cfg, info, prompts, policy, sam):
    """Ask for a fresh symbolic plan and run it on the same executor with its gripper state intact."""
    fresh = redetect_agentview(executor.env, sam, prompts, cfg, render_only=True)
    if not fresh or not fresh.det_map:
        policy['replan_failure'] = 'No visible detections'
        return
    instruction = (f"{info['instruction']}. Execution was paused during transport. "
                   f"The robot's current gripper state reports holding {executor.last_pick_label!r}. "
                   "Inspect the current image and detections, and plan the remaining actions from here.")
    plan = make_plan(cfg, instruction, fresh, info, prompts)
    if not plan:
        policy['replan_failure'] = 'Planner produced no executable remaining plan'
        return
    policy['remaining_plan'] = plan
    executor.det_map = fresh.det_map.copy()
    executor.det_map_plan = fresh.det_map.copy()
    executor.depth = fresh.depth
    executor.wrist_depth = None
    executor.wrist_cam = None
    executor.plan_binding = {k: np.asarray(d.position_3d).copy() for k, d in fresh.det_map.items()
                             if d.position_3d is not None}
    executor.agent_ref = deepcopy(executor.plan_binding)
    executor.run(plan)


def rollout(case, folder, bddl, state_index, state, info, prompts, det, plan, sam, shifted, arm, video):
    dest = folder / ('shift' if shifted else 'pause') / arm
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/'episode.json').exists():
        return
    cfg = config()
    env = make_env(bddl, cfg)
    context, policy, measurements = {}, {}, {}
    os.environ['SPARK_FRONTIER_RUN'] = f'{case}/{dest.parent.name}/{arm}'
    try:
        reset(env, state, state_index)
        scene = MovingScene(env, bddl, state_index, shifted, measurements)
        frames = dest/'frames'
        if video:
            frames.mkdir(exist_ok=True)

        def frame():
            rgb = env.sim.render(width=480, height=360, camera_name='agentview')
            Image.fromarray(rgb[::-1]).save(frames/f'{int(env.env.timestep):04d}.jpg', quality=88)

        native_step = env.step
        actions = hashlib.sha256()
        def step(action):
            obs, _, _, _ = native_step(action)
            actions.update(np.asarray(action, dtype='<f8').tobytes())
            if video and env.env.timestep % 10 == 0:
                frame()
            # The controller has camera/proprioception access and its own internal state.
            obs = {k: v for k, v in obs.items() if k.startswith('robot0_') or k.endswith(('_image', '_depth'))}
            return obs, 0.0, False, {}

        env.step = step
        def interrupt(executor, label, target):
            if policy.get('interrupted'):
                return target
            context['prefix_actions_sha256'] = actions.hexdigest()
            context['prefix_qpos_sha256_6dp'] = digest(np.round(env.sim.data.qpos, 6))
            context['prefix_step'] = int(env.env.timestep)
            if arm == 'full':
                policy.update(interrupted=True, destination_label=label, held_label=executor.last_pick_label)
                scene.perturb()
                raise ReplacePlan(executor)
            frontier = None
            method = arm
            if arm in ('sol', 'astra'):
                method = 'frontier'
                frontier = FrontierReplan('gpt-6.2-'+arm, os.environ['SPARK_FRONTIER_RUN'],
                                          'local-replan', dest/'frontier')
            return interrupt_destination(executor, label, target, arm=method, perturb=scene.perturb,
                                         frontier=frontier, record=policy)

        cfg._moving_event = interrupt
        cfg._current_instruction = info['instruction']
        if video:
            frame()
        error = None
        try:
            if plan:
                try:
                    _execute(env, deepcopy(plan), deepcopy(det), info['instruction'], cfg, sam,
                             prompts=prompts, trial_meta=context)
                except ReplacePlan as replacement:
                    execute_new_plan(replacement.executor, cfg, info, prompts, policy, sam)
            _settle(env, steps=40)
        except Exception as exc:
            if 'terminated episode' not in str(exc):
                raise
            error = str(exc)
        success = bool(env.check_success())
        scene.finish()
        if video:
            frame()
        save(dest/'episode.json', dict(case=case, state=state_index, init_sha256=digest(state),
                                      instruction=info['instruction'], condition=dest.parent.name, arm=arm,
                                      preregistered=True, success=success, steps=int(env.env.timestep),
                                      terminal_error=error, scene=measurements, policy=policy, native=context))
        print(f'{case} {dest.parent.name}/{arm}: {success}, trigger={measurements["triggered"]}', flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['dev','confirm'], required=True)
    parser.add_argument('--case-index', required=True, type=int)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    args = parser.parse_args()
    if os.environ.get('SPARK_NO_ORACLE') != '1' or os.environ.get('SPARK_FRONTIER_BUDGET') != 'moving':
        parser.error('Use the strict, metered moving-destination runtime')
    manifest = json.loads(MANIFEST.read_text())['cases']
    states_key = 'development_states' if args.split == 'dev' else 'evaluation_states'
    cases = [(pair, i) for pair in manifest for i in pair[states_key]]
    pair, index = cases[args.case_index]
    base, suite_name, task = pair['base_suite'], pair['data_suite'], pair['task_id']
    case = f'{args.split}/{suite_name}-t{task}/s{index}'
    folder = ROOT/case
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        todo = [(shift, arm) for shift in (True, False) for arm in args.arms
                if not (folder/('shift' if shift else 'pause')/arm/'episode.json').is_file()]
        if not todo:
            return
        suite = ProSuite(base, suite_name)
        bddl = suite.get_task_bddl_file_path(task)
        state = np.asarray(suite.get_task_init_states(task)[index])
        info = language_only_task_info(suite.get_task(task).language)
        if info['instruction'] != pair['instruction']:
            raise ValueError('Official task instruction differs from the manifest')
        cfg = config()
        env = make_env(bddl, cfg)
        try:
            obs = reset(env, state, index)
            sam = get_sam3()
            cfg._current_instruction = info['instruction']
            artifact = folder/'initial-plan.json'
            os.environ['SPARK_FRONTIER_RUN'] = case + '/shared-initial'
            cached = json.loads(artifact.read_text()) if artifact.exists() else None
            prompts = cached['prompts'] if cached else select_prompts(obs['agentview_image'][::-1], info['instruction'],
                                                                      cfg, info['prompts'])
            det = detect_scene(env, sam, prompts, obs, cfg)
            plan = cached['plan'] if cached else make_plan(cfg, info['instruction'], det, info, prompts) if det.det_map else None
            details = dict(instruction=info['instruction'], prompts=prompts, keys=sorted(det.det_map),
                           init_sha256=digest(state), plan=plan)
            if cached and details != cached:
                raise RuntimeError('Reset, instruction or detections differ from the cached case')
            if not cached:
                save(artifact, details)
        finally:
            env.close()
        for shift, arm in todo:
            rollout(case, folder, bddl, index, state, info, prompts, det, plan, sam,
                    shift, arm, index in (0, 25))


if __name__ == '__main__':
    main()
