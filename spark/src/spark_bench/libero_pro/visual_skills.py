"""Dispatch opt-in, camera-guided manipulation skills by the requested action."""
from __future__ import annotations

import importlib
import re

import numpy as np


SKILLS = {
    'bowl': ('specialist_bowl', r'put (?:the )?wine bottle (?:in|into) (?:the )?bowl'),
    'plate_drawer': ('specialist_plate_drawer', r'put (?:the )?plate on (?:the )?top of (?:the )?drawer'),
    'rack': ('score_rack', r'put (?:the )?cream cheese on (?:the )?(?:wooden |wine )?rack'),
    'stove': ('specialist_stove', r'turn off (?:the )?stove'),
}


def route(instruction: str, enabled: tuple[str, ...]) -> str | None:
    """Return a skill only when both the language and the enabled list match."""
    text = ' '.join(instruction.lower().strip().rstrip('.!').split())
    for skill in enabled:
        if skill not in SKILLS:
            raise ValueError(f'Unknown visual skill {skill!r}')
        if re.fullmatch(SKILLS[skill][1], text):
            return skill
    return None


def execute(skill: str, env, observation: dict, cfg, instruction: str, meta: dict) -> bool:
    """Run one instruction-selected controller and read the official score once after settling."""
    policy = importlib.import_module(f'spark_bench.libero_pro.{SKILLS[skill][0]}')
    original_step = env.step
    camera_keys = [name for name, item in env.env._observables.items()
                   if name.endswith(('_image', '_depth')) and item.is_enabled()]
    horizon = int(env.env.horizon)
    def step(action):
        if env.env.timestep >= horizon:
            raise TimeoutError('Episode reached the native control horizon')
        obs, _, _, _ = original_step(action)
        # The native simulator also returns privileged object poses, rewards and task-done bits.
        # Controllers receive only camera and robot observations.
        return {k: v for k, v in obs.items() if k.startswith('robot0_') or k.endswith(('_image', '_depth'))}, 0., False, {}

    env.step = step
    try:
        for name in camera_keys:
            env.env.modify_observable(name, 'enabled', False)
        meta['visual_skill'] = skill
        obs = {k: v for k, v in observation.items() if k.startswith('robot0_') or k.endswith(('_image', '_depth'))}
        try:
            policy.run(env, obs, cfg, instruction, meta)
        except ValueError as exc:
            # A missed visual landmark is a policy outcome, including on difficult starts.
            meta['skill_failure'] = str(exc)
        # The original strict SPARK workflow settles after the action and again before terminal scoring.
        for _ in range(40):
            step(np.zeros(7))
    except TimeoutError:
        meta['horizon_exhausted'] = True
    finally:
        env.step = original_step
        for name in camera_keys:
            env.env.modify_observable(name, 'enabled', True)
    return bool(env.check_success())
