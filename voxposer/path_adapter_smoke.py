"""Exercise duplicate joint path points in the actual simulator, without an LLM."""
import json
from pathlib import Path

import click
import numpy as np
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench.tasks import ReachTarget

from path_adapter import NonDuplicatePath


@click.command()
@click.option('--output', required=True, type=click.Path(path_type=Path))
def main(output):
    config = ObservationConfig()
    config.set_all(False)
    env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()),
                      obs_config=config, headless=True)
    env.launch()
    outcomes = []
    try:
        task = env.get_task(ReachTarget)
        task.reset()
        arm = task._robot.arm
        for name in ['zero_length', 'duplicate_segments']:
            start = np.asarray(arm.get_joint_positions())
            target = start.copy()
            if name == 'duplicate_segments':
                target[0] += 0.01
            path = NonDuplicatePath(arm, np.array([start, start, target, target]).reshape(-1))
            for step in range(200):
                done = path.step()
                env._scene.step()
                if not np.isfinite(arm.get_joint_positions()).all():
                    raise RuntimeError('Nonfinite state in actual simulator smoke')
                if done:
                    break
            if not done:
                raise RuntimeError('Path did not finish within 200 steps')
            outcomes.append(dict(case=name, steps=step+1, finite=True,
                                 final_joint_error=float(np.linalg.norm(arm.get_joint_positions()-target))))
    finally:
        env.shutdown()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(outcomes, indent=2))
    print(json.dumps(outcomes))


if __name__ == '__main__':
    main()
