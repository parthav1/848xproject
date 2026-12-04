"""Measure actual RLBench low-dimensional channels; no audio or language model."""
import json
from pathlib import Path

import click
import numpy as np
from pyrep.objects.shape import Shape
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench.tasks import ReachTarget

CHANNELS = ['joint_positions', 'joint_velocities', 'joint_forces',
            'gripper_open', 'gripper_joint_positions', 'gripper_touch_forces']


@click.command()
@click.option('--output', required=True, type=click.Path(path_type=Path))
def main(output):
    output.mkdir(parents=True, exist_ok=True)
    config = ObservationConfig()
    config.set_all(False)
    for name in CHANNELS:
        setattr(config, name, True)
    env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()),
                      obs_config=config, headless=True)
    env.launch()
    rows, oracle = [], []
    try:
        np.random.seed(7)
        task = env.get_task(ReachTarget)
        task.set_variation(0)
        task.reset()
        arm, gripper = task._robot.arm, task._robot.gripper

        def record(phase):
            obs = task.get_observation()
            rows.append(dict(step=len(rows), phase=phase,
                             **{name: np.asarray(getattr(obs, name)).tolist() for name in CHANNELS}))
            # Kept outside the observation input: simulator attachment is not a sensor.
            oracle.append(dict(step=len(oracle), grasped_handles=[obj.get_handle()
                          for obj in gripper.get_grasped_objects()]))

        for _ in range(20):
            env._scene.step()
            record('initial_hold')
        path = arm.get_path(Shape('target').get_position(), quaternion=arm.get_tip().get_quaternion())
        for _ in range(150):
            done = path.step()
            env._scene.step()
            record('reach_motion')
            if done:
                break
        for amount, phase in [(0.0, 'close_gripper'), (1.0, 'open_gripper')]:
            for _ in range(50):
                done = gripper.actuate(amount, velocity=0.2)
                env._scene.step()
                record(phase)
                if done:
                    break
        for _ in range(20):
            env._scene.step()
            record('final_hold')
    finally:
        env.shutdown()
    (output/'observations.json').write_text(json.dumps(rows, indent=2))
    (output/'evaluator_grasp_oracle.json').write_text(json.dumps(oracle, indent=2))
    summary = dict(task='ReachTarget', seed=7, n_samples=len(rows), channels={})
    for name in CHANNELS:
        values = np.asarray([row[name] for row in rows], dtype=float)
        flat = values.reshape(len(rows), -1)
        summary['channels'][name] = dict(shape_per_sample=list(values.shape[1:]),
            finite=bool(np.isfinite(values).all()), min=float(values.min()),
            max=float(values.max()), nonzero_samples=int(np.any(np.abs(flat) > 1e-8, axis=1).sum()),
            changing_dimensions=int((np.ptp(flat, axis=0) > 1e-8).sum()),
            max_temporal_range=float(np.ptp(flat, axis=0).max()))
    (output/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
