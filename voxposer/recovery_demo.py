"""Actual RLBench reach/recovery demonstrations; no language model is used."""
import json
from pathlib import Path

import click
import numpy as np
from PIL import Image, ImageDraw
from pyrep.objects.shape import Shape
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench.tasks import ReachTarget


@click.command()
@click.option('--output', type=click.Path(path_type=Path), required=True)
@click.option('--case', 'selected_case', type=click.Choice(['normal', 'pause_resume', 'target_move_stale', 'target_move_replan']))
def main(output, selected_case):
    output.mkdir(parents=True, exist_ok=True)
    config = ObservationConfig()
    config.set_all(False)
    config.front_camera.rgb = True
    config.front_camera.image_size = [480, 360]
    config.joint_positions = True
    config.gripper_pose = True
    env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()),
                      obs_config=config, headless=True)
    env.launch()
    results = []
    try:
        task = env.get_task(ReachTarget)
        for case in ([selected_case] if selected_case else ['normal', 'pause_resume', 'target_move_stale', 'target_move_replan']):
            np.random.seed(7)
            task.set_variation(0)
            task.reset()
            arm = task._robot.arm
            target = Shape('target')
            initial = target.get_position().copy()
            quaternion = arm.get_tip().get_quaternion()
            frames, trajectory = [], []

            def record(event):
                obs = task.get_observation()
                success, _ = task._task.success()
                trajectory.append(dict(step=len(trajectory), event=event,
                    joints=arm.get_joint_positions(), tip=arm.get_tip().get_position().tolist(),
                    target=target.get_position().tolist(), success=bool(success)))
                frame = Image.fromarray(obs.front_rgb)
                ImageDraw.Draw(frame).text((8, 8), f'{case} | {event}\nGeometric controller; no LLM', fill='white', stroke_width=1, stroke_fill='black')
                frames.append(frame)

            path = arm.get_path(initial, quaternion=quaternion)
            planned_target = initial.copy()
            interrupted = False
            for step in range(500):
                done = path.step()
                env._scene.step()
                record('executing')
                if step == 8 and case != 'normal' and not interrupted:
                    interrupted = True
                    arm.set_joint_target_positions(arm.get_joint_positions())
                    for _ in range(40):
                        env._scene.step()
                        record('paused (2 simulation seconds)')
                    if case.startswith('target_move'):
                        moved = initial + np.array([0.0, 0.14, 0.0])
                        target.set_position(moved)
                        record('target moved 14 cm')
                # Detector uses current observations, independently of event timing.
                if case.endswith('replan') and np.linalg.norm(target.get_position() - planned_target) > 0.02:
                    planned_target = target.get_position().copy()
                    path = arm.get_path(planned_target, quaternion=quaternion)
                    done = False
                    record('observed target drift > 2 cm; replanned')
                if done:
                    break
            for _ in range(12):
                env._scene.step()
                record('final state')
            final_success = trajectory[-1]['success']
            error = float(np.linalg.norm(arm.get_tip().get_position()-target.get_position()))
            frames[0].save(output / f'{case}.gif', save_all=True, append_images=frames[1:], duration=50, loop=0)
            (output / f'{case}.json').write_text(json.dumps(trajectory, indent=2))
            results.append(dict(case=case, final_success=final_success, final_distance_m=error,
                                steps=len(trajectory), controller='PyRep motion planner (no LLM)'))
            print(results[-1], flush=True)
    finally:
        env.shutdown()
    (output / 'summary.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
