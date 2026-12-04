"""Measured maintained-attachment vs forced-release pair, not frictional slip."""
import json
from pathlib import Path

import click
import numpy as np
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench.tasks import TakeLidOffSaucepan

CHANNELS = ['joint_positions', 'joint_velocities', 'joint_forces',
            'gripper_open', 'gripper_joint_positions', 'gripper_touch_forces']


@click.command()
@click.option('--output', required=True, type=click.Path(path_type=Path))
@click.option('--seed', default=7, type=int)
@click.option('--motion-control', is_flag=True, help='Also measure attached-object normal motion.')
def main(output, seed, motion_control):
    output.mkdir(parents=True, exist_ok=True)
    config = ObservationConfig()
    config.set_all(False)
    for name in CHANNELS:
        setattr(config, name, True)
    env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()),
                      obs_config=config, headless=True)
    env.launch()
    outcomes = []
    try:
        task = env.get_task(TakeLidOffSaucepan)
        cases = ['maintained', 'forced_release'] + (['maintained_motion'] if motion_control else [])
        for case in cases:
            dest = output/case
            dest.mkdir(exist_ok=True)
            rows, oracle = [], []
            result = dict(case=case, seed=seed, status='initializing',
                          setup='RLBench authored live demonstration, no manual parenting',
                          task='TakeLidOffSaucepan')
            try:
                np.random.seed(seed)
                task.set_variation(0)
                # Native authored waypoints perform geometric approach and gripper closure.
                demos = task.get_demos(1, live_demos=True, max_attempts=1)
                gripper = task._robot.gripper
                lid = task._task.lid
                attached = gripper.get_grasped_objects()
                result['setup_demo_steps'] = len(demos[0])
                result['setup_verified_attached'] = lid in attached
                result['setup_gripper_open'] = float(task.get_observation().gripper_open)
                if lid not in attached:
                    raise RuntimeError('Authored demonstration did not leave lid attached; no shortcut used')
                if result['setup_gripper_open'] != 0.0:
                    raise RuntimeError('Verified attachment exists but gripper is not closed')
                result['pre_event_joints'] = task._robot.arm.get_joint_positions()
                result['pre_event_lid_world'] = lid.get_position().tolist()

                def record(phase):
                    obs = task.get_observation()
                    rows.append(dict(step=len(rows), phase=phase,
                                     **{n: np.asarray(getattr(obs, n)).tolist() for n in CHANNELS}))
                    oracle.append(dict(step=len(oracle),
                        attached=lid in gripper.get_grasped_objects(),
                        lid_world=lid.get_position().tolist(),
                        lid_relative_tip=lid.get_position(relative_to=task._robot.arm.get_tip()).tolist(),
                        task_success=bool(task._task.success()[0])))

                for _ in range(20):
                    env._scene.step()
                    record('pre_event_hold')
                # The event command and attachment status stay evaluator-only.
                motion_path = None
                if case == 'forced_release':
                    gripper.release()
                elif case == 'maintained_motion':
                    arm = task._robot.arm
                    motion_path = arm.get_path(arm.get_tip().get_position()+[0, 0, 0.02],
                                               quaternion=arm.get_tip().get_quaternion())
                for _ in range(60):
                    if motion_path is not None and motion_path.step():
                        motion_path = None
                    env._scene.step()
                    record('post_event_hold')
                result.update(status='measured', n_samples=len(rows),
                    final_evaluator_attached=oracle[-1]['attached'],
                    closed_throughout=all(r['gripper_open'] == 0.0 for r in rows),
                    lid_displacement_m=float(np.linalg.norm(np.array(oracle[-1]['lid_world'])-
                                                           np.array(oracle[19]['lid_world']))))
            except Exception as error:
                result.update(status='setup_or_measurement_failed', error=repr(error))
            (dest/'observations.json').write_text(json.dumps(rows, indent=2))
            (dest/'evaluator_only.json').write_text(json.dumps(oracle, indent=2))
            (dest/'result.json').write_text(json.dumps(result, indent=2))
            outcomes.append(result)
            print(json.dumps(result), flush=True)
    finally:
        env.shutdown()
    (output/'summary.json').write_text(json.dumps(outcomes, indent=2))
    if any(r['status'] != 'measured' for r in outcomes):
        raise SystemExit(1)
    comparison = {}
    for name in CHANNELS:
        stats = {}
        for case in cases:
            rows = json.loads((output/case/'observations.json').read_text())
            values = np.asarray([r[name] for r in rows], dtype=float).reshape(len(rows), -1)
            pre, post = values[:20], values[20:]
            stats[case] = dict(pre_mean=pre.mean(axis=0).tolist(),
                post_mean=post.mean(axis=0).tolist(),
                max_post_deviation_from_pre_mean=float(np.abs(post-pre.mean(axis=0)).max()),
                max_post_absolute=float(np.abs(post).max()))
        comparison[name] = stats
    (output/'observable_comparison.json').write_text(json.dumps(comparison, indent=2))


if __name__ == '__main__':
    main()
