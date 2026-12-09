"""Bind translation-only EE reach calls in VoxPoser to the whole-arm candidate planner.

The caller supplies normal VoxPoser affordance/avoidance callbacks. At a
controller interruption the adapter holds the measured joint pose, refreshes
the camera observation, and invokes the same callbacks again.
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"tools"), str(ROOT/"VoxPoser/src")]
from dynamic_candidates import map_to_joints, select_candidate
from interfaces import EE_ALIAS


def array(value):
    """Extract the numeric map from a VoxPoser LLM voxel-indexing wrapper."""
    return np.asarray(getattr(value, "array", value))


def install_whole_arm_reaches(lmps, interface, *, seed=0, interrupted=lambda: False):
    """Install recovery for EE translations that preserve gripper state and orientation.

    Returns a list populated with measurements from every motion/replan. The
    original controller handles explicit orientation/speed/gripper maps and
    object-centric tasks to preserve their semantics.
    """
    env = interface._env
    scene = env.rlbench_env._scene
    arm = scene.robot.arm
    original_execute = interface.execute
    records = []

    def refresh():
        env.latest_obs = env._process_obs(env.task.get_observation())
        env.latest_reward, env.latest_terminate = env.task._task.success()
        env._update_visualizer()

    def execute(movable_obs_func, affordance_map=None, avoidance_map=None, rotation_map=None,
                velocity_map=None, gripper_map=None):
        if (affordance_map is None or movable_obs_func()["name"] not in EE_ALIAS
                or any(m is not None for m in (rotation_map, velocity_map, gripper_map))):
            records.append({"controller": "upstream", "reason":
                            "object manipulation, absent target, or explicit rotation/speed/gripper map"})
            return original_execute(movable_obs_func, affordance_map, avoidance_map,
                                    rotation_map, velocity_map, gripper_map)

        history = []
        for attempt in range(4):
            refresh()
            movable = movable_obs_func()
            target = array(affordance_map()).copy()
            avoidance = (array(avoidance_map()).copy() if avoidance_map is not None
                         else np.zeros_like(target))
            expected = (interface._map_size,) * 3
            if (target.shape != expected or avoidance.shape != expected
                    or not np.isfinite(target).all() or not np.isfinite(avoidance).all()
                    or not np.any(target == 1)):
                raise ValueError("Reach requires finite workspace-sized maps with an active target voxel")
            avoidance = interface._preprocess_avoidance_map(avoidance, target, movable)
            voxels, info = interface._planner.optimize(movable["position"], target, avoidance)
            cart = interface._voxel_to_world(voxels)
            quat = arm.get_tip().get_quaternion()
            reference = map_to_joints(arm, cart, quat)
            path, stats = select_candidate(arm, reference, info["costmap"], interface._world_to_voxel,
                                           seed)
            record = dict(controller="whole-arm", attempt=attempt, physics_steps=0, start_xyz=arm.get_tip().get_position().tolist(),
                          target_xyz=cart[-1].tolist(), target_voxels=int(np.count_nonzero(target)),
                          avoidance_voxels=int(np.count_nonzero(avoidance)), **stats)
            records.append(record)
            history.append(record)
            if path is None:
                raise RuntimeError("No whole-arm trajectory to the requested VoxPoser target")
            # Joint control bypasses the upstream action cache, so invalidate it.
            env.rlbench_env._action_mode._prev_arm_action = None
            for q in np.concatenate([path, np.repeat(path[-1:],18,axis=0)]):
                if interrupted():
                    hold = arm.get_joint_positions()
                    arm.set_joint_target_positions(hold)
                    for _ in range(5):
                        scene.step()
                        record["physics_steps"] += 1
                        if arm.check_arm_collision():
                            raise RuntimeError("Arm collision during interrupted VoxPoser reach")
                    record["interrupted"] = True
                    break
                arm.set_joint_target_positions(q)
                scene.step()
                record["physics_steps"] += 1
                if arm.check_arm_collision():
                    arm.set_joint_target_positions(arm.get_joint_positions())
                    raise RuntimeError("Arm collision during VoxPoser reach")
            else:
                refresh()
                record["final_error_m"] = float(np.linalg.norm(arm.get_tip().get_position()-cart[-1]))
                if record["final_error_m"] > .035:
                    raise RuntimeError("Whole-arm trajectory missed the requested VoxPoser waypoint")
                return history
        raise RuntimeError("Exceeded three interrupts during one reach")

    interface.execute = execute
    for lmp in lmps.values():
        lmp._variable_vars["execute"] = execute
    return records
