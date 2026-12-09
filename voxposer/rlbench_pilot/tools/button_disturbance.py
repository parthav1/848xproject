"""A single repeatable stop, with optional target displacement, in RLBench PushButton."""

import numpy as np
from PIL import Image


def make_button_stop(env, output, result, condition, frames):
    """Hold current joint positions for 10 physics ticks after the fourth command."""
    scene = env.rlbench_env._scene
    fired = False

    def poll():
        nonlocal fired
        if fired or result["action_count"] < 4:
            return False
        fired = True
        task = env.task._task
        target = task.target_button
        before = target.get_position()
        joints = scene.robot.arm.get_joint_positions()
        scene.robot.arm.set_joint_target_positions(joints)
        before_success = bool(task.success()[0])
        delta = np.zeros(3)
        if condition == "shift":
            mid = (env.workspace_bounds_min[1] + env.workspace_bounds_max[1]) / 2
            delta[1] = 0.12 if before[1] <= mid else -0.12
        base = task.get_base()
        origin = base.get_position()
        for tick in range(10):
            if condition == "shift":
                base.set_position(origin + delta * (tick + 1) / 10)
            scene.step()
        env.latest_obs = env._process_obs(env.task.get_observation())
        image = Image.fromarray(env.latest_obs.front_rgb)
        image.save(output / "resumed.png")
        frames.append(image)
        result["interruption"] = dict(condition=condition, after_action=result["action_count"],
                                      hold_ticks=10, timestep_s=scene.pyrep.get_simulation_timestep(),
                                      target_before_m=before.tolist(), target_after_m=target.get_position().tolist(),
                                      success_before=before_success, success_after=bool(task.success()[0]),
                                      arm_drift_rad=float(np.linalg.norm(np.subtract(scene.robot.arm.get_joint_positions(), joints))))
        return True
    return poll
