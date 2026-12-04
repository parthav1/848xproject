"""RLBench's EndEffectorPoseViaPlanning.action without its early break on task success (decisions.md 26).

The released method stops traversing a planned path as soon as `scene.task.success()` is true
(`if success: break`). Under the run-to-end protocol that freezes the arm after the first success, so undo,
recovery and post-success motion cannot happen. Below is the method body of the RLBench checkout
(/fs/gamma-projects/FFD3D/Junhui/RLBench, rlbench/action_modes/arm_action_modes.py), unchanged except that the
three success lines after `scene.step()` are removed. The checkout itself is not edited; `install` replaces the
method on one action-mode instance.
"""
import ctypes
import types

import numpy as np
from pyrep.const import ConfigurationPathAlgorithms as Algos, ObjectType
from pyrep.errors import ConfigurationError, ConfigurationPathError, IKError
from rlbench.action_modes.arm_action_modes import (RelativeFrame, assert_action_shape, assert_unit_quaternion,
                                                   calculate_delta_pose)
from rlbench.backend.exceptions import InvalidActionError


def action_without_success_break(self, scene, action):
    assert_action_shape(action, (7,))
    assert_unit_quaternion(action[3:])
    if not self._absolute_mode and self._frame != RelativeFrame.EE:
        action = calculate_delta_pose(scene.robot, action)
    relative_to = None if self._frame == RelativeFrame.WORLD else scene.robot.arm.get_tip()
    self._quick_boundary_check(scene, action)

    colliding_shapes = []
    if self._collision_checking:
        if self._robot_shapes is None:
            self._robot_shapes = scene.robot.arm.get_objects_in_tree(object_type=ObjectType.SHAPE)
        # First check if we are colliding with anything
        colliding = scene.robot.arm.check_arm_collision()
        if colliding:
            # Disable collisions with the objects that we are colliding with
            grasped_objects = scene.robot.gripper.get_grasped_objects()
            colliding_shapes = [
                s for s in scene.pyrep.get_objects_in_tree(object_type=ObjectType.SHAPE) if (
                    s.is_collidable() and s not in self._robot_shapes and s not in grasped_objects
                    and scene.robot.arm.check_arm_collision(s))]
            [s.set_collidable(False) for s in colliding_shapes]

    try:
        path = scene.robot.arm.get_path(
            action[:3], quaternion=action[3:], ignore_collisions=not self._collision_checking,
            relative_to=relative_to, trials=100, max_configs=10, max_time_ms=10, trials_per_goal=5,
            algorithm=Algos.RRTConnect)
        [s.set_collidable(True) for s in colliding_shapes]
    except ConfigurationPathError as e:
        [s.set_collidable(True) for s in colliding_shapes]
        raise InvalidActionError('A path could not be found. Most likely due to the target '
                                 'being inaccessible or a collison was detected.') from e
    done = False
    while not done:
        done = path.step()
        scene.step()


def install(arm_action_mode):
    arm_action_mode.action = types.MethodType(action_without_success_break, arm_action_mode)


ITERATIONS_PER_TRIAL = 1000   # [choice] replaces CoppeliaSim's 10 ms per trial


class SeededIKSampling:
    """Count-bounded, seeded replacement for PyRep's Arm.solve_ik_via_sampling in the nonlinear fallback of
    RLBench's planning action (decisions.md 42; protocol change, identical for every method).

    Why: PyRep's sampler calls CoppeliaSim's simGetConfigForTipPose, whose result depends on timing under load (no
    reachable seed, decisions.md 31). Same algorithm as documented for simGetConfigForTipPose (CoppeliaSim
    helpFiles/en/regularApi/simGetConfigForTipPose.htm: random configurations until one has a tip pose within
    thresholdDist of the target under the metric {1,1,1,0.1}, then IK), with a count instead of a time limit: each of
    up to `trials` trials draws up to ITERATIONS_PER_TRIAL configurations uniformly within the joint limits (clipped to
    +-2 pi as in PyRep) from a per-episode np.random.RandomState; a close one is refined with PyRep's
    solve_ik_via_jacobian on H2's kinematic ghost Panda (the live arm and physics are not touched) and the trial ends
    at the first success. Configurations are collected until `max_configs` and ranked by distance to the current
    configuration, as in PyRep. `max_time_ms` is ignored. Called by PyRep get_nonlinear_path as
    solve_ik_via_sampling(position, euler, quaternion, ignore_collisions, trials, max_configs, distance_threshold,
    max_time_ms, relative_to); RLBench passes the world frame and ignore_collisions=True (EndEffectorPoseViaPlanning
    collision_checking defaults to False; task validation also ignores collisions), with a quaternion (planning) or
    Euler angles (validation, converted by the ghost's IK target), which is all this supports."""

    def __init__(self, ghost, arm, seed):
        self.ghost, self.arm = ghost, arm
        self.rng = np.random.RandomState(seed)
        _, intervals = arm.get_joint_intervals()
        low, high = np.array(intervals).T
        self.low, self.high = np.maximum(low, -np.pi * 2), np.minimum(high, np.pi * 2)
        self.calls = []

    def __call__(self, position, euler=None, quaternion=None, ignore_collisions=False, trials=300, max_configs=1,
                 distance_threshold=0.65, max_time_ms=10, relative_to=None):
        assert (euler is None) != (quaternion is None) and relative_to is None and ignore_collisions, \
            'only world-frame calls without collision checking are supported (RLBench planning and task validation)'
        if euler is not None:   # RLBench task validation passes waypoint Euler angles: convert with CoppeliaSim itself
            self.ghost.arm._ik_target.set_orientation(euler)
            quaternion = self.ghost.arm._ik_target.get_quaternion()
        target_q = np.array([quaternion[3], *quaternion[:3]])          # xyzw -> wxyz
        valid, tried, iterations, ik_runs = [], 0, 0, 0
        for _ in range(trials):
            tried += 1
            for _ in range(ITERATIONS_PER_TRIAL):
                iterations += 1
                start = self.rng.uniform(self.low, self.high)
                self.ghost.set(start)
                tip = self.ghost.arm.get_tip()
                x, y, z, w = tip.get_quaternion()
                angle = 2 * np.arccos(min(1.0, abs(float(np.dot([w, x, y, z], target_q)))))
                if np.sqrt(np.sum((tip.get_position() - np.asarray(position)) ** 2) + (0.1 * angle) ** 2) > distance_threshold:
                    continue
                ik_runs += 1
                try:
                    valid.append(np.asarray(self.ghost.ik(start, position, quaternion)))
                    break
                except IKError:
                    continue
            if len(valid) >= max_configs:
                break
        self.calls.append(dict(trials=tried, iterations=iterations, ik_runs=ik_runs, configs=len(valid)))
        if not valid:
            raise ConfigurationError('Could not find a valid joint configuration for desired end effector pose.')
        current = np.array(self.arm.get_joint_positions())
        valid.sort(key=lambda c: np.linalg.norm(current - c))
        return np.array(valid)


def install_deterministic_planning(pyrep, arm, seed):
    """decisions.md 42: seeded count-bounded IK sampling on `arm` (instance attribute, PyRep untouched). OMPL's own
    RNG must be seeded before launch with seed_ompl."""
    from h2_decision import Ghost
    sampler = SeededIKSampling(Ghost(pyrep, arm), arm, seed)
    arm.solve_ik_via_sampling = sampler
    return sampler


def seed_ompl(seed):
    """ompl::RNG::setSeed through the libompl the simOMPL plugin links against; must run before the simulator
    launches (OMPL ignores it once an RNG exists)."""
    ompl = ctypes.CDLL('libompl.so.15', mode=ctypes.RTLD_GLOBAL)
    ompl._ZN4ompl3RNG7setSeedEm(ctypes.c_ulong(seed))
