"""Evaluation-only disturbance for an official pick-and-place goal with a movable recipient."""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np


def goal_pair(problem: dict) -> tuple[str, str]:
    """Resolve the single binary placement goal to its source and movable recipient."""
    goals = problem['goal_state']
    if len(goals) != 1 or len(goals[0]) != 3 or goals[0][0].lower() not in ('on', 'in'):
        raise ValueError(f'Requires a single on/in goal, found {goals}')
    _, source, recipient = goals[0]
    recipient = problem['regions'].get(recipient, {}).get('target', recipient)
    names = {name for group in problem['objects'].values() for name in group}
    if source == recipient or not {source, recipient} <= names:
        raise ValueError(f'Requires two different movable objects, found {source}, {recipient}')
    return source, recipient


def candidate_shifts(seed: int) -> np.ndarray:
    """Generate one 8–10 cm magnitude and 16 equally spaced, seeded directions."""
    rng = np.random.default_rng(seed)
    distance = rng.uniform(.08, .10)
    angles = rng.uniform(0, 2*np.pi) + rng.permutation(16) * (2*np.pi/16)
    return distance * np.column_stack((np.cos(angles), np.sin(angles)))


def _descendant_geoms(model, root_body: str) -> set[int]:
    root = model.body(root_body).id
    bodies = {root}
    for i in range(root + 1, model.nbody):
        if int(model.body_parentid[i]) in bodies:
            bodies.add(i)
    return {i for i in range(model.ngeom) if int(model.geom_bodyid[i]) in bodies
            and (model.geom_contype[i] or model.geom_conaffinity[i])}


class MovingScene:
    """Plan a paired shift on the initial layout. Only the argument-free callback reaches execution."""

    def __init__(self, env, bddl_path: str | Path, seed: int, shifted: bool, record: dict):
        from libero.libero.envs.bddl_utils import robosuite_parse_problem

        self.env = env
        self.scene = env.env
        self.model = env.sim.model._model
        self.data = env.sim.data._data
        self.shifted = shifted
        self.record = record
        self.source, self.recipient = goal_pair(robosuite_parse_problem(str(bddl_path)))
        source_obj = self.scene.objects_dict[self.source]
        dest_obj = self.scene.objects_dict[self.recipient]
        self.source_body = self.model.body(source_obj.root_body).id
        self.dest_body = self.model.body(dest_obj.root_body).id
        joints = [self.model.joint(name).id for name in dest_obj.joints]
        free = [j for j in joints if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        if len(free) != 1:
            raise ValueError(f'Recipient requires one free joint, got {free}')
        self.qpos = int(self.model.jnt_qposadr[free[0]])
        self.qvel = int(self.model.jnt_dofadr[free[0]])
        self.source_geoms = _descendant_geoms(self.model, source_obj.root_body)
        self.dest_geoms = _descendant_geoms(self.model, dest_obj.root_body)
        self.obstacles = set()
        for obj in (*self.scene.objects_dict.values(), *self.scene.fixtures_dict.values()):
            if obj is not dest_obj:
                self.obstacles.update(_descendant_geoms(self.model, obj.root_body))
        for robot in self.scene.robots:
            self.obstacles.update(_descendant_geoms(self.model, robot.robot_model.root_body))
        self.fingers = {
            side: {self.model.geom(g).id for g in self.scene.robots[0].gripper.important_geoms[side]}
            for side in ('left_finger', 'right_finger')
        }
        # LIBERO exposes the extents and center of its flat arena through the environment.
        surfaces = [np.asarray(v)[:2] for k, v in vars(self.scene).items()
                    if k.endswith('table_full_size')]
        if len(surfaces) == 1:
            center = np.asarray(self.scene.workspace_offset)[:2]
            self.table = (center - surfaces[0]/2, center + surfaces[0]/2)
        elif self.scene.workspace_name == 'floor':
            self.table = None  # The supporting MuJoCo plane has unbounded XY.
        else:
            raise ValueError('Unsupported or ambiguous arena support footprint')

        self.initial_source = self.data.xpos[self.source_body].copy()
        self.initial_dest = self.data.xpos[self.dest_body].copy()
        self.delta = None
        self.called = False
        self.scratch = mujoco.MjData(self.model)
        for index, delta in enumerate(candidate_shifts(seed)):
            if self._clear_sweep(delta):
                self.delta = delta
                break
        self.record.update(
            seed=int(seed), shifted=bool(shifted), source=self.source, recipient=self.recipient,
            initial_source_xyz=self.initial_source.tolist(), initial_recipient_xyz=self.initial_dest.tolist(),
            eligible=self.delta is not None, candidate_count=index + 1,
            planned_delta_xy_m=self.delta.tolist() if self.delta is not None else None,
            triggered=False, applied=False,
        )

    def _clear_sweep(self, delta: np.ndarray) -> bool:
        """Check swept object contacts and arena bounds on scratch dynamics without stepping."""
        scratch = self.scratch
        scratch.qpos[:] = self.data.qpos
        for fraction in np.linspace(.1, 1., 10):
            scratch.qpos[self.qpos:self.qpos+2] = self.data.qpos[self.qpos:self.qpos+2] + fraction*delta
            mujoco.mj_forward(self.model, scratch)
            for contact in scratch.contact:
                a, b = int(contact.geom1), int(contact.geom2)
                if ((a in self.dest_geoms and b in self.obstacles) or
                        (b in self.dest_geoms and a in self.obstacles)) and contact.dist < .001:
                    return False
        if self.table is not None:
            lo, hi = self.table
            for geom in self.dest_geoms:
                # geom_aabb is geometry-local. Its enclosing world AABB is conservative.
                rot = scratch.geom_xmat[geom].reshape(3, 3)
                center, half = self.model.geom_aabb[geom].reshape(2, 3)
                origin = (scratch.geom_xpos[geom] + rot @ center)[:2]
                extent = (np.abs(rot) @ half)[:2]
                if np.any(origin-extent < lo+.005) or np.any(origin+extent > hi-.005):
                    return False
        return True

    def _grasp_evidence(self) -> dict:
        sides = set()
        for contact in self.data.contact:
            pair = {int(contact.geom1), int(contact.geom2)}
            if pair & self.source_geoms:
                sides.update(name for name, group in self.fingers.items() if group & pair)
        return dict(source_rise_m=float(self.data.xpos[self.source_body, 2]-self.initial_source[2]),
                    source_finger_contact=sorted(sides), bilateral_finger_contact=len(sides) == 2)

    def perturb(self) -> None:
        """Apply the preassigned scene change once and pause for equal closed-jaw controls."""
        if self.called:
            raise RuntimeError('Disturbance callback invoked twice')
        self.called = True
        before = self.data.xpos[self.dest_body].copy()
        self.record.update(triggered=True, control_before=int(self.scene.timestep),
                           recipient_before_xyz=before.tolist(), **self._grasp_evidence())
        if self.delta is not None and self.shifted:
            if self._clear_sweep(self.delta):
                self.data.qpos[self.qpos:self.qpos+2] += self.delta
                self.data.qvel[self.qvel:self.qvel+6] = 0
                mujoco.mj_forward(self.model, self.data)
                self.record['applied'] = True
            else:
                self.record['skip_reason'] = 'preassigned path obstructed at interruption'
        if self.delta is None:
            self.record['skip_reason'] = 'no clear path on initial layout'
        action = np.zeros(7)
        action[-1] = 1.
        for _ in range(8):
            if self.scene.timestep >= self.scene.horizon:
                break
            self.env.step(action)
        after = self.data.xpos[self.dest_body].copy()
        self.record.update(control_after=int(self.scene.timestep), recipient_after_xyz=after.tolist(),
                           actual_delta_xy_m=(after-before)[:2].tolist())

    def finish(self) -> None:
        """Append terminal pose diagnostics after the official scorer reads the outcome."""
        self.record.update(final_source_xyz=self.data.xpos[self.source_body].tolist(),
                           final_recipient_xyz=self.data.xpos[self.dest_body].tolist())
