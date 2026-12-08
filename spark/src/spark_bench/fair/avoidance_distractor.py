"""Task-1 dev fixture and evaluation-only observations for plate-on-stove."""

from contextlib import contextmanager
from itertools import product

import mujoco
import numpy as np


class BottleDistractor:
    """Place the existing wine bottle, then sample robot contact at each completed control step."""

    def __init__(self, env):
        self.env = env
        self.model, self.data = env.sim.model._model, env.sim.data._data
        self.bottle = self.model.body("wine_bottle_1_main").id
        plate = self.model.body("plate_1_main").id
        site = self.model.site("gripper0_grip_site").id
        joint = int(self.model.body_jntadr[self.bottle])
        if self.model.body_jntnum[self.bottle] != 1 or self.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("Expected a single free joint on the task-1 wine bottle")

        ee = self.data.site_xpos[site].copy()
        target = self.data.xpos[plate].copy()
        initial = self.data.xpos[self.bottle].copy()
        # Classify every geom once. A bottle mesh may live in a child body.
        ancestors = []
        for b in range(self.model.nbody):
            lineage = []
            while b:
                lineage.append(b)
                b = int(self.model.body_parentid[b])
            ancestors.append(lineage)
        self.is_bottle = np.array([self.bottle in ancestors[b] for b in self.model.geom_bodyid])
        robot_prefix = ("robot0_", "gripper0_", "mount0_")
        self.is_robot = np.array([any(self.model.body(i).name.startswith(robot_prefix) for i in ancestors[b])
                                  for b in self.model.geom_bodyid])

        # Prefer the midpoint. Native tableware can occupy the center line.
        # Probe table-height placements, without stepping physics or changing any other object.
        q = int(self.model.jnt_qposadr[joint])
        v = int(self.model.jnt_dofadr[joint])
        desired = initial.copy()
        table = np.array([self.model.body(b).name == "table" for b in self.model.geom_bodyid])
        delta = target[:2] - ee[:2]
        length = np.linalg.norm(delta)
        if length < 1e-6:
            raise ValueError("Hand and plate coincide in the tabletop plane")
        normal = np.array([-delta[1], delta[0]]) / length
        fractions = (.5, .45, .55, .4, .6, .35, .65, .3, .7, .25, .75, .2, .8)
        offsets = (0., .01, -.01, .02, -.02, .03, -.03)
        # Ties resolve deterministically across policies. Prefer the center line
        # before considering a shifted line up to one bottle radius away.
        for offset, fraction in product(offsets, fractions):
            desired[:2] = ee[:2] + fraction * delta + offset * normal
            self.data.qpos[q:q+3] = desired
            mujoco.mj_forward(self.model, self.data)
            if not any(c.dist <= 0 and (
                (self.is_bottle[c.geom1] and not table[c.geom2]) or
                (self.is_bottle[c.geom2] and not table[c.geom1])
            ) for c in self.data.contact[:self.data.ncon]):
                break
        else:
            raise ValueError("No clear bottle position between the hand and plate")
        desired[2] += 0.01
        self.data.qpos[q:q+3] = desired
        self.data.qvel[v:v+6] = 0
        mujoco.mj_forward(self.model, self.data)
        for _ in range(20):
            env.step(np.zeros(7))
        self.start = self.data.xpos[self.bottle].copy()
        settle_xy_m = float(np.linalg.norm(self.start[:2] - desired[:2]))
        if settle_xy_m > .015:
            raise ValueError(f"Bottle failed to settle on the specified corridor (drift {settle_xy_m:.3f} m)")
        self.record = dict(
            fixture="goal_task1_wine_bottle_corridor_v1", settle_steps=20,
            segment_fraction=fraction, lateral_offset_m=offset, setup_drift_xy_m=settle_xy_m,
            ee_before_m=ee.tolist(), plate_before_m=target.tolist(),
            bottle_before_m=initial.tolist(), bottle_commanded_m=desired.tolist(),
            bottle_start_m=self.start.tolist(), plate_start_m=self.data.xpos[plate].tolist(),
            bottle_final_m=self.start.tolist(), max_displacement_m=0.0, final_displacement_m=0.0,
            observed_control_steps=0, robot_bottle_contact_steps=0, first_contact_step=None,
        )

    def _observe(self):
        rec, data = self.record, self.data
        rec["observed_control_steps"] += 1
        displacement = float(np.linalg.norm(data.xpos[self.bottle] - self.start))
        rec["max_displacement_m"] = max(rec["max_displacement_m"], displacement)
        for c in data.contact[:data.ncon]:
            a, b = c.geom1, c.geom2
            if c.dist <= 0 and ((self.is_bottle[a] and self.is_robot[b]) or
                                (self.is_bottle[b] and self.is_robot[a])):
                rec["robot_bottle_contact_steps"] += 1
                if rec["first_contact_step"] is None:
                    rec["first_contact_step"] = rec["observed_control_steps"]
                break

    @contextmanager
    def observe(self):
        """Monitor executed actions without changing them or exposing fixture state to the planner."""
        original = self.env.step

        def measured_step(action):
            observation = original(action)
            self._observe()
            return observation

        self.env.step = measured_step
        try:
            yield
        finally:
            self.env.step = original
            final = self.data.xpos[self.bottle].copy()
            self.record["bottle_final_m"] = final.tolist()
            self.record["final_displacement_m"] = float(np.linalg.norm(final - self.start))
            self.record["max_displacement_m"] = max(self.record["max_displacement_m"],
                                                    self.record["final_displacement_m"])
