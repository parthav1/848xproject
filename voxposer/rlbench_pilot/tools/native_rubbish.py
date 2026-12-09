"""Measure incidental motion of the two native distractors in PutRubbishInBin."""

import numpy as np
from pyrep.objects.shape import Shape


class TomatoMotion(dict):
    """Track maximum and final displacement from each tomato's reset position."""

    def __init__(self, env):
        super().__init__()
        self.objects = [Shape("tomato1"), Shape("tomato2")]
        self.pyrep = env.rlbench_env._scene.pyrep
        self.step = self.pyrep.step
        start = np.stack([s.get_position() for s in self.objects])
        self["initial_m"] = start.tolist()
        self["max_displacement_m"] = [0., 0.]
        self["final_displacement_m"] = [0., 0.]
        self["physics_ticks"] = 0

        def observe():
            self.step()
            self["physics_ticks"] += 1
            delta = np.linalg.norm(np.stack([s.get_position() for s in self.objects]) - start, axis=1)
            self["final_displacement_m"] = delta.tolist()
            self["max_displacement_m"] = np.maximum(delta, self["max_displacement_m"]).tolist()

        self.pyrep.step = observe

    def close(self):
        self.pyrep.step = self.step
