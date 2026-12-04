"""Remove zero-length segments before PyRep's arc-length interpolation.

The installed PyRep divides by consecutive path lengths. Identical consecutive
joint configurations have equal arc lengths and produce NaN in that division.
This adapter changes no nonzero segment and never repairs nonfinite values.
"""
import numpy as np
from pyrep.robots.configuration_paths.arm_configuration_path import ArmConfigurationPath


class NonDuplicatePath(ArmConfigurationPath):
    def __init__(self, arm, path_points):
        points = np.asarray(path_points).reshape(-1, arm.get_joint_count())
        keep = np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]
        super().__init__(arm, points[keep].reshape(-1))

    def step(self):
        if len(self) == 1:
            if self._path_done:
                raise RuntimeError('This path has already been completed.')
            self._joint_position_action = self._path_points.copy()
            self._arm.set_joint_target_positions(self._joint_position_action)
            self._path_done = True
            return True
        return super().step()


def install():
    import pyrep.robots.arms.arm as module
    module.ArmConfigurationPath = NonDuplicatePath
