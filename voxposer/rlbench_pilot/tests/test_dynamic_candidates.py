"""A link can intersect the obstacle even with identical straight tool traces."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from dynamic_candidates import select_candidate


class Arm:
    """Two active joints: extension moves the tip, swivel moves an internal link."""
    def __init__(self):
        self.q = np.zeros(7)

    def get_joint_positions(self):
        return self.q.copy()

    def set_joint_positions(self, q):
        self.q = np.array(q)

    def get_joint_intervals(self):
        return [False] * 7, [[-2,4]] * 7

    def check_arm_collision(self):
        return .4 < self.q[0] < .6 and abs(self.q[1]) < .15

    def get_tip(self):
        return self

    def get_position(self):
        return [self.q[0], 0., 0.]


def test_link_collision_forces_detour_with_same_end_effector_goal():
    arm = Arm()
    ref = np.linspace(np.zeros(7), np.eye(7)[0], 21)
    path, _ = select_candidate(arm, ref, np.zeros((2,2,2)), lambda x: np.rint(x).astype(int), 1)
    np.testing.assert_allclose(arm.q, ref[0])  # planning probes must not move the live robot
    assert path is not None
    np.testing.assert_allclose(path[-1], ref[-1], atol=1e-9)
    for q in path:
        arm.set_joint_positions(q)
        assert not arm.check_arm_collision()
