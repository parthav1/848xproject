import unittest

import numpy as np

from spark_bench.libero_pro.primitives.placement_geometry import lower_to_support, support_point


class FakeArm:
    def __init__(self, floor=-np.inf, reach_hover=True):
        self.position = np.zeros(3)
        self.floor = floor
        self.reach_hover = reach_hover
        self.commands = []

    def _ee(self):
        return self.position

    def _move_to(self, target, gripper_open, steps):
        self.commands.append((target.copy(), gripper_open, steps))
        if self.reach_hover:
            self.position[:] = target
            self.position[2] = max(self.position[2], self.floor)


class TestPlacementGeometry(unittest.TestCase):
    def test_rack_uses_lower_slats_and_excludes_floor_points(self):
        y = np.repeat(np.linspace(-0.1, 0.1, 30), 10)
        x = np.tile(np.linspace(-0.03, 0.03, 10), 30)
        rack = np.column_stack((x, y, 1.15 + 0.5 * y))
        floor = np.zeros((600, 3))
        aim = support_point(np.vstack((rack, floor)), 1.20, 'wine rack')
        self.assertAlmostEqual(aim[0], 0.0)
        self.assertLess(aim[1], -0.025)
        self.assertGreater(aim[2], 1.10)
        self.assertLess(aim[2], 1.15)

    def test_bowl_fits_rim_and_uses_interior_height(self):
        angle = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        rim = np.column_stack((0.2 + 0.06 * np.cos(angle),
                               0.3 + 0.06 * np.sin(angle), np.full(120, 0.94)))
        interior = np.tile([0.2, 0.3, 0.906], (50, 1))
        points = np.vstack((rim, interior))
        np.testing.assert_allclose(support_point(points, 0.94, 'bowl'), [0.2, 0.3, 0.906])
        self.assertIsNone(support_point(rim, 0.94, 'bowl'))
        self.assertIsNone(support_point(np.vstack((rim[:35], interior)), 0.94, 'bowl'))

    def test_controlled_descent_stops_on_measured_stall(self):
        arm = FakeArm(floor=1.016)
        self.assertEqual(lower_to_support(arm, np.array([0.2, 0.3, 1.])), 'descent_stalled')
        self.assertLess(len(arm.commands), 6)
        self.assertAlmostEqual(arm.position[2], arm.floor)
        self.assertTrue(all(not open_gripper for _, open_gripper, _ in arm.commands))

    def test_controlled_descent_is_bounded_and_requires_hover(self):
        arm = FakeArm()
        self.assertEqual(lower_to_support(arm, np.array([0.2, 0.3, 1.])), 'probe_complete')
        self.assertEqual(len(arm.commands), 6)
        self.assertAlmostEqual(arm.position[2], 0.995)

        arm = FakeArm(reach_hover=False)
        self.assertEqual(lower_to_support(arm, np.array([0.2, 0.3, 1.])), 'hover_unreached')
        self.assertEqual(len(arm.commands), 1)
