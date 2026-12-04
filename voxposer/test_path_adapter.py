import unittest

import numpy as np

from path_adapter import NonDuplicatePath


class Arm:
    def get_joint_count(self):
        return 2

    def set_joint_target_positions(self, values):
        self.target = values.copy()


class PathTests(unittest.TestCase):
    def test_only_zero_length_segments_removed(self):
        points = np.array([[0., 1.], [0., 1.], [0.1, 1.], [0.1, 1.], [0., 1.]])
        path = NonDuplicatePath(Arm(), points.reshape(-1))
        np.testing.assert_array_equal(path._path_points.reshape(-1, 2), points[[0, 2, 4]])

    def test_nonzero_segments_preserved_exactly(self):
        points = np.array([[0., 0.], [1e-14, 0.], [0.2, 0.3]])
        path = NonDuplicatePath(Arm(), points.reshape(-1))
        np.testing.assert_array_equal(path._path_points, points.reshape(-1))

    def test_zero_length_finishes_without_rml(self):
        arm = Arm()
        path = NonDuplicatePath(arm, [0.2, 0.3, 0.2, 0.3])
        self.assertTrue(path.step())
        np.testing.assert_array_equal(arm.target, [0.2, 0.3])
        with self.assertRaises(RuntimeError):
            path.step()


if __name__ == '__main__':
    unittest.main()
