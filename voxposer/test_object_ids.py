"""decisions.md 30: exclusive object ids. Plain python: python test_object_ids.py"""
import unittest

from run_voxposer import exclusive_object_ids


class ExclusiveIds(unittest.TestCase):
    def test_lid_is_not_part_of_saucepan(self):
        # RLBench TakeLidOffSaucepan tree: saucepan(1) -> grasp_point(2) -> Force_sensor(3) -> saucepan_lid(4) -> visual(5)
        #                                  saucepan(1) -> saucepan_visual(6), success(7)
        upstream = {'saucepan': [1, 2, 3, 4, 5, 6, 7], 'saucepan_lid': [4, 5]}
        self.assertEqual(exclusive_object_ids(upstream), {'saucepan': [1, 2, 3, 6, 7], 'saucepan_lid': [4, 5]})

    def test_disjoint_objects_unchanged(self):
        upstream = {'bin': [1, 2], 'rubbish': [3, 4], 'tomato1': [5]}
        self.assertEqual(exclusive_object_ids(upstream), upstream)


if __name__ == '__main__':
    unittest.main()
