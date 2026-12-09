import unittest

from audit_placement import compare, read_episode, terminal_table_measure


class PlacementAuditTests(unittest.TestCase):
    def setUp(self):
        states = ['a' * 64] * 50
        self.manifest = {'2': {'states': states}}
        self.meta = {'official_reset_sha256': states[25], 'success': False,
                     'bowl_shift': {'triggered': False, 'requested_shift_cm': 6},
                     'avoidance_maps': [{'error': 'missing depth'}]}

    def read(self):
        return read_episode(self.meta, 'dynamic/moving/retarget_fresh_map', 2, 25, self.manifest, 6)

    def test_failed_approach_and_empty_map_stay_in_the_denominator(self):
        self.meta['error'] = 'attempted to step a terminated episode'
        episode = self.read()
        self.assertFalse(episode['checkpoint'])
        self.assertFalse(episode['fresh_map_fused'])
        self.assertFalse(episode['infrastructure_review'])
        result = compare([episode], [{**episode, 'success': True}], (2,), 'first', 'second')
        self.assertEqual((result['matched'], result['gains'], result['losses']), (1, 1, 0))

    def test_rebuild_requires_real_fusion_and_prescribed_displacement(self):
        self.meta['bowl_shift'].update(triggered=True, before_xyz=[0, 0, 1], after_xyz=[0, .06, 1])
        self.meta['bowl_transits'] = [{'target_refresh': 'retargeted', 'map_refreshed': True,
                                      'correction_xy_m': [0, .06]}]
        self.assertTrue(self.read()['map_refresh_requested'])
        self.assertFalse(self.read()['fresh_map_fused'])
        self.meta['avoidance_maps'].append({'n_points': 200, 'frames': ['agentview_midplace']})
        self.assertTrue(self.read()['fresh_map_fused'])
        self.meta['bowl_shift']['after_xyz'] = [0, 0, 1]
        with self.assertRaisesRegex(ValueError, 'measured shift'):
            self.read()

    def test_table_coordinates_use_oriented_box(self):
        geometry = {'table_rotation': [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
                    'table_center_xyz': [0, 0, 1], 'table_half_size': [.5, .2, .025]}
        margin, height = terminal_table_measure([.25, .4, 1.035], geometry)
        self.assertAlmostEqual(margin, -.05)
        self.assertAlmostEqual(height, .01)


if __name__ == '__main__':
    unittest.main()
