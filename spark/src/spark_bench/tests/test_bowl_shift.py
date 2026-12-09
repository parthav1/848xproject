import sys
import unittest
from types import SimpleNamespace as Namespace
from unittest.mock import Mock, patch

import numpy as np

from spark_bench.fair.bowl_shift import bowl_shift


class TestBowlShift(unittest.TestCase):
    def setUp(self):
        model = Namespace(body_jntadr=[0], body_jntnum=[1], jnt_type=[0],
                          jnt_qposadr=[0], jnt_dofadr=[0])
        self.data = Namespace(qpos=np.array([0.1, 0.2, 0.9, 1., 0., 0., 0.]), qvel=np.ones(6))
        sim = Namespace(model=Namespace(_model=model, body_name2id=Mock(return_value=0)),
                        data=Namespace(_data=self.data), forward=Mock())
        self.env = Namespace(sim=sim, env=Namespace(timestep=130))
        self.meta = {}
        module = Namespace(mjtJoint=Namespace(mjJNT_FREE=0))
        patched = patch.dict(sys.modules, mujoco=module)
        patched.start()
        self.addCleanup(patched.stop)

    def test_intervention_is_once_and_only_at_checkpoint(self):
        with bowl_shift(self.env, 6, self.meta):
            self.assertFalse(self.meta['bowl_shift']['triggered'])
            self.assertAlmostEqual(self.data.qpos[1], 0.2)
            self.env._bowl_shift_checkpoint()
            self.env._bowl_shift_checkpoint()
            np.testing.assert_allclose(self.data.qpos, [0.1, 0.26, 0.9, 1., 0., 0., 0.])
            np.testing.assert_allclose(self.data.qvel, 0)
        self.assertFalse(hasattr(self.env, '_bowl_shift_checkpoint'))
        self.env.sim.forward.assert_called_once_with()
        self.env.sim.model.body_name2id.assert_called_once_with('akita_black_bowl_1_main')
        self.assertEqual(self.meta['bowl_shift']['sim_step'], 130)

    def test_static_checkpoint_does_not_change_physics(self):
        with bowl_shift(self.env, 0, self.meta):
            self.env._bowl_shift_checkpoint()
        event = self.meta['bowl_shift']
        self.assertTrue(event['triggered'])
        self.assertEqual(event['before_xyz'], event['after_xyz'])
        np.testing.assert_allclose(self.data.qvel, 1)
        self.env.sim.forward.assert_not_called()

    def test_cleanup_on_failed_trial(self):
        with self.assertRaises(RuntimeError), bowl_shift(self.env, 6, self.meta):
            raise RuntimeError('trial failed')
        self.assertFalse(hasattr(self.env, '_bowl_shift_checkpoint'))
        self.assertFalse(self.meta['bowl_shift']['triggered'])
