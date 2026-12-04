"""Decision invariants; these do not validate robot recovery performance."""

import unittest
from dataclasses import replace

from recovery_policy import Observation, baseline_replan, select_recovery


class RecoveryPolicyTests(unittest.TestCase):
    def test_unrelated_changes_do_not_interrupt_valid_task(self):
        original = Observation()
        changed = replace(original, unrelated_scene_change=True)
        self.assertEqual(select_recovery(original), select_recovery(changed))
        self.assertEqual(baseline_replan(changed).action, "replan")

    def test_motion_risk_takes_priority_over_grasp_recovery(self):
        state = Observation(whole_arm_path_blocked=True, grasp_required_now=True)
        result = select_recovery(state)
        self.assertTrue(result.stop_motion)
        self.assertEqual(result.repair, "motion_path")

    def test_missing_target_evidence_prevents_regrasp(self):
        state = Observation(target_visible=False, grasp_required_now=True)
        self.assertEqual(select_recovery(state).action, "reobserve")

    def test_occluded_target_and_blockage_hold_for_observation(self):
        state = Observation(target_visible=False, whole_arm_path_blocked=True, hold_collision_predicted=False)
        result = select_recovery(state)
        self.assertTrue(result.stop_motion)
        self.assertEqual(result.action, "reobserve")

    def test_pregrasp_stage_does_not_require_existing_grasp(self):
        state = Observation(grasp_required_now=False, grasp_confirmed=False)
        self.assertEqual(select_recovery(state).action, "continue")
        self.assertEqual(
            select_recovery(replace(state, grasp_required_now=True)).action, "regrasp"
        )

    def test_wait_has_a_finite_budget(self):
        state = Observation(whole_arm_path_blocked=True, obstacle_clearance_eta_s=0.5, hold_collision_predicted=False)
        self.assertEqual(select_recovery(state).action, "wait")
        self.assertEqual(
            select_recovery(replace(state, blocked_for_s=2.0)).action, "replan"
        )

    def test_unknown_clearance_does_not_assume_obstacle_will_leave(self):
        state = Observation(whole_arm_path_blocked=True)
        self.assertEqual(select_recovery(state).action, "replan")

    def test_short_obstacle_eta_is_not_proof_holding_is_safe(self):
        state = Observation(whole_arm_path_blocked=True, obstacle_clearance_eta_s=.5)
        self.assertNotEqual(select_recovery(state).action, 'wait')

    def test_predicted_hold_collision_is_explicitly_unresolved(self):
        state = Observation(whole_arm_path_blocked=True, hold_collision_predicted=True,
                            obstacle_clearance_eta_s=.5, target_visible=False)
        self.assertEqual(select_recovery(state).action, 'unresolved_risk')

    def test_occlusion_with_unknown_hold_safety_does_not_request_a_hold(self):
        state = Observation(whole_arm_path_blocked=True, target_visible=False)
        self.assertEqual(select_recovery(state).action, 'unresolved_risk')

    def test_target_and_robot_deviation_repair_different_components(self):
        target = select_recovery(Observation(target_shift_m=0.14))
        robot = select_recovery(Observation(robot_path_error_m=0.14))
        self.assertEqual(target.repair, "target_map")
        self.assertEqual(robot.repair, "motion_path")

    def test_small_target_noise_does_not_cause_replanning(self):
        self.assertEqual(
            select_recovery(Observation(target_shift_m=0.01)).action, "continue"
        )


if __name__ == "__main__":
    unittest.main()
