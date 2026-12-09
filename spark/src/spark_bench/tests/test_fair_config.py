"""FairConfig field contract: exactly the fields the LIBERO-PRO runner, the no-LLM smoke path and
the LIBERO-Dyn arms (DynConfig subclasses FairConfig) read."""
import dataclasses

KEPT = {
    # runner and protocol
    'suite', 'perturbation', 'num_trials', 'cam_width', 'cam_height', 'no_gemini', 'verbose',
    'output_dir', 'only_task_id', 'trial_offset', 'freshness_timeout_s',
    'trace_dir', 'trace_frames',
    # perception arms (headline: adaptive + wrist verify + relation bind; language-only control)
    'use_gemini_prompts', 'no_bddl_hints', 'adaptive_prompts', 'adaptive_k', 'iou_dedupe', 'vote_places', 'language_only',
    'wrist_verify', 'relation_bind', 'visual_skills',
    # verify-and-adapt arm of the fixed-plan displacement result (LIBERO-Dyn: --event-captures --scene-diff
    # --layered-recovery)
    'pre_close_retarget_min_cm', 'event_captures', 'scene_diff', 'retarget_max_cm', 'scene_diff_moved_cm',
    'scene_diff_self_radius_cm', 'layered_recovery', 'max_local_retries', 'scene_diff_unknown', 'freshness_steps',
    'rebind_fresh', 'validator_object_snap',
    # post-condition handlers, recovery (blind replan / ladder / none), dev placements
    'post_conditions', 'blind_replan', 'dev_placements',
    # perception-noise sweep (libero_pro/perception/noise.py)
    'depth_noise_k', 'depth_dropout', 'seg_noise_px', 'calib_noise_cm', 'phys_friction', 'push_coast', 'phys_drawer_damping', 'calib_rot_deg_per_cm', 'views',
    # Sprint 12 placement-verifier arms, Sprint 14a drawer level band fallback
    'verify_placed_mode', 'verify_settle_steps', 'verify_reobs_steps', 'verify_unknown_policy',
    'drawer_band_fallback',
    'drawer_pull_from_reached',
    # Sprint 15 goal-conditioned placement controller
    'placement_mode',
    'bowl_shift_cm', 'bowl_retarget', 'avoidance_refresh_at_midplace',
    'relation_place', 'object_servo', 'place_centre_iters', 'place_centre_volume', 'push_servo', 'push_pred', 'push_open_exact', 'push_start_lateral', 'push_pred_diag',
    # dense avoidance map for the free-space moves (libero_pro/avoidance/, docs/AVOIDANCE.md)
    'avoidance', 'avoidance_prompt', 'avoidance_resolution', 'avoidance_margin', 'avoidance_w_avoid',
    'avoidance_planner', 'avoidance_unknown_as_occupied', 'avoidance_on_fail', 'avoidance_waypoint_steps',
    'avoidance_log_dir', 'avoidance_distractor',
}


def test_fair_config_is_the_contract():
    from spark_bench.fair.config import FairConfig
    fields = {f.name for f in dataclasses.fields(FairConfig)}
    assert fields == KEPT, (sorted(KEPT - fields), sorted(fields - KEPT))
