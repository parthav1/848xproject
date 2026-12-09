"""FairConfig: the LIBERO-PRO runner's CLI (tyro) and the fields the executor and LIBERO-Dyn read."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass
class FairConfig:
    suite: str = "object"
    """LIBERO suite: object, goal, spatial."""
    perturbation: Literal['position', 'task', 'language', 'object'] = "position"
    """LIBERO-PRO perturbation."""
    num_trials: int = 5
    """Trials per task; trial i uses init state (i + trial_offset)."""
    cam_width: int = 640
    cam_height: int = 480
    no_gemini: bool = False
    """No LLM: scripted plan from the BDDL pick/place hints (smoke and fixed-plan runs)."""
    verbose: bool = False
    output_dir: str = "results/libero_pro"
    """Result JSON goes to <output_dir>/<suite>.json."""
    only_task_id: int = -1
    """If >= 0, run only this task."""
    trial_offset: int = 0
    """Added to the trial index for the env seed and the init state."""
    dev_placements: bool = False
    """Development seeds: reset again after loading the init state, so the placements are re-sampled from the
    seeded RNG instead of the official ones. Needs trial_offset >= 1000 (seeds 0-999 are kept for scored runs)."""
    trace_dir: str = ''
    """Save a per-step trace of each trial here (dyn/trace.py: gripper, aim, true object positions); analysis only."""
    trace_frames: int = 0
    """With trace_dir: also save the rendered images every N env steps."""
    freshness_timeout_s: Optional[float] = 0.5
    """Re-run SAM3 between primitives when the cached detections are older than this. None disables."""

    # perception
    use_gemini_prompts: bool = False
    """The planner VLM proposes the SAM3 prompts from the instruction and the scene image."""
    no_bddl_hints: bool = False
    """Pass only the instruction to the planner, not the BDDL pick/place names."""
    adaptive_prompts: bool = False
    """The VLM proposes adaptive_k phrasings per object; SAM3 keeps one per object."""
    adaptive_k: int = 3
    iou_dedupe: bool = False
    """Merge adaptive-prompt phrases by best-mask IoU >= 0.5 instead of centroid distance < 30 px (keeps a part beside its whole)."""
    visual_skills: tuple[str, ...] = ()
    """Use these optional camera-guided skills on matching instructions. Other instructions use the standard pipeline."""
    vote_places: bool = False
    """Bind all phrases of the place object to one location chosen by phrase-and-view vote (as picks are bound across views)."""
    language_only: bool = False
    """Nothing from the BDDL goal or the curated phrase table reaches perception: prompts come from the
    VLM and the instruction (forces use_gemini_prompts)."""
    wrist_verify: bool = False
    """Re-ground a weakly detected pick target from the home-pose wrist image (one VLM call)."""
    relation_bind: bool = False
    """With twin pick targets, take the instance that satisfies the instruction's spatial relation, from
    3D positions only."""

    # verify-and-adapt arm of the fixed-plan displacement result
    pre_close_retarget_min_cm: float = 4.0
    """Apparent target moves below this at the pre-close capture are treated as occlusion bias."""
    event_captures: bool = False
    """Capture and re-detect at pre-close and post-release."""
    scene_diff: bool = False
    """Diff detections against the plan-time binding before each keypoint primitive."""
    retarget_max_cm: float = 10.0
    """Targets that moved less than this are retargeted in place; larger moves go to recovery."""
    scene_diff_moved_cm: float = 1.5
    scene_diff_self_radius_cm: float = 12.0
    """Changes within this radius of the gripper are attributed to the robot."""
    scene_diff_unknown: bool = False
    """Report a label with no fresh evidence as 'unknown', not 'ok' at delta 0. Reporting only: the same code runs."""
    freshness_steps: int = 0
    """Run the freshness gate on env steps, not wall time, so a seed repeats: this many steps stand for 50 ms. 0: wall time."""
    post_conditions: bool = False
    """Run the plan as a tree: verify_grasp, verify_placed, search_keypoint and tilt_wrist have handlers, and a failed
    verify acts through the plan's retry and fallback, then the recovery loop. Off: they are skipped."""
    rebind_fresh: bool = False
    """At re-bind or local retry, a pick phrase missing from the fresh frame swaps to the object's best fresh phrase."""
    validator_object_snap: bool = False
    """A plan label naming an object snaps to that object's detected phrase; no snap between unrelated labels."""
    layered_recovery: bool = False
    """Repair at the lowest responsible layer (perception re-bind, local retry, replan)."""
    blind_replan: bool = True
    """Without layered recovery, a failed attempt retracts, re-detects, re-plans and re-executes (up to 2 times)."""
    max_local_retries: int = 1
    verify_placed_mode: Literal['original', 'vlm', 'geom_temporal', 'adaptive'] = 'original'
    """Post-condition placement verifier mode: original (B0), vlm (B1), geom_temporal (B2), adaptive (Ours)."""
    verify_settle_steps: int = 12
    """Normal controller steps after release before adaptive verification's first observation."""
    verify_reobs_steps: int = 10
    """Normal controller steps before a bounded second confirmation/re-observation."""
    verify_unknown_policy: Literal['pass_abstain', 'fail'] = 'pass_abstain'
    """Bounded policy when UNKNOWN persists after re-observation and optional VLM fallback."""
    drawer_band_fallback: bool = False
    """Sprint 14a: when no drawer handle is detected and the instruction names a level, aim at that level's band
    on the cabinet mask instead of the drawer phrase's centroid (libero_pro/primitives/drawer.py)."""
    relation_place: bool = False
    """Sprint 15: goal-conditioned placement. Drop the held object onto the container's support-surface centre
    (from its mask) at a height set by the held object's extent, and close a short perception loop to centre the
    held object over the container before release (libero_pro/primitives/keypoint.py). Abstains to the open-loop
    behaviour when the container mask is unavailable."""
    place_centre_iters: int = 3
    """Round 2 ablation: number of pre-release centring iterations in relation_place (0 = release-height/target only)."""
    place_centre_volume: bool = False
    """Round 2 (with relation_place): the container centre is the xy median of ALL its mask points instead of its top 2 cm band
    (a leaning / tall container's top band is displaced from the surface an object rests on)."""
    placement_mode: Literal['original', 'geometry', 'controlled'] = 'original'
    """Rack/bowl placement ablation: fit the support region, with optional guarded final descent."""
    bowl_shift_cm: Optional[float] = None
    """Goal t2/t6 stress test: scripted world-Y bowl displacement halfway through transport. 0 is the paired static control."""
    bowl_retarget: bool = False
    """Reobserve the bowl at the transport checkpoint and shift the placement aim from RGB-D."""
    avoidance_refresh_at_midplace: bool = False
    """Rebuild the avoidance map from the post-checkpoint agentview RGB-D observation."""
    object_servo: bool = False
    """Round 2 (with relation_place): the pre-release centring loop servoes the OBSERVED held object (its re-detected
    mask centroid vs the container region) instead of the end-effector xy; the corrective EE move equals the object
    residual, so off-centre grasps and slippage are absorbed (libero_pro/primitives/keypoint.py)."""
    push_pred: Literal['geom', 'vlm'] = 'geom'
    """Round 2: source of the push stop predicate. geom = observed-object residual vs the geometric aim (push_servo);
    vlm = local VLM judges the relation from one agentview frame (stops on REACHED/PAST; needs no aim or offsets)."""
    push_pred_diag: bool = False
    """Round 2 DIAGNOSTIC (changes no action): log geometric residual + VLM verdict + simulator success every 5 cm of push."""
    push_open_exact: bool = False
    """Round 2 control arm: one open-loop push of exactly the aim distance (no +11 cm margin, no re-observation, no re-aim)."""
    push_start_lateral: float = 0.0
    """Round 2 diagnostic: lateral offset (m) of the first push line (injected execution error)."""
    push_servo: bool = False
    """Round 2: push_object terminates on the perceived relation: every 5 cm of push the pushed object is re-observed
    (fresh agentview mask) and the segment push stops once the object has reached the aim along the push direction; the next attempt re-aims
    from the observed 2-D residual, and the push ends when it is < 2 cm (libero_pro/primitives/push.py; not for the
    plate/dish/tray inside-drag branch). Replaces the disabled simulator-goal poll."""
    push_coast: bool = False
    """Round 3 (with push_servo): effect estimated from the interaction history. After each push attempt the settled object
    is re-observed; its displacement beyond the in-contact stop observation (the coast after release, along the push
    direction) becomes the estimate c, and the next stop test is residual <= tol + c. c starts at 0 (= plain push_servo)."""
    drawer_pull_from_reached: bool = False
    """Sprint 14a: frontal drawer pull starts from the reached hook position, not the commanded one."""

    # perception noise (robustness sweep, libero_pro/perception/noise.py); all off by default, seeded per trial
    depth_noise_k: float = 0.0
    """Gaussian depth noise with sigma = k * z on every depth frame the robot uses (agentview and wrist)."""
    depth_dropout: float = 0.0
    """Fraction of depth pixels set to 0 (invalid) on every depth frame."""
    seg_noise_px: int = 0
    """Erode or dilate (random sign per mask) every SAM3 mask by this many pixels before its geometry."""
    calib_noise_cm: float = 0.0
    """Fixed per-trial extrinsic error of each camera: a translation of this length, random direction."""
    calib_rot_deg_per_cm: float = 0.5
    """Rotation error of the extrinsic offset, in degrees per cm of calib_noise_cm (random axis)."""
    # action-effect stress (round 3, dev runs only like the perception noise): physics the robot never reads
    phys_friction: float = 1.0
    """Multiplier on the sliding friction of every non-robot geom (objects, table): changes how far an object moves per cm of push."""
    phys_drawer_damping: float = 0.0
    """Damping (N s/m) added to every cabinet drawer joint: changes how hard a drawer is to pull."""
    # dense avoidance map (libero_pro/avoidance; spec: hybrid keypoint + voxel planning). All off by default.
    avoidance_distractor: bool = False
    """Place the existing wine bottle between the hand and plate in goal/task 1, official states 0–2."""
    avoidance: bool = False
    """Plan the free-space move of every pick and place (to the hover point above the target) through a voxel
    avoidance map built from the perception call's agentview + wrist depth, instead of a straight line. Contact
    skills and the final descents stay direct."""
    avoidance_prompt: bool = True
    """With avoidance: tell the planner about the optional avoid / margin / path slots of move_to_keypoint and
    grasp_se3. Off: the plan never sets them (defaults apply), and the prompt equals the baseline's."""
    avoidance_resolution: int = 100
    """Voxels per axis over the workspace (VoxPoser's 100^3)."""
    avoidance_margin: float = 0.04
    """Soft clearance (m) kept beyond the hard radius; a plan step's margin slot overrides it."""
    avoidance_w_avoid: float = 5.0
    """Weight of the clearance cost in A* (0 = shortest path that only respects the hard radius)."""
    avoidance_planner: Literal['astar', 'greedy'] = 'astar'
    """astar (default) or VoxPoser-style greedy descent (ablation)."""
    avoidance_unknown_as_occupied: bool = False
    """Voxels no camera has observed count as obstacles (ablation)."""
    avoidance_on_fail: Literal['recover', 'direct'] = 'recover'
    """No path: abort the attempt into the runner's recovery (retract, re-detect, rebuild the map, replan with the
    failure reason), or fall back to the direct move."""
    avoidance_waypoint_steps: int = 60
    """Controller step budget per intermediate waypoint (pass-through tolerance 1.5 cm)."""
    avoidance_log_dir: str = ''
    """Write each planned move's map, path (.npz) and debug figure (.png) here. Off when empty."""
    views: Literal['both', 'agentview', 'wrist'] = "both"
    """Cameras the robot has: both, agentview only (wrist off), or wrist only (agentview off; the home-pose
    wrist frame binds the scene and the recovery re-detects from the wrist)."""
