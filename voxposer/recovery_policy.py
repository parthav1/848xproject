"""Explicit heuristic baseline for recovery, operating on observations.

This selects an action; it does not execute motion, infer state from images, or
guarantee collision avoidance. Distances/risks and grasp state must be supplied
by perception and a robot-aware planner. `stop_motion` interrupts the old plan;
it does not certify that holding position is safe. No future event labels
or simulator intervention times are inputs.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import click


@dataclass(frozen=True)
class Observation:
    target_shift_m: float = 0.0
    robot_path_error_m: float = 0.0
    target_visible: bool = True
    grasp_required_now: bool = False
    grasp_confirmed: bool = False
    whole_arm_path_blocked: bool = False
    hold_collision_predicted: bool | None = None
    obstacle_clearance_eta_s: float | None = None
    blocked_for_s: float = 0.0
    unrelated_scene_change: bool = False


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    stop_motion: bool
    repair: str | None = None


def select_recovery(obs: Observation) -> Decision:
    """First resolve physical risk, then missing evidence, then failed progress.

    Initial experimental thresholds: target/path error 2 cm; wait at most
    2 seconds, only with a collision-free hold forecast and predicted clearance
    within 1 second. Missing hold forecasts cannot justify waiting.
    Thresholds are hypotheses to sweep, not calibrated robot safety limits.
    """
    # The moving-obstacle pilots demonstrated that holding can itself collide.
    # No retreat executor is implemented here: expose this limitation rather
    # than labeling an unverified hold/reobservation action as safe.
    if obs.hold_collision_predicted is True:
        return Decision('unresolved_risk', 'holding is predicted to collide; dynamic repair required', True, 'dynamic_motion')
    if obs.whole_arm_path_blocked:
        if not obs.target_visible:
            if obs.hold_collision_predicted is None:
                return Decision('unresolved_risk', 'hold safety unknown while path blocked and target hidden', True, 'dynamic_motion')
            return Decision(
                "reobserve", "path blocked and target state unobserved", True, "observation"
            )
        if (
            obs.obstacle_clearance_eta_s is not None
            and obs.obstacle_clearance_eta_s <= 1.0
            and obs.blocked_for_s < 2.0
            and obs.hold_collision_predicted is False
        ):
            return Decision("wait", "brief predicted obstruction", True)
        return Decision("replan", "whole-arm path obstructed", True, "motion_path")
    if not obs.target_visible:
        return Decision("reobserve", "target state unobserved", True, "observation")
    if obs.grasp_required_now and not obs.grasp_confirmed:
        return Decision("regrasp", "required grasp not confirmed", True, "grasp_stage")
    if obs.target_shift_m > 0.02:
        return Decision("replan", "target moved beyond tolerance", True, "target_map")
    if obs.robot_path_error_m > 0.02:
        return Decision("replan", "robot deviated from planned path", True, "motion_path")
    return Decision("continue", "current task conditions remain valid", False)


def baseline_replan(obs: Observation) -> Decision:
    """Replan for any reported change; illustrative decision-only comparator."""
    changed = (
        obs.target_shift_m > 0.02
        or obs.robot_path_error_m > 0.02
        or not obs.target_visible
        or (obs.grasp_required_now and not obs.grasp_confirmed)
        or obs.whole_arm_path_blocked
        or obs.hold_collision_predicted is True
        or obs.unrelated_scene_change
    )
    if changed:
        return Decision("replan", "any change triggers replanning", True, "motion_path")
    return Decision("continue", "no reported change", False)


DEMO = {
    "unchanged": Observation(),
    "irrelevant_change": Observation(unrelated_scene_change=True),
    "target_moved": Observation(target_shift_m=0.14),
    "robot_displaced": Observation(robot_path_error_m=0.08),
    "occluded_target": Observation(target_visible=False),
    "lost_grasp": Observation(grasp_required_now=True),
    "brief_obstruction": Observation(
        whole_arm_path_blocked=True, obstacle_clearance_eta_s=0.5, hold_collision_predicted=False
    ),
    "persistent_obstruction": Observation(whole_arm_path_blocked=True),
    "wait_budget_exhausted": Observation(
        whole_arm_path_blocked=True, obstacle_clearance_eta_s=0.5, blocked_for_s=2.0
    ),
}


@click.command()
@click.option("--observations", type=click.Path(exists=True, path_type=Path))
def main(observations):
    """Print decision traces for supplied JSON observations or diagnostic inputs.

    JSON format: {"name": {"target_shift_m": 0.14, ...}, ...}.
    Outputs are policy decisions, not measured robot outcomes/success rates.
    """
    states = (
        {
            name: Observation(**value)
            for name, value in json.loads(observations.read_text()).items()
        }
        if observations
        else DEMO
    )
    for name, obs in states.items():
        print(
            json.dumps(
                {
                    "case": name,
                    "observation": asdict(obs),
                    "failure_conditioned": asdict(select_recovery(obs)),
                    "replan_on_any_change": asdict(baseline_replan(obs)),
                    "open_loop": asdict(Decision("continue", "no feedback", False)),
                    "evidence": "diagnostic decision trace; no robot execution",
                }
            )
        )


if __name__ == "__main__":
    main()
