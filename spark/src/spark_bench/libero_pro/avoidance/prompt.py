"""Planner prompt note for the avoidance slots (spec section 5). Appended to the system prompt only when the runner
sets SPARK_AVOIDANCE_PROMPT=1 (cfg.avoidance with cfg.avoidance_prompt); otherwise the prompt is unchanged."""
from __future__ import annotations

import os

AVOIDANCE_NOTE = """
COLLISION AVOIDANCE: the robot plans a collision-free path to every move_to_keypoint and grasp_se3 target through a
3D map of the scene built from depth, so do not add extra waypoints or high detours to go around objects.
Optional parameters of move_to_keypoint and grasp_se3 (leave them out unless a step needs extra care):
  avoid: "all" (default) | "none" | [label, ...]  - which detected objects the path keeps clear of; "none" moves in a
         straight line
  margin: float, metres (default 0.04)  - extra clearance from obstacles; use 0.06-0.08 near fragile, tall or
          tippable objects (a wine bottle, a stacked bowl)
  path: "planned" (default) | "direct"  - "direct" moves in a straight line
Contact skills (push_object, open_drawer, pull, turn_knob, rotate, screw, wipe) always move directly.
"""


def enabled() -> bool:
    return os.environ.get('SPARK_AVOIDANCE_PROMPT', '').strip() == '1'


def with_avoidance_note(system_prompt: str) -> str:
    """The system prompt with the avoidance note appended when enabled; unchanged otherwise."""
    return system_prompt.rstrip('\n') + '\n' + AVOIDANCE_NOTE if enabled() else system_prompt
