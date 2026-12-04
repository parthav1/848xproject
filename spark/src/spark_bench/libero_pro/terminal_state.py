"""Analysis-only record of the simulator state after the official success read.
Nothing here feeds the system: it runs after the trial is scored, reads qpos only (no physics, no
rendering, no random draws), and its output is stored in trial_meta for failure diagnosis.
"""
from __future__ import annotations
import mujoco

_FREE, _SLIDE, _HINGE = int(mujoco.mjtJoint.mjJNT_FREE), int(mujoco.mjtJoint.mjJNT_SLIDE), int(mujoco.mjtJoint.mjJNT_HINGE)


def read_terminal_state(model, data) -> dict:
    """Return {"joints": {name: qpos} for slide/hinge joints, "bodies": {name: [x, y, z]} for free joints}."""
    joints: dict = {}
    bodies: dict = {}
    for j in range(int(model.njnt)):
        jt = int(model.jnt_type[j])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint{j}"
        adr = int(model.jnt_qposadr[j])
        if jt in (_SLIDE, _HINGE):
            joints[name] = round(float(data.qpos[adr]), 5)
        elif jt == _FREE:
            b = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.jnt_bodyid[j])) or f"body{j}"
            bodies[b] = [round(float(x), 4) for x in data.qpos[adr:adr + 3]]
    return {"joints": joints, "bodies": bodies}
