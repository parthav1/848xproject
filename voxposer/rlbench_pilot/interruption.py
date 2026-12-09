"""Refresh an active VoxPoser motion when its target map moves during a stop."""

from functools import wraps
import numpy as np


class TargetMoved(Exception):
    """Unwind the remaining waypoints of the active execute() call."""


def map_center(value_map):
    """Centroid of the peak-valued voxels, in continuous voxel coordinates."""
    values = np.asarray(getattr(value_map, "array", value_map))
    if values.ndim != 3 or not np.isfinite(values).all() or values.max() <= 0:
        raise ValueError("Expected a finite, nonempty 3-D affordance map")
    return np.argwhere(values == values.max()).mean(axis=0)


def install_resume_monitor(lmps, interface, env, poll_resume, replan, events,
                           threshold_m=0.03, max_replans=3):
    """At a signalled resume, check a fresh affordance map before continuing.

    poll_resume() returns True once per interruption, after refreshing env.latest_obs.
    The language program and completed high-level actions stay intact. Only the
    current execute call can be restarted. Coordinates use the actual map bounds.
    """
    variables = lmps["composer_ui"]._variable_vars
    execute = variables["execute"]
    scale = (env.workspace_bounds_max - env.workspace_bounds_min) / (interface._map_size - 1)

    @wraps(execute)
    def monitored(movable_obs_func, affordance_map=None, *args, **maps):
        if affordance_map is None:
            return execute(movable_obs_func, None, *args, **maps)
        apply = env.apply_action
        anchor = None
        restarts = 0

        def current_map():
            nonlocal anchor
            value_map = affordance_map()
            anchor = map_center(value_map)
            return value_map

        def checked_action(action):
            output = apply(action)
            if poll_resume():
                fresh = map_center(affordance_map())
                shift = float(np.linalg.norm((fresh - anchor) * scale))
                changed = shift > threshold_m and replan
                events.append(dict(map_shift_m=shift, threshold_m=threshold_m,
                                   replan=changed, old_voxel=anchor.tolist(),
                                   observed_voxel=fresh.tolist(),
                                   observed_ee_m=env.get_ee_pos().tolist()))
                if changed:
                    raise TargetMoved()
            return output

        env.apply_action = checked_action
        try:
            while True:
                try:
                    return execute(movable_obs_func, current_map, *args, **maps)
                except TargetMoved:
                    restarts += 1
                    if restarts > max_replans:
                        raise RuntimeError("Target exceeded bounded replanning attempts")
        finally:
            env.apply_action = apply

    variables["execute"] = monitored
