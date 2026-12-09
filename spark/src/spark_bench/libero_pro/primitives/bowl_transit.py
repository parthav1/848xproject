"""The matched halfway checkpoint for static and moving bowl placement."""
import numpy as np

from spark_bench.libero_pro.perception import redetect_agentview
from spark_bench.libero_pro.primitives._common import fuzzy_get_det, transit


def bowl_transit(executor, above, label, checkpoint):
    """Split horizontal travel once and return the perceived world-XY goal correction."""
    halfway = above.copy()
    halfway[:2] = (executor._ee()[:2] + above[:2]) / 2
    transit(executor, halfway, False, steps=300, label=label)
    correction = np.zeros(3)
    if np.linalg.norm(executor._ee() - halfway) > 0.03:
        executor.trial_meta.setdefault('bowl_transits', []).append({
            'target_refresh': 'checkpoint_unreached', 'map_refreshed': False,
            'correction_xy_m': correction[:2].tolist(),
        })
        transit(executor, above, False, steps=300, label=label)
        return correction
    retarget = executor.cfg.bowl_retarget
    before = _observe(executor) if retarget else None
    checkpoint()
    after = _observe(executor) if retarget else None
    event = {'target_refresh': 'disabled', 'map_refreshed': False}
    if retarget:
        event['target_refresh'] = 'missing_detection'
        old = fuzzy_get_det(before.det_map, label) if before is not None else None
        new = after.det_map.get(old.label) if old is not None and after is not None else None
        if new is not None:
            delta_xy = np.asarray(new.position_3d)[:2] - np.asarray(old.position_3d)[:2]
            distance = np.linalg.norm(delta_xy)
            if distance > 0.12 or not np.isfinite(distance):
                event['target_refresh'] = 'association_rejected'
            elif distance >= 0.015:
                event['target_refresh'] = 'retargeted'
                correction[:2] = delta_xy
            else:
                event['target_refresh'] = 'below_threshold'
        if after is not None and executor.cfg.avoidance_refresh_at_midplace and executor._avoid is not None:
            executor._avoid.refresh_from_agentview(after)
            event['map_refreshed'] = True
    event['correction_xy_m'] = correction[:2].tolist()
    executor.trial_meta.setdefault('bowl_transits', []).append(event)
    transit(executor, above + correction, False, steps=300, label=label)
    return correction


def _observe(executor):
    if executor.sam3 is None or not executor.prompts_for_refresh:
        return None
    return redetect_agentview(executor.env, executor.sam3, executor.prompts_for_refresh,
                              executor.cfg, render_only=True)
