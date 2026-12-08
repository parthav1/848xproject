"""Enable native scene monitoring unless the original camera landmark is confidently stationary."""
from copy import copy

import numpy as np

from spark_bench.libero_pro.moving_policy import interrupt_destination


def gated_interrupt(executor, label, target, *, arm, perturb, record, frontier=None):
    """Use the existing displacement estimator only as a motion classifier."""
    if arm != 'gated':
        return interrupt_destination(executor, label, target, arm=arm, perturb=perturb, record=record,
                                     frontier=frontier)
    if record.get('interrupted'):
        return target

    # The frozen tracker writes its proposed waypoint onto the executor. Run it on a
    # shallow copy so the real executor keeps its original binding and waypoint.
    measurement_executor = copy(executor)
    interrupt_destination(measurement_executor, label, target, arm='track', perturb=perturb, record=record)
    estimate = record.get('estimated_delta_m')
    threshold_cm = executor.cfg.scene_diff_moved_cm
    stationary = estimate is not None and np.linalg.norm(estimate[:2]) * 100 <= threshold_cm
    executor.cfg = copy(executor.cfg)
    executor.cfg.scene_diff = not stationary
    record.update(arm='gated', stationary_certified=bool(stationary), threshold_cm=float(threshold_cm),
                  selected_behavior='stale' if stationary else 'native')
    return target
