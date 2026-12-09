"""Check how much of the bottle is visible before and after hand staging in Goal 1, state 0.

Run from the 848x project root after sourcing .cache/spark-avoidance-env.sh.
The clear control moves 14 cm toward positive world X from the staged position,
away from the bottle. This direction and distance were chosen before running it.
"""
import json
from pathlib import Path
import runpy

import numpy as np
from spark_bench.fair.config import FairConfig
from spark_bench.fair.env import ProSuite, make_env
from spark_bench.libero_pro.avoidance import AvoidanceMapBuilder, CameraFrame
from spark_bench.libero_pro.avoidance.executor_hook import avoidance_config, robot_points
from spark_bench.libero_pro.executor import LiberoExecutor


PROBE = runpy.run_path("spark/html_experiments/avoidance_probe/probe_frames.py")
BOTTLE = "wine_bottle_1_main"
OUT = Path(__file__).with_name("measurement.json")


def observe(env, cfg):
    """Build the native unlabeled depth map. Look up simulation labels afterward for diagnosis."""
    model, data = env.sim.model._model, env.sim.data._data
    shots = PROBE["capture"](env, cfg)
    frames = [CameraFrame(s["depth"], s["cam"].pos, s["cam"].mat, s["cam"].fovy, name=s["name"]) for s in shots]
    builder = AvoidanceMapBuilder(avoidance_config(cfg)).fuse(frames)
    robot = robot_points(model, data)
    grid = builder.build(robot_points=robot)
    labels = PROBE["label_images"](model, shots)
    bottle_id = labels.index(BOTTLE)
    bottle = PROBE["gt_point_labels"](builder, shots) == bottle_id
    keep = builder.obstacle_points(robot_points=robot, return_mask=True)
    retained = builder.points[keep & bottle]
    above_table = builder.points[:, 2] > builder.table_z + builder.cfg.table_clearance
    return grid, dict(
        bottle_pixels={s["name"]: int(np.sum(s["lab"] == bottle_id)) for s in shots},
        bottle_points_within_map=int(bottle.sum()),
        bottle_points_after_table=int((bottle & above_table).sum()),
        bottle_points_retained=len(retained),
        retained_height_above_table_cm=(100 * (np.max(retained[:, 2]) - builder.table_z) if len(retained) else None),
        occupied_voxels=int(grid.occupancy.sum()),
    )


def screen(before, current, start, goal):
    """Use the native blocked-voxel grids without segmentation, current object locations, or labels."""
    points = np.linspace(start, goal, 201)
    assert before.in_bounds(points).all() and current.in_bounds(points).all()
    early, latest = before.is_blocked(points), current.is_blocked(points)
    return dict(start=start.tolist(), goal=goal.tolist(), samples=len(points),
                before_staging=int(early.sum()), after_staging=int(latest.sum()),
                either_view=int((early | latest).sum()))


def clear_transit(ex, target, bid, reference_position):
    """Run the one clear control directly and count palm, finger or arm contact with the bottle."""
    env, model, data = ex.env, ex.model, ex.data
    observed = contact = 0
    peak = 0.0
    original = env.sim.step
    is_robot = [model.body(i).name.startswith(("robot0_", "gripper0_", "mount0_")) for i in range(model.nbody)]

    def step(*args, **kwargs):
        nonlocal observed, contact, peak
        result = original(*args, **kwargs)
        observed += 1
        for c in data.contact[:data.ncon]:
            a, b = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
            if (a == bid and is_robot[b]) or (b == bid and is_robot[a]):
                contact += 1
                break
        peak = max(peak, float(np.linalg.norm(data.xpos[bid] - reference_position)))
        return result

    env.sim.step = step
    try:
        endpoint_error = ex._move_to(target, True, steps=200)
        for _ in range(20):
            env.step(np.array([0., 0., 0., 0., 0., 0., -1.]))
    finally:
        env.sim.step = original
    return dict(physics_steps=observed, robot_bottle_contact_steps=contact, max_bottle_displacement_m=peak,
                end_transit_error_m=float(endpoint_error), final_tilt_deg=float(np.degrees(
                    np.arccos(np.clip(data.xmat[bid].reshape(3, 3)[2, 2], -1., 1.)))))


def main():
    cfg = FairConfig(cam_width=256, cam_height=192)
    suite = ProSuite("libero_goal", "libero_goal_task")
    env = make_env(suite.get_task_bddl_file_path(1), cfg)
    try:
        env.seed(0)
        env.reset()
        env.set_init_state(suite.get_task_init_states(1)[0])
        for key in env.env._observables:
            if key.endswith(("_image", "_depth")):
                env.env.modify_observable(key, "enabled", False)
        for _ in range(11):
            env.step(np.zeros(7))
        model, data = env.sim.model._model, env.sim.data._data
        bid = model.body(BOTTLE).id
        home_bottle = data.xpos[bid].copy()
        stage = home_bottle + [0.14, 0., 0.115]
        crossing_goal = stage + [-0.28, 0., 0.]
        clear_goal = stage + [0.14, 0., 0.]
        early, early_counts = observe(env, cfg)
        ex = LiberoExecutor(env, cfg, {})
        ex._move_to(stage + [0., 0., 0.15], True)
        ex._move_to(stage, True)
        env.step(np.array([0., 0., 0., 0., 0., 0., -1.]))
        start = ex._ee().copy()
        assert np.linalg.norm(start - stage) < .01
        assert np.linalg.norm(data.xpos[bid] - home_bottle) < .002
        latest, latest_counts = observe(env, cfg)
        record = dict(suite="LIBERO-PRO Goal", task=1, state=0, gripper="empty and open",
                      before_staging=early_counts, after_staging=latest_counts,
                      crossing=screen(early, latest, start, crossing_goal),
                      clear=screen(early, latest, start, clear_goal),
                      clear_direct_execution=clear_transit(ex, clear_goal, bid, home_bottle))
        OUT.write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
