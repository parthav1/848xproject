"""Controlled Panda reach with a timed interruption in RLBench's CoppeliaSim scene.

The experimental unit is a seeded custom reach, with an oracle target voxel
and one instrumented obstacle. This tests the motion layer independently of
language generation. Scene construction deliberately targets link collisions.
"""

import argparse
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from PIL import Image
import yaml
from pyrep import PyRep
from pyrep.const import ConfigurationPathAlgorithms, ObjectType, PrimitiveShape, RenderMode
from pyrep.errors import ConfigurationPathError
from pyrep.objects.shape import Shape
from pyrep.objects.vision_sensor import VisionSensor
from pyrep.robots.arms.panda import Panda

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "VoxPoser/src")]
from dynamic_candidates import dense, map_to_joints, planning_state, select_candidate
from local_llm import AttributeConfig
from planners import PathPlanner

SIZE = 100
RESOLUTION = 0.012  # metres per voxel
RADIUS = 0.043
TOLERANCE = 0.035
PAUSE_STEPS = 14
METHODS = ("resume", "standard", "replan")
CONDITIONS = ("uninterrupted", "pause", "obstacle")


def coordinates(xyz, origin):
    return np.clip(np.rint((xyz - origin) / RESOLUTION).astype(int), 0, SIZE-1)


def value_path(start, target, obstacle, origin):
    """Evaluate VoxPoser's released greedy planner on current voxel observations."""
    target_map = np.zeros((SIZE,) * 3)
    target_map[tuple(coordinates(target, origin))] = 1
    avoidance = np.zeros_like(target_map)
    if obstacle is not None:
        center = (obstacle - origin) / RESOLUTION
        axes = np.ogrid[:SIZE, :SIZE, :SIZE]
        avoidance[sum((a - c) ** 2 for a, c in zip(axes, center)) <= (RADIUS/RESOLUTION)**2] = 1
    cfg = yaml.safe_load((ROOT / "VoxPoser/src/configs/rlbench_config.yaml").read_text())
    path, info = PathPlanner(AttributeConfig(cfg["planner"]), SIZE).optimize(
        coordinates(start, origin), target_map, avoidance)
    return origin + path * RESOLUTION, info["costmap"]


def place_challenge(arm, obstacle, path, pause, home):
    """Place the blocker on a future link sweep, clear at pause/goal and away from the tip."""
    with planning_state(arm):
        tips = []
        for q in path:
            arm.set_joint_positions(q)
            tips.append(arm.get_tip().get_position())
        tips = np.asarray(tips)
        for fraction in (.64, .73, .54):
            idx = int(fraction*len(path))
            arm.set_joint_positions(path[idx])
            # Joint origins anchor candidate obstacle locations on internal links.
            centers = [arm.joints[i].get_position() for i in (4, 5, 3)]
            for center in centers:
                for offset in ((0,0,0), (.035,0,0), (-.035,0,0), (0,.035,0), (0,-.035,0),
                               (0,0,.045), (.05,.03,0), (-.05,.03,0), (0,0,-.045)):
                    candidate = center + offset
                    tip_gap = float(np.linalg.norm(tips - candidate, axis=1).min() - RADIUS)
                    if tip_gap < .06:
                        continue
                    obstacle.set_position(candidate)
                    arm.set_joint_positions(path[idx])
                    if not arm.check_arm_collision(obstacle):
                        continue
                    arm.set_joint_positions(path[-1])
                    if arm.check_arm_collision(obstacle):
                        continue
                    arm.set_joint_positions(path[pause])
                    # Also reject vertical delivery sweeps crossing the stationary arm.
                    parked = candidate + [0, 0, .45]
                    for pos in np.linspace(parked, candidate, PAUSE_STEPS):
                        obstacle.set_position(pos)
                        if arm.check_arm_collision(obstacle):
                            break
                    else:
                        obstacle.set_position(parked)
                        return candidate, parked, tip_gap
    obstacle.set_position(home)
    raise ValueError("no qualifying link-only disturbance")


def recovery_path(arm, goal, quaternion, obstacle, origin, seed):
    """Score collision-free joint detours against the updated value map."""
    cart, costs = value_path(arm.get_tip().get_position(), goal, obstacle.get_position(), origin)
    ref = map_to_joints(arm, cart, quaternion)
    return select_candidate(arm, ref, costs, lambda xyz: coordinates(xyz, origin), seed, obstacle)


def run(pr, args, out, data):
    arm = Panda()
    cam = VisionSensor("cam_front")
    cam.set_explicit_handling(True)
    cam.set_resolution([512, 512])
    cam.set_render_mode(RenderMode.OPENGL)
    # Elevated three-quarter view keeps internal arm links and goal visible.
    eye = np.array([.88, .77, 2.01])
    forward = np.array([.05, .12, 1.44]) - eye
    forward /= np.linalg.norm(forward)
    left = np.cross([0., 0., 1.], forward)
    left /= np.linalg.norm(left)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack([left, np.cross(forward, left), forward])
    transform[:3, 3] = eye
    cam.set_matrix(transform)
    # No automatic image rendering during physics steps.
    for s in pr.get_objects_in_tree(object_type=ObjectType.VISION_SENSOR):
        s.set_explicit_handling(True)
    for _ in range(8):
        pr.step()
    q0 = np.asarray(arm.get_joint_positions())
    tip = arm.get_tip()
    start = tip.get_position()
    quat = tip.get_quaternion()
    rng = np.random.default_rng(args.seed)
    home = np.array([0.,0.,2.5])
    obstacle = Shape.create(PrimitiveShape.SPHERE, [2*RADIUS]*3, position=home,
                            static=True, respondable=False, color=[1,.18,.035])
    obstacle.set_collidable(True)
    data["rejected_draws"] = []
    for draw in range(args.scene_attempts):
        dx = rng.uniform(-.025, .025)
        # Large lateral reach makes a distal-link obstruction possible.
        proposal = start + [dx - .03, .34 + rng.uniform(-.025, .025), -.065 + rng.uniform(-.015,.015)]
        origin = (start + proposal)/2 - RESOLUTION*(SIZE-1)/2
        cart, _ = value_path(start, proposal, None, origin)
        goal = cart[-1]
        try:
            nominal = map_to_joints(arm, cart, quat)
        except ConfigurationPathError:
            reason = "nominal IK infeasible"
        else:
            pause = int(.23*len(nominal))
            try:
                target_position, parked, tip_gap = place_challenge(arm, obstacle, nominal, pause, home)
            except ValueError as err:
                reason = str(err)
            else:
                data["accepted_draw"] = draw
                break
        data["rejected_draws"].append(dict(draw=draw, proposal=proposal.tolist(), reason=reason))
    else:
        raise RuntimeError(f"No qualifying scene in {args.scene_attempts} draws")
    marker = Shape.create(PrimitiveShape.SPHERE, [.045]*3, position=goal,
                          static=True, respondable=False, color=[.03,.85,.22])
    marker.set_collidable(False)
    data.update(goal=goal.tolist(), start=start.tolist(), q_start=q0.tolist(),
                pause_waypoint=pause, obstacle_final=target_position.tolist(),
                nominal_tip_clearance_m=tip_gap, obstacle_radius_m=RADIUS,
                goal_tolerance_m=TOLERANCE, timestep_s=pr.get_simulation_timestep())
    link_shapes = [s for s in arm.get_objects_in_tree(object_type=ObjectType.SHAPE)
                   if "link" in s.get_name().lower()]
    def frame(event):
        if not args.frames:
            return
        cam.handle_explicitly()
        image = (cam.capture_rgb().clip(0,1)*255).astype(np.uint8)
        name = "frames/%05d.png" % len(data["frames"])
        Image.fromarray(image).save(out / name)
        data["frames"].append(dict(file=name, step=data["step_count"], event=event))

    def step(q, event):
        arm.set_joint_target_positions(q)
        pr.step()
        data["step_count"] += 1
        if arm.check_arm_collision(obstacle):
            data["arm_collision"] = True
            data["collision_links"] = [s.get_name() for s in link_shapes if s.check_collision(obstacle)]
        if data["arm_collision"] or data["step_count"] % 4 == 0:
            frame("collision" if data["arm_collision"] else event)
        return not data["arm_collision"]

    frame("start")
    for q in nominal[:pause+1]:
        if not step(q,"approach"):
            break
    suffix = nominal[pause+1:]
    if not data["arm_collision"] and args.condition != "uninterrupted":
        hold = np.asarray(arm.get_joint_positions())
        frame("pause")
        for pos in np.linspace(parked, target_position, PAUSE_STEPS):
            if args.condition == "obstacle":
                obstacle.set_position(pos)
            if not step(hold, "obstacle moving" if args.condition == "obstacle" else "holding"):
                break
        data["q_at_resume"] = arm.get_joint_positions()
        if not data["arm_collision"] and args.method != "resume":
            t0 = time.perf_counter()
            try:
                if args.method == "standard":
                    path = arm.get_path(goal, quaternion=quat, ignore_collisions=False,
                                        algorithm=ConfigurationPathAlgorithms.RRTConnect, trials=220,
                                        max_time_ms=8, trials_per_goal=2)
                    suffix = dense(path._path_points.reshape(-1,7))
                else:
                    suffix, data["recovery"] = recovery_path(arm, goal, quat, obstacle, origin, args.seed)
                if suffix is None:
                    data["planning_failure"] = "no collision-free candidate"
            except ConfigurationPathError as err:
                suffix = None
                data["planning_failure"] = str(err)
            data["replan_seconds"] = time.perf_counter()-t0
        frame("resume" if suffix is not None else "no path")
    if suffix is not None and len(suffix) and not data["arm_collision"]:
        for q in np.concatenate([suffix, np.repeat(suffix[-1:], 18, axis=0)]):
            if not step(q, "execution"):
                break
    data["final_distance_m"] = float(np.linalg.norm(tip.get_position() - goal))
    data["success"] = (not data["arm_collision"] and not data.get("planning_failure")
                       and data["final_distance_m"] <= TOLERANCE)
    frame("success" if data["success"] else "stopped")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, default=ROOT/"results/dynamic")
    parser.add_argument("--scene-attempts", type=int, default=1)
    parser.add_argument("--frames", action="store_true")
    args = parser.parse_args()
    out = args.output / args.condition / args.method / f"seed-{args.seed}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "frames").mkdir()
    data = dict(seed=args.seed, condition=args.condition, method=args.method,
                status="running", frames=[], success=False, arm_collision=False,
                step_count=0, replan_seconds=0.0)
    pr = PyRep()
    launched = False
    try:
        pr.launch(str(ROOT / "RLBench/rlbench/task_design.ttt"), headless=True)
        launched = True
        pr.start()
        run(pr,args,out,data)
        data["status"] = "completed"
    except Exception:
        data.update(status="error",error=traceback.format_exc())
    finally:
        (out/"episode.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
        print(json.dumps({k:v for k,v in data.items() if k != "frames"}),flush=True)
        if launched:
            pr.stop()
            pr.shutdown()
    return int(data["status"] != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
