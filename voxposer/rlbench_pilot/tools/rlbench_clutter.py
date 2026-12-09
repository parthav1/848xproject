"""Nested, calibrated physical tabletop clutter for matched RLBench trials."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from pyrep.const import ObjectType, PrimitiveShape, RenderMode
from pyrep.objects.shape import Shape
from pyrep.objects.vision_sensor import VisionSensor


def _snapshot(arm):
    return dict(q=arm.get_joint_positions(), tip=arm.get_tip().get_position().tolist(),
                joints=[joint.get_position().tolist() for joint in arm.joints[2:7]])


def _camera():
    cam = VisionSensor.create([448, 336], explicit_handling=True, render_mode=RenderMode.OPENGL,
                              show_volume_detecting=False, show_volume_not_detecting=False)
    eye = np.array([1.25, .96, 2.22])
    forward = np.array([.08, .03, 1.24]) - eye
    forward /= np.linalg.norm(forward)
    left = np.cross([0., 0., 1.], forward)
    left /= np.linalg.norm(left)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack([left, np.cross(forward, left), forward])
    transform[:3, 3] = eye
    cam.set_matrix(transform)
    return cam


class Clutter(dict):
    """Serializable running measurements, with local simulator handles kept as attributes."""

    def frame(self, name):
        if self.output:
            self.camera.handle_explicitly()
            rgb = (self.camera.capture_rgb().clip(0, 1) * 255).astype(np.uint8)
            Image.fromarray(rgb).save(self.output / ("clutter-" + name + ".png"))

    def after_step(self):
        self["physics_ticks"] += 1
        if not self.obstacles:
            if self["physics_ticks"] % 4 == 0:
                self.reference.append(_snapshot(self.arm))
            return
        self.observe_contacts()

    def finalize(self):
        if self.finished:
            return
        self.finished = True
        self.pyrep.step = self.original_step
        self.frame("final")
        if self.output and not self.obstacles:
            ref = dict(schema=1, seed=self["seed"], button=self.button.tolist(),
                       stride=4, states=self.reference)
            path = self.output / "clutter-reference.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(ref) + "\n")
            tmp.replace(path)
        if self.output:
            self.camera.remove()

    def observe_contacts(self):
        touched = {"arm": set(), "gripper": set()}
        intersected = {"arm": set(), "gripper": set()}
        for obstacle in self.obstacles:
            for hit in obstacle.get_contact(get_contact_normal=False):
                for handle in hit["contact_handles"]:
                    if handle in self.parts:
                        category, shape = self.parts[handle]
                        touched[category].add(shape.get_name())
            for category, shape in self.parts.values():
                if shape.check_collision(obstacle):
                    intersected[category].add(shape.get_name())
        first = not (self["arm_contact"] or self["gripper_contact"])
        for category in touched:
            if touched[category]:
                self[category + "_physics_contact_ticks"] += 1
            if intersected[category]:
                self[category + "_intersection_ticks"] += 1
            names = touched[category] | intersected[category]
            if names:
                self[category + "_contact"] = True
                self[category + "_contact_ticks"] += 1
                self[category + "_shapes"] = sorted(set(self[category + "_shapes"]) | names)
        if first and (self["arm_contact"] or self["gripper_contact"]):
            self["first_contact_tick"] = self["physics_ticks"]
            self.frame("contact")
        if self["physics_ticks"] == 1 or self["physics_ticks"] % 8 == 0:
            tip = self.arm.get_tip().get_position()
            gaps = []
            for item in self["obstacles"]:
                diff = tip - item["center_m"]
                radial = max(0., np.linalg.norm(diff[:2]) - item["radius_m"])
                axial = max(0., abs(diff[2]) - item["height_m"] / 2)
                gaps.append(float(np.hypot(radial, axial)))
            gap = min(gaps)
            if self["min_sampled_tip_gap_m"] is None or gap < self["min_sampled_tip_gap_m"]:
                self["min_sampled_tip_gap_m"] = gap
                self["closest_tip_tick"] = self["physics_ticks"]
                self.frame("closest-tip")


def install_clutter(env, seed, count, *, reference_path=None, output=None):
    """Add physical static obstacles and measure each integrated simulation step."""
    if count not in (0, 2, 4):
        raise ValueError("Clutter count must be 0, 2 or 4")
    scene = env.rlbench_env._scene
    monitor = Clutter(seed=seed, count=count, physics_ticks=0, obstacles=[], first_contact_tick=None,
                      min_sampled_tip_gap_m=None, closest_tip_tick=None, minimum_spacing_m=None)
    monitor.pyrep, monitor.arm = scene.pyrep, scene.robot.arm
    monitor.output = Path(output) if output is not None else None
    monitor.finished = False
    monitor.obstacles = []
    monitor.reference = [_snapshot(monitor.arm)]
    monitor.button = env.task._task.target_button.get_position()
    for kind in ("arm", "gripper"):
        monitor[kind + "_contact"] = False
        monitor[kind + "_contact_ticks"] = monitor[kind + "_physics_contact_ticks"] = 0
        monitor[kind + "_intersection_ticks"] = 0
        monitor[kind + "_shapes"] = []
    gripper = scene.robot.gripper.get_objects_in_tree(object_type=ObjectType.SHAPE, exclude_base=False)
    grip_ids = {shape.get_handle() for shape in gripper}
    shapes = scene.robot.arm.get_objects_in_tree(object_type=ObjectType.SHAPE)
    monitor.parts = {s.get_handle(): ("gripper" if s.get_handle() in grip_ids else "arm", s)
                     for s in shapes + gripper if s.is_respondable() or s.is_collidable()}
    if count:
        _place_obstacles(env, monitor, Path(reference_path) if reference_path else None)
        env.latest_obs = env._process_obs(env.task.get_observation())
    monitor["occupied_volume_m3"] = sum(x["volume_m3"] for x in monitor["obstacles"])
    if monitor.output:
        monitor.camera = _camera()
        monitor.frame("initial")
    monitor.original_step = scene.pyrep.step

    def tracked_step():
        monitor.original_step()
        monitor.after_step()

    scene.pyrep.step = tracked_step
    return monitor


def _place_obstacles(env, monitor, reference_path):
    if reference_path is None:
        raise ValueError("Pass the seed's count=0 clutter-reference.json")
    raw = reference_path.read_bytes()
    ref = json.loads(raw)
    if (ref.get("schema") != 1 or ref["seed"] != monitor["seed"]
            or np.linalg.norm(np.asarray(ref["button"]) - monitor.button) > .001):
        raise ValueError("Clutter reference does not match this initial button placement")
    states = ref["states"]
    xyz = np.array([r["tip"] for r in states])
    initial_q = monitor.arm.get_joint_positions()
    if np.max(np.abs(np.asarray(states[0]["q"]) - initial_q)) > .005:
        raise ValueError("Clutter reference has a different initial arm pose")
    low = env.workspace_bounds_min[:2] + .2
    high = env.workspace_bounds_max[:2] - .2  # true tabletop workspace, before RLBench padding
    floor = env.workspace_bounds_min[2] + .001
    arm_shapes = [s for cat,s in monitor.parts.values() if cat == "arm"]
    gripper_shapes = [s for cat,s in monitor.parts.values() if cat == "gripper"]
    goal_i = int(np.argmin(xyz[:, 2]))
    button_xy = monitor.button[:2]
    sign = 1 if monitor.button[1] <= (low[1] + high[1]) / 2 else -1
    shifted_y = button_xy[1] + sign * .12

    def corridor_gap(xy, radius):
        # First bound is the circumscribed radius of the 10 x 10 cm rotating button base.
        y = np.clip(xy[1], min(shifted_y, button_xy[1]), max(shifted_y, button_xy[1]))
        return float(np.linalg.norm(np.asarray(xy) - [button_xy[0], y]) - np.sqrt(.05**2 * 2) - radius)

    def valid_xy(xy, radius):
        return (np.all(xy > low + radius) and np.all(xy < high - radius)
                and corridor_gap(xy, radius) >= .012)

    def cylinder(radius, height, color):
        obj = Shape.create(PrimitiveShape.CYLINDER, [2*radius, 2*radius, height],
                           static=True, respondable=True, renderable=True, color=color, position=[2, 2, 3])
        obj.set_collidable(True)
        obj.set_measurable(True)
        return obj

    def place(obj, xy, height):
        obj.set_position([*xy, floor + height / 2])

    def record(obj, role, radius, height):
        center = obj.get_position().tolist()
        return dict(role=role, name=obj.get_name(), center_m=center, radius_m=radius,
                    height_m=height, volume_m3=math.pi * radius**2 * height,
                    button_sweep_clearance_lower_bound_m=corridor_gap(center[:2], radius))

    radius, height = .028, .46
    evidence = None
    tested = 0
    draws = []
    # Try the same 46 cm post on every seed. Fallbacks change the cylinder
    # height and sample additional lateral offsets, retaining all acceptance criteria.
    idxs = sorted(range(1, max(goal_i, 2)), key=lambda i: abs(xyz[i,2] - 1.04))
    basic = [(0,0), (.035,0), (-.035,0), (0,.035), (0,-.035),
             (.06,0), (-.06,0), (0,.06), (0,-.06)]
    expanded = basic + [(r * math.cos(k*math.pi/8), r * math.sin(k*math.pi/8))
                        for r in (.065,.095) for k in range(16)]
    for draw, height in enumerate((.46,.36,.55,.65,.26)):
        counts = Counter()
        draws.append(dict(height_m=height, counts=counts))
        probe = cylinder(radius, height, [.92,.24,.12])
        probe.set_name("clutter_link_post")
        try:
            for i in idxs[::2]:
                joints = np.array(states[i]["joints"])
                axes = (joints[2], joints[3], .5*(joints[1]+joints[2]), joints[4])
                for axis in axes:
                    for dx, dy in (basic if draw == 0 else expanded):
                        counts["evaluated"] += 1
                        xy = axis[:2] + [dx,dy]
                        if not valid_xy(xy,radius):
                            counts["outside_workspace_or_button_corridor"] += 1
                            continue
                        radial = np.linalg.norm(xyz[:goal_i+1,:2] - xy, axis=1) - radius
                        axial = xyz[:goal_i+1,2] - (floor + height)
                        tip_gap = float(np.min(np.hypot(np.maximum(radial,0), np.maximum(axial,0))))
                        if tip_gap < .045:
                            counts["tip_sweep_too_close"] += 1
                            continue
                        tested += 1
                        place(probe, xy, height)
                        monitor.arm.set_joint_positions(states[i]["q"])
                        hit = [s.get_name() for s in arm_shapes if s.check_collision(probe)]
                        if not hit:
                            counts["no_target_link_intersection"] += 1
                            continue
                        if any(s.check_collision(probe) for s in gripper_shapes):
                            counts["gripper_also_intersects"] += 1
                            continue
                        monitor.arm.set_joint_positions(states[goal_i]["q"])
                        if any(s.check_collision(probe) for _,s in monitor.parts.values()):
                            counts["nominal_low_pose_intersects"] += 1
                            continue
                        monitor.arm.set_joint_positions(initial_q)
                        if probe.check_collision():
                            counts["initial_scene_intersects"] += 1
                            continue
                        counts["accepted"] += 1
                        evidence = dict(reference_sample=i, link_meshes=hit, tip_gap_m=tip_gap,
                                        endpoint_q_clear=True, gripper_clear_at_intersection=True,
                                        height_draw=draw, geometry_probes=tested)
                        break
                    if evidence:
                        break
                if evidence:
                    break
        finally:
            monitor.arm.set_joint_positions(initial_q)
        if evidence:
            break
        probe.remove()
    monitor["post_search"] = dict(draws=draws, geometry_probes=tested)
    if not evidence:
        err = RuntimeError(f"No feasible reference-path post for seed {monitor['seed']} "
                           f"after 5 heights and {tested} geometry probes")
        err.post_search = monitor["post_search"]
        raise err
    # Sample both lower-density distractors after reserving the challenge post's
    # footprint, so layouts at counts 2 and 4 are strictly nested.
    rng = np.random.default_rng(10247 + monitor["seed"])
    layout = []
    reserved = [(probe.get_position()[:2], radius)]
    for number, (r, h) in enumerate(((.033,.13), (.038,.17), (.031,.10))):
        if number == 2 and monitor["count"] == 2:
            break
        obj = cylinder(r, h, [.22, .45 + .09*number, .84])
        obj.set_name("clutter_distractor_" + str(number))
        for _ in range(500):
            xy = rng.uniform(low+r, high-r)
            if not valid_xy(xy,r) or any(np.linalg.norm(xy - c) - r - oldr < .05 for c,oldr in reserved):
                continue
            if np.min(np.linalg.norm(xyz[:,:2]-xy,axis=1)) < r+.12:
                continue
            place(obj, xy, h)
            if not obj.check_collision():
                reserved.append((xy,r))
                layout.append((obj, record(obj, "distractor", r, h)))
                break
        else:
            raise RuntimeError("Failed to fit a tabletop distractor")
    if monitor["count"] == 4:
        layout.insert(2,(probe,record(probe, "reference_link_post", radius, height)))
        monitor["challenge_calibration"] = evidence
    else:
        probe.remove()
    gaps = []
    for n, (obj, item) in enumerate(layout):
        if obj.check_collision():
            raise RuntimeError(f"Initial shape intersection for {obj.get_name()}")
        for other, prior in layout[:n]:
            gap = float(np.linalg.norm(obj.get_position()[:2] - other.get_position()[:2])
                        - item["radius_m"] - prior["radius_m"])
            if gap < .049:
                raise RuntimeError("Obstacle footprints overlap")
            gaps.append(gap)
    monitor.obstacles = [o for o,_ in layout]
    monitor["obstacles"] = [d for _,d in layout]
    monitor["minimum_spacing_m"] = min(gaps)
    monitor["reference_sha256"] = hashlib.sha256(raw).hexdigest()
    monitor["initial_scene_collision_free"] = True


def audit_layouts(reference_root, output):
    """Replay the geometry screen, independently of the tested controllers."""
    import random
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "VoxPoser/src"))
    from envs.rlbench_env import VoxPoserRLBench

    audit = dict(reference_root=str(reference_root), candidate_seeds=list(range(6)),
                 constraints={"button_sweep_m": .12, "minimum_button_clearance_m": .012,
                              "minimum_nominal_tip_clearance_m": .045, "minimum_post_spacing_m": .05},
                 geometry_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 accepted_seeds=[], rejected_seeds=[], layouts=[])
    for seed in audit["candidate_seeds"]:
        reference = reference_root / f"seed-{seed}/clutter-reference.json"
        row = dict(seed=seed, reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest())
        random.seed(seed)
        np.random.seed(seed)
        env = VoxPoserRLBench(headless=True)
        try:
            env.load_task("PushButton")
            env.reset(variation=0)
            large = install_clutter(env, seed, 4, reference_path=reference)
            scene = env.rlbench_env._scene
            row.update(obstacles=large["obstacles"], minimum_spacing_m=large["minimum_spacing_m"],
                       occupied_volume_m3=large["occupied_volume_m3"], calibration=large["challenge_calibration"],
                       screen=large["post_search"], arm_shapes=sorted(s.get_name() for c,s in large.parts.values() if c=="arm"),
                       gripper_shapes=sorted(s.get_name() for c,s in large.parts.values() if c=="gripper"))
            scene.step()
            row["first_step_contact_free"] = not (large["arm_contact"] or large["gripper_contact"])
            if not row["first_step_contact_free"]:
                raise RuntimeError("Contact at first stationary step")
            large.finalize()
            audit["accepted_seeds"].append(seed)
        except RuntimeError as exc:
            if not hasattr(exc, "post_search"):
                raise
            row.update(error=str(exc), screen=exc.post_search)
            audit["rejected_seeds"].append(seed)
        finally:
            env.rlbench_env.shutdown()
        audit["layouts"].append(row)
        print(f"seed={seed} {'accepted' if 'calibration' in row else 'rejected'}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Replay the clutter geometry screen from recorded calibration poses")
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    audit_layouts(args.reference_root, args.output)
