"""Record a scripted occlusion sequence in RLBench cover_bottom_block_with_box.
Policy-side perception: front-camera instance mask + world point cloud (= masked depth back-projection
with sim camera intrinsics/extrinsics). GT poses (get_position) are logged ONLY in the separate gt dict."""
import os, sys, json, numpy as np
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import JointVelocity
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.tasks.cover_bottom_block_with_box import CoverBottomBlockWithBox

out = sys.argv[1]
oc = ObservationConfig(); oc.set_all(False)
oc.front_camera.rgb = True; oc.front_camera.depth = True; oc.front_camera.mask = True; oc.front_camera.point_cloud = True
oc.front_camera.masks_as_one_channel = True
env = Environment(MoveArmThenGripper(JointVelocity(), Discrete()), obs_config=oc, headless=True)
env.launch()
te = env.get_task(CoverBottomBlockWithBox); te.reset()
task = te._task; scene = te._scene; pr = scene.pyrep
blocks = task.active_blocks; names = task.active_color_names  # blue, green, red (bottom->top)
box = task.box
box.set_respondable(False); box.set_dynamic(False)
handles = {n + " cube": b.get_handle() for n, b in zip(names, blocks)}
handles["box"] = box.get_handle()
# box may be a compound; collect all handles belonging to it for masks
try:
    box_handles = [box.get_handle()] + [o.get_handle() for o in box.get_objects_in_tree()]
except Exception:
    box_handles = [box.get_handle()]
red = blocks[2]; red_p = np.array(red.get_position())
b0 = np.array(box.get_position()); bb = box.get_bounding_box(); rbb = red.get_bounding_box()
print("box pos", b0, "bbox", bb, "red", red_p, "handles", handles, "box_handles", box_handles, flush=True)
# box target: same xy as red, box min-z aligned with red's min-z (box encloses red)
cover = np.array([red_p[0], red_p[1], red_p[2] + rbb[4] - bb[4] - 0.002])
above = cover + np.array([0, 0, 0.15])
side = np.array([red_p[0] + 0.0, red_p[1] + 0.25, cover[2] + 0.15])
traj = [b0] * 10
traj += [b0 + (above - b0) * (i + 1) / 10 for i in range(10)]
traj += [above + (cover - above) * (i + 1) / 10 for i in range(10)]
traj += [cover] * 20
traj += [cover + (above - cover) * (i + 1) / 10 for i in range(10)]
traj += [above + (side - above) * (i + 1) / 10 for i in range(10)]
traj += [side] * 10
rgbs, depths, masks, pcs, gt = [], [], [], [], []
for t, p in enumerate(traj):
    box.set_position(list(map(float, p)))
    pr.step()
    obs = scene.get_observation()
    rgbs.append(obs.front_rgb); depths.append(obs.front_depth.astype(np.float32))
    masks.append(np.array(obs.front_mask).astype(np.int32)); pcs.append(obs.front_point_cloud.astype(np.float32))
    gt.append({n + " cube": list(map(float, b.get_position())) for n, b in zip(names, blocks)} | {"box": list(map(float, box.get_position()))})
np.savez_compressed(os.path.join(out, "frames.npz"), rgb=np.stack(rgbs), depth=np.stack(depths), mask=np.stack(masks), pc=np.stack(pcs),
                    intr=obs.misc.get("front_camera_intrinsics"), extr=obs.misc.get("front_camera_extrinsics"))
json.dump({"gt": gt, "handles": handles, "box_handles": box_handles, "schedule": "0-9 static; 10-19 box rises; 20-29 lowers over red; 30-49 covering; 50-59 lifts; 60-69 moves aside; 70-79 static"},
          open(os.path.join(out, "gt_log.json"), "w"))
env.shutdown(); print("done", len(traj))
