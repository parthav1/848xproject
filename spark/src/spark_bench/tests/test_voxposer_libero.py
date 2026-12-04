"""VoxPoser-on-LIBERO adapter: geometry helpers and VoxPoser's own execute() loop on a stub env (CPU, no simulator, no LLM)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'voxposer_libero' / 'voxposer_src'))

from spark_bench.voxposer_libero import env as vox_env   # noqa: E402
from spark_core import sim_detect                        # noqa: E402

CAM_POS = np.array([1.0, 0.0, 1.4])
# camera looking back along -x and down: OpenGL camera axes (x right, y up, z backward) in the world
_f = np.array([-1.0, 0.0, -0.6]); _f /= np.linalg.norm(_f)
_r = np.cross(_f, [0, 0, 1.0]); _r /= np.linalg.norm(_r)
_u = np.cross(_r, _f)
CAM_MAT = np.stack([_r, _u, -_f], axis=1)


def _plane_depth(h=120, w=160, fovy=45.0):
    """Depth image of the plane z = 0.9 seen from CAM_POS."""
    f = h / (2 * np.tan(np.deg2rad(fovy) / 2))
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(xs - w / 2) / f, -(ys - h / 2) / f, -np.ones_like(xs, dtype=float)], -1) @ CAM_MAT.T   # world ray per pixel
    return (0.9 - CAM_POS[2]) / rays[..., 2], fovy


def test_cloud_matches_spark_backprojection():
    depth, fovy = _plane_depth()
    cloud = vox_env.cloud_from_depth(depth, CAM_POS, CAM_MAT, fovy)
    ref = sim_detect.backproject_mask(np.ones(depth.shape), depth, CAM_POS, CAM_MAT, fovy, depth.shape[1], depth.shape[0])
    assert np.allclose(cloud.reshape(-1, 3), ref)
    assert np.allclose(cloud[..., 2], 0.9, atol=1e-6)   # the plane the depth was made from


def test_plane_normal_points_to_camera():
    depth, fovy = _plane_depth()
    cloud = vox_env.cloud_from_depth(depth, CAM_POS, CAM_MAT, fovy)
    n = vox_env.normals_from_cloud(cloud, CAM_POS)[10:-10, 10:-10].reshape(-1, 3)
    assert np.allclose(n, [0, 0, 1], atol=1e-5)


def test_table_height_and_downsample():
    rng = np.random.default_rng(0)
    table = np.c_[rng.uniform(-0.3, 0.3, (4000, 2)), 0.9 + rng.normal(0, 0.0005, 4000)]
    box = np.c_[rng.uniform(0, 0.1, (500, 2)), rng.uniform(0.9, 1.05, 500)]
    assert abs(vox_env.table_height(np.r_[table, box]) - 0.9) < 0.002
    pts, tag = vox_env.voxel_downsample(table, 0.05, np.arange(len(table)))
    assert len(pts) == len(tag) < len(table) / 10


# ---- VoxPoser's own execute loop (interfaces.LMP_interface) on a stub env ---------------------------------------------

class StubEnv:
    """Interface of LiberoVoxEnv over a synthetic scene: a 'bowl' blob and a 'plate' blob on the table; apply_action teleports."""
    def __init__(self):
        self.workspace_bounds_min = np.array([-0.55, -0.40, 0.91])
        self.workspace_bounds_max = np.array([0.20, 0.40, 1.30])
        self.visualizer = None
        self.pose = np.array([-0.2, 0.0, 1.17, 0, 1, 0, 0.0])   # gripper pointing down (wxyz)
        self.gripper = 1.0
        self.calls = []
        rng = np.random.default_rng(0)
        self.blobs = {'bowl': np.array([-0.1, 0.2, 0.93]) + rng.normal(0, 0.02, (400, 3)),
                      'plate': np.array([0.05, -0.1, 0.92]) + rng.normal(0, 0.03, (400, 3))}

    def get_ee_pos(self): return self.pose[:3].copy()
    def get_ee_quat(self): return self.pose[3:].copy()
    def get_last_gripper_action(self): return self.gripper

    def get_3d_obs_by_name(self, name):
        pts = self.blobs[name]
        return pts, np.tile([0, 0, 1.0], (len(pts), 1))

    def get_scene_3d_obs(self, ignore_robot=False, ignore_grasped_obj=False):
        return np.concatenate(list(self.blobs.values())), None

    def apply_action(self, action):
        self.calls.append(np.array(action))
        self.pose, self.gripper = np.array(action[:7]), float(action[7])
        return 0


def _interface(env, k):
    import interfaces
    from arguments import get_config
    cfg = get_config(config_path=str(Path(interfaces.__file__).parent / 'configs' / 'rlbench_config.yaml'))
    cfg['lmp_config']['env']['num_waypoints_per_plan'] = k
    cfg['lmp_config']['env']['max_plan_iter'] = 20
    cfg['lmp_config']['env']['visualize'] = False
    return interfaces.LMP_interface(env, cfg['lmp_config']['env'], cfg['controller'], cfg['planner'])


def _grasp_program(ui):
    """What the composer writes for 'grasp the bowl': target the bowl centre, close the gripper around it."""
    bowl = ui.detect('bowl')
    movable = ui.detect('gripper')
    target = ui.get_empty_affordance_map()
    target[tuple(bowl['position'])] = 1
    gripper = ui.get_empty_gripper_map()
    ui.set_voxel_by_radius(gripper, bowl['position'], radius_cm=1, value=0)
    ui.execute(lambda: ui.detect('gripper'), affordance_map=lambda: target, gripper_map=lambda: gripper)
    return bowl


@pytest.mark.parametrize('k', [5, 10000])
def test_execute_reaches_object_and_closes(k):
    env = StubEnv()
    ui = _interface(env, k)
    bowl = _grasp_program(ui)
    assert np.linalg.norm(env.pose[:3] - bowl['_position_world']) < 0.02
    assert env.gripper == 0                        # closed at the target
    assert env.calls[0][7] == 1 and env.calls[len(env.calls) // 2][7] == 1   # open on the way
    assert np.allclose(env.pose[3:], [0, 1, 0, 0])  # default rotation map keeps the current orientation


def _count_plans(k):
    env = StubEnv()
    ui = _interface(env, k)
    plans = []
    optimize = ui._planner.optimize
    ui._planner.optimize = lambda *a, **kw: plans.append(1) or optimize(*a, **kw)
    _grasp_program(ui)
    return len(plans)


def test_replans_every_k_waypoints():
    assert _count_plans(10000) == 1   # upstream default: one open-loop plan
    assert _count_plans(5) > 2        # closed loop: a new plan from the observed state every 5 waypoints


# ---- the whole LMP hierarchy (planner -> composer -> parse_query_obj / get_affordance_map -> execute), scripted LLM ------

REPLIES = {   # last '# Query:' line of the request -> completion
    'go to the bowl.': 'composer("move to the bowl")',
    'move to the bowl.': "movable = parse_query_obj('gripper')\naffordance_map = get_affordance_map('a point at the center of the bowl')\nexecute(movable, affordance_map=affordance_map)",
    'gripper.': "gripper = detect('gripper')\nret_val = gripper",
    'bowl.': "bowl = detect('bowl')\nret_val = bowl",
    'a point at the center of the bowl.': "bowl = parse_query_obj('bowl')\naffordance_map = get_empty_affordance_map()\nx, y, z = bowl.position\naffordance_map[x, y, z] = 1\nret_val = affordance_map",
}


class FakeChat:
    def __init__(self, *a, **kw):
        self.chat = self
        self.completions = self

    def create(self, model, messages, **kw):
        query = messages[-1]['content'].strip().split('# Query: ')[-1].strip()
        msg = type('M', (), {'content': REPLIES[query]})
        return type('R', (), {'choices': [type('C', (), {'message': msg})]})


def test_lmp_hierarchy_with_scripted_llm(monkeypatch, tmp_path):
    import LMP
    from interfaces import setup_LMP
    from utils import set_lmp_objects
    monkeypatch.setattr(LMP, 'OpenAI', FakeChat)
    monkeypatch.setenv('VOXPOSER_CACHE_DIR', str(tmp_path))
    from spark_bench.voxposer_libero.run import voxposer_config
    env = StubEnv()
    lmps, _ = setup_LMP(env, voxposer_config('fake-model'))
    set_lmp_objects(lmps, ['bowl', 'plate'])
    lmps['plan_ui']('go to the bowl')
    assert np.linalg.norm(env.pose[:3] - env.blobs['bowl'].mean(0)) < 0.02
    assert len(env.calls) > 5


# ---- LiberoVoxEnv itself on a fake MuJoCo "LIBERO" (analytic depth render, mocap hand, no SAM3) ---------------------------

XML = f"""
<mujoco><worldbody>
  <camera name="agentview" pos="{CAM_POS[0]} {CAM_POS[1]} {CAM_POS[2]}" xyaxes="{_r[0]} {_r[1]} {_r[2]} {_u[0]} {_u[1]} {_u[2]}" fovy="45"/>
  <body name="robot0_link0" pos="-0.66 0 0.9"/>
  <body name="robot0_link1" pos="-0.66 0 1.1"/><body name="robot0_link2" pos="-0.6 0 1.2"/><body name="robot0_link3" pos="-0.5 0 1.25"/>
  <body name="robot0_link4" pos="-0.4 0 1.25"/><body name="robot0_link5" pos="-0.3 0 1.2"/>
  <body name="robot0_right_hand" mocap="true" pos="-0.2 0 1.17" quat="0 1 0 0"><site name="gripper0_grip_site" pos="0 0 0"/></body>
</worldbody></mujoco>"""


class FakeSim:
    def __init__(self, env):
        import mujoco
        self.m = mujoco.MjModel.from_xml_string(XML)
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.model = type('Model', (), {'_model': self.m, 'camera_name2id': lambda s, n: 0, 'stat': self.m.stat, 'vis': self.m.vis})()
        self.data = type('Data', (), {'_data': self.d})()
        self.env = env

    def render(self, width, height, camera_name, depth):
        """Plane z = 0.9 as seen by the camera; depth encoded like MuJoCo's normalized buffer (robosuite.get_real_depth_map inverts it)."""
        d, _ = _plane_depth(height, width)
        extent, near, far = self.m.stat.extent, self.m.vis.map.znear * self.m.stat.extent, self.m.vis.map.zfar * self.m.stat.extent
        raw = (1 - near / d) / (1 - near / far)
        return np.zeros((height, width, 3), np.uint8)[::-1], raw[::-1]


class FakeLibero:
    def __init__(self):
        self.env = self
        self.timestep, self.horizon = 0, 200
        self.sim = FakeSim(self)

    def step(self, action):
        import mujoco
        self.sim.d.mocap_pos[0] += 0.01 * np.clip(action[:3], -1, 1)   # slower than the real OSC step: a stable stand-in
        mujoco.mj_forward(self.sim.m, self.sim.d)
        self.timestep += 1
        return {}, 0, False, {}


def _fake_det(env):
    import types
    def detect(sam3, rgb, depth, prompts, *a, **kw):
        mask = np.zeros(depth.shape, bool)
        mask[50:70, 70:100] = True
        return [types.SimpleNamespace(label=prompts[0], mask=mask)]
    return detect


def test_libero_vox_env_adapter(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(vox_env.sim_detect, 'detect_rendered', _fake_det(None))
    env = FakeLibero()
    cfg = SimpleNamespace(cam_width=160, cam_height=120)
    v = vox_env.LiberoVoxEnv(env, None, cfg)
    assert abs(v.table_z - 0.9) < 0.003
    assert np.allclose(v.workspace_bounds_min[:2], [-0.55, -0.40]) and abs(v.workspace_bounds_max[2] - 1.3) < 0.003
    assert np.allclose(v.get_ee_pos(), [-0.2, 0, 1.17]) and np.allclose(v.get_ee_quat(), [0, 1, 0, 0])
    pts, nrm = v.get_3d_obs_by_name('bowl')
    assert len(pts) >= 20 and np.allclose(pts[:, 2], 0.9, atol=1e-4) and np.allclose(nrm.mean(0), [0, 0, 1], atol=1e-3)
    scene, _ = v.get_scene_3d_obs(ignore_robot=True)
    assert len(scene) == 0   # the plane is the table: below the workspace floor
    # move: 3 cm in x and 3 cm down with the gripper closing at the end
    target = np.concatenate([v.get_ee_pos() + [0.03, 0, -0.03], v.get_ee_quat(), [0.0]])
    v.apply_action(target)
    assert np.linalg.norm(v.get_ee_pos() - target[:3]) < 0.011
    assert v.get_last_gripper_action() == 0.0
    v.reset_to_default_pose()
    assert np.linalg.norm(v.get_ee_pos() - v.init_pose[:3]) < 0.011
    with pytest.raises(vox_env.BudgetExhausted):
        for _ in range(100):
            v.apply_action(np.concatenate([v.get_ee_pos() + [0.02, 0, 0], v.get_ee_quat(), [0.0]]))


def test_object_centric_push_calls_env_api():
    """Pushing an object (movable is not the gripper) goes through upstream's MPC and close_gripper / move_to_pose / reset_to_default_pose."""
    class PushEnv(StubEnv):
        def move_to_pose(self, pose, speed=None): return self.apply_action(np.concatenate([pose, [self.gripper]]))
        def close_gripper(self): return self.apply_action(np.concatenate([self.pose, [0.0]]))
        def reset_to_default_pose(self): return self.apply_action(np.concatenate([[-0.2, 0, 1.17, 0, 1, 0, 0], [self.gripper]]))
    env = PushEnv()
    ui = _interface(env, 1)
    ui._cfg['max_plan_iter'] = 2
    target = ui.get_empty_affordance_map()
    plate = ui.detect('plate')
    target[tuple(plate['position'] + ui.cm2index(15, 'x') * np.array([1, 0, 0]))] = 1
    ui.execute(lambda: ui.detect('plate'), affordance_map=lambda: target)
    assert len(env.calls) >= 6 and env.gripper == 0.0   # per push: start pose, contact pose, release pose, default pose
