"""Test-only stand-ins: a box-world env with oracle masks, a replay LLM and a straight-line execute().

The real VoxPoser LMPs, prompts, interfaces and map code run on top of them, so the program trace, the
effect rules, the static check and every recovery decision are exercised without the simulator.
Nothing here is a model of RLBench physics: grasping attaches an object whose box contains the closing
gripper, releasing drops it straight down onto the highest box below it (or the table).
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / 'voxposer_src'))
import openai  # noqa: E402
from arguments import get_config  # noqa: E402
from interfaces import EE_ALIAS, setup_LMP  # noqa: E402
from utils import set_lmp_objects  # noqa: E402

E2E = Path('/fs/gamma-projects/FFD3D/Junhui/vox_research/runs/20261126_e2e_qwen14b_bf16')
WS_MIN, WS_MAX = np.array([-0.275, -0.655, 0.752]), np.array([0.775, 0.655, 1.752])
EE0 = np.array([0.278, -0.008, 1.472])
TABLE_Z = 0.752
SCENES = {
    'PutRubbishInBin': dict(bin=([0.18, -0.18, 0.83], [0.16, 0.16, 0.16]),
                            rubbish=([0.22, 0.06, 0.775], [0.04, 0.04, 0.04]),
                            tomato1=([0.05, 0.25, 0.775], [0.04, 0.04, 0.04]),
                            tomato2=([0.35, 0.25, 0.775], [0.04, 0.04, 0.04])),
    'SlideBlockToTarget': dict(block=([0.2, 0.05, 0.778], [0.05, 0.05, 0.05]),
                               target=([0.0, 0.2, 0.754], [0.1, 0.1, 0.004])),
    'TakeLidOffSaucepan': dict(saucepan=([0.25, 0.1, 0.8], [0.2, 0.2, 0.09]),
                               saucepan_lid=([0.25, 0.1, 0.855], [0.18, 0.18, 0.02])),
}


class FakeEnv:
    camera_names = ['front']

    def __init__(self, scene):
        self.boxes = {name: (np.array(c, float), np.array(s, float)) for name, (c, s) in SCENES[scene].items()}
        self.object_names = list(self.boxes)
        self.robot_mask_ids = [99]   # nothing is rendered with this id: the box world has no robot pixels
        self.name2ids = {name: [i + 1] for i, name in enumerate(self.boxes)}
        self.workspace_bounds_min, self.workspace_bounds_max = WS_MIN, WS_MAX
        self.ee, self.quat, self.gripper = EE0.copy(), np.array([1., 0, 0, 0]), 1.0
        self.init_obs = SimpleNamespace(gripper_pose=np.r_[EE0, self.quat], gripper_open=1.0)
        self.latest_action = None
        self.attached = None      # (name, offset from ee)
        self.hidden = set()
        self.robot_cover = {}     # object -> fraction of its points drawn as robot pixels (the +y side first)
        self.on_step = []         # evaluator callbacks after every motion
        self.n_motions = 0
        self.task = SimpleNamespace(get_observation=self.render)
        self.latest_obs = self.render()

    def render(self):
        clouds, masks = [], []
        for name, (c, s) in self.boxes.items():
            if name in self.hidden:
                continue
            grid = np.stack(np.meshgrid(*[np.linspace(-0.5, 0.5, 5)] * 3, indexing='ij'), -1).reshape(-1, 3)
            clouds.append(c + grid * s)
            mask = np.full(len(grid), self.name2ids[name][0])
            if name in self.robot_cover:   # the arm in front of the object: its pixels show the robot
                order = np.argsort(-grid[:, 1], kind='stable')
                mask[order[:int(self.robot_cover[name] * len(grid))]] = self.robot_mask_ids[0]
            masks.append(mask)
        return SimpleNamespace(front_point_cloud=np.concatenate(clouds), front_mask=np.concatenate(masks),
                               gripper_pose=np.r_[self.ee, self.quat], gripper_open=self.gripper)

    def _process_obs(self, obs):
        return obs

    # ---- what VoxPoser's LMP_interface reads ----
    def get_3d_obs_by_name(self, name):
        obs = self.latest_obs
        points = obs.front_point_cloud[np.isin(obs.front_mask, self.name2ids[name])]
        if len(points) == 0:
            raise ValueError(f'Object {name} not found in the scene')
        return points, np.tile([0., 0., 1.], (len(points), 1))

    def get_ee_pose(self):
        return np.r_[self.ee, self.quat]

    def get_ee_pos(self):
        return self.ee.copy()

    def get_ee_quat(self):
        return self.quat.copy()

    def get_last_gripper_action(self):
        return self.gripper

    # ---- motion ----
    def apply(self, position, gripper):
        self.ee = np.array(position, float)
        if self.gripper == 1.0 and gripper == 0.0:
            inside = [name for name, (c, s) in self.boxes.items() if np.all(np.abs(self.ee - c) <= s / 2 + 0.02)]
            if inside:
                name = min(inside, key=lambda n: np.linalg.norm(self.boxes[n][0] - self.ee))
                self.attached = (name, self.boxes[name][0] - self.ee)
        if self.gripper == 0.0 and gripper == 1.0 and self.attached is not None:
            self.drop(self.attached[0])
            self.attached = None
        self.gripper = float(gripper)
        if self.attached is not None:
            name, offset = self.attached
            self.boxes[name] = (self.ee + offset, self.boxes[name][1])
        self.latest_action = np.r_[self.ee, self.quat, self.gripper]
        self.latest_obs = self.render()
        self.n_motions += 1
        for callback in self.on_step:
            callback(self)

    def drop(self, name):
        c, s = self.boxes[name]
        support = TABLE_Z
        for other, (c2, s2) in self.boxes.items():
            if other != name and np.all(np.abs(c[:2] - c2[:2]) <= s2[:2] / 2) and c2[2] < c[2]:
                support = max(support, c2[2] - s2[2] / 2)   # open container: falls to its bottom
        self.boxes[name] = (np.array([c[0], c[1], support + s[2] / 2]), s)

    def move_to_pose(self, pose):
        self.apply(pose[:3], self.gripper)

    def open_gripper(self):
        self.apply(self.ee, 1.0)

    def reset_to_default_pose(self):
        self.apply(EE0, self.gripper)


class AfterGraspEvent:
    """Mirror of perturbations.AfterGraspPerturbation on FakeEnv (same trigger); `repeat` fires on every lift."""

    def __init__(self, kind, target=None, delta=None, repeat=False):
        self.kind, self.target, self.delta, self.repeat = kind, target, delta, repeat
        self.attached = self.attach_center = self.peak_z = None
        self.fired = 0

    def __call__(self, env):
        if self.fired and not self.repeat:
            return
        if env.attached is None or env.attached[0] != self.attached:
            self.attached = None if env.attached is None else env.attached[0]
            if self.attached is not None:
                self.attach_center, self.peak_z = env.boxes[self.attached][0].copy(), env.ee[2]
            return
        self.peak_z = max(self.peak_z, env.ee[2])
        if env.ee[2] > self.peak_z - 0.05:
            return
        if self.kind == 'slip':
            env.boxes[self.attached] = (self.attach_center, env.boxes[self.attached][1])
            env.attached = None
        else:
            c, s = env.boxes[self.target]
            env.boxes[self.target] = (c + self.delta, s)
        self.attached = None
        env.latest_obs = env.render()
        self.fired += 1


def recorded_llm(calls, respond=None):
    """Patch openai.ChatCompletion.create: answer from recorded (lmp, query, code) triples; queries not in the
    recording go to respond(query). Returns the list of answered queries."""
    by_query = {}
    for _, query, code in calls:
        assert by_query.get(query, code) == code, query
        by_query[query] = code
    asked = []

    def create(**kwargs):
        query = kwargs['messages'][-1]['content'].split('# Query: ', 1)[1][:-1]
        asked.append(query)
        code = by_query[query] if query in by_query else respond(query)
        return dict(choices=[dict(message=dict(content=code))], model=kwargs['model'], usage={})
    openai.ChatCompletion.create = create
    return asked


def make_lmps(env):
    config = get_config(config_path=str(REPO / 'voxposer_src/configs/rlbench_config.yaml'))
    for cfg in config['lmp_config']['lmps'].values():
        cfg['model'] = 'Qwen2.5-Coder-14B-Instruct'
        cfg['load_cache'] = False
    os.chdir(tempfile.mkdtemp(prefix='h1_test_'))   # DiskCache writes ./cache
    lmps, lmp_env = setup_LMP(env, config, debug=False)
    set_lmp_objects(lmps, env.object_names)
    return lmps, lmp_env


def fake_execute(env, lmp_env):
    """Straight-line stand-in for LMP_interface.execute: 5 waypoints per plan iteration toward the affordance
    target, the step hook after every waypoint (as in interfaces.py), maps re-read at each plan iteration
    (through the trace, so cached maps stay cached), VoxPoser's gripper rule at the last waypoint."""
    def execute(movable_obs_func, affordance_map=None, avoidance_map=None, rotation_map=None,
                velocity_map=None, gripper_map=None):
        assert movable_obs_func()['name'] in EE_ALIAS, 'fake execute moves the gripper only'
        if affordance_map is None:
            v = lmp_env._world_to_voxel(env.ee)
            env.apply(env.ee, env.gripper if gripper_map is None else gripper_map()[v[0], v[1], v[2]])
            return
        rotation = lmp_env._get_default_voxel_map('rotation')()
        velocity = lmp_env._get_default_voxel_map('velocity')()
        for plan_iter in range(20):
            amap = affordance_map()
            amap = amap.array if hasattr(amap, 'array') else amap
            for fn in [avoidance_map, rotation_map, velocity_map]:
                if fn is not None:
                    fn()
            gmap = None if gripper_map is None else gripper_map()
            voxel = np.argwhere(amap > 0).mean(axis=0)
            target = lmp_env._voxel_to_world(voxel)
            start = env.ee.copy()
            traj = [(start + (target - start) * (i + 1) / 5,) for i in range(5)]
            replan = False
            for i, (p,) in enumerate(traj):
                if gmap is None:
                    gripper = env.gripper
                elif i < 4:     # gripper map value along the path, VoxPoser's rule at the last waypoint
                    v = lmp_env._world_to_voxel(p)
                    gripper = gmap[v[0], v[1], v[2]]
                else:
                    gripper = lmp_env._path2traj(voxel[None], rotation, velocity, gmap)[-1][3]
                env.apply(p, gripper)
                if lmp_env._step_hook is not None and lmp_env._step_hook(plan_iter, i, traj, None) == 'replan':
                    replan = True
                    break
            if not replan:
                return
    return execute
