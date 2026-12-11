"""Object xy from one agentview RGB-D image: SAM3 mask -> depth points -> middle of the 2-98 % extent. No simulator state."""
import numpy as np

from spark_bench.libero_pro.perception.detect import _flip_render, _render_depth, get_camera_params, get_sam3
from spark_core import sim_detect


class Sam3Image:
    def __init__(self, prompt):
        self.prompt, self.sam3 = prompt, get_sam3()
        self.ref = {}            # object -> xy extent in the first image of the episode

    def __call__(self, env, objs):
        rgb, dep = env.sim.render(width=640, height=480, camera_name='agentview', depth=True)
        rgb, dep, cam = _flip_render(rgb), _render_depth(env, dep), get_camera_params(env)
        name, out = {self.prompt[o]: o for o in objs}, {}
        for x in sim_detect.detect_rendered(self.sam3, rgb, dep, list(name), cam.pos, cam.mat, cam.fovy, 640, 480, multi_instance_prompts=set(), table_height=0.90):
            lo, hi = np.percentile(sim_detect.backproject_mask(x.mask, dep, cam.pos, cam.mat, cam.fovy, 640, 480), [2, 98], axis=0)[:, :2]
            o = name[x.label]
            ref = self.ref.setdefault(o, hi - lo)
            if (np.abs(hi - lo - ref) < 0.35 * ref + .004).all():     # partly hidden, or another object: not an observation
                out[o] = (lo + hi) / 2
        return out

    def ball(self, env, prompt, r):
        """dyn6: the ball's 3D centre. The depth points of its mask lie on the near side of a sphere of known radius r: fit its centre."""
        from scipy.optimize import least_squares
        rgb, dep = env.sim.render(width=640, height=480, camera_name='agentview', depth=True)
        rgb, dep, cam = _flip_render(rgb), _render_depth(env, dep), get_camera_params(env)
        for x in sim_detect.detect_rendered(self.sam3, rgb, dep, [prompt], cam.pos, cam.mat, cam.fovy, 640, 480, multi_instance_prompts=set(), table_height=0.90):
            p = sim_detect.backproject_mask(x.mask, dep, cam.pos, cam.mat, cam.fovy, 640, 480)
            m = p.mean(0)
            c0 = m + r * (m - cam.pos) / np.linalg.norm(m - cam.pos)
            return least_squares(lambda c: np.linalg.norm(p - c, axis=1) - r, c0, loss='soft_l1', f_scale=.003).x
        return None
