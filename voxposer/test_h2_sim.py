"""h2_decision in the simulator (ReachTarget, seed 7): ghost FK = live arm, the ghost never moves the live
arm, and the T2 adapter (H2.assess / execute, recovery.NoH2 contract) returns hold for an obstacle that will
pass, evade for one parked on the path, None for a distant one.

Run: xvfb-run -a -s '-screen 0 1280x1024x24' python test_h2_sim.py
"""
import numpy as np
from pyrep.const import PrimitiveShape
from pyrep.objects.shape import Shape
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench.tasks import ReachTarget

from h2_decision import H2, commanded, forecast

config = ObservationConfig()
config.set_all(False)
env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()), obs_config=config, headless=True)
env.launch()
task = env.get_task(ReachTarget)
np.random.seed(7)
task.reset()
arm, scene, pyrep = task._robot.arm, env._scene, env._pyrep
dt = pyrep.get_simulation_timestep()
q0 = np.array(arm.get_joint_positions())
target = Shape('target').get_position()
quat_xyzw = arm.get_tip().get_quaternion()
obstacle = Shape.create(PrimitiveShape.CUBOID, [.09]*3, static=True, respondable=False, position=[0, 0, 3])
obstacle.set_collidable(True)
obs = {}
h2 = H2(pyrep, arm, observations=lambda: (obs['previous'], obs['latest']), hide=lambda: [obstacle],
        step=scene.step, dt=dt)
ghost = h2.ghost

# 1. ghost FK equals the live arm at several configurations (live arm set kinematically, test only)
route = commanded(arm, np.asarray(arm.get_path(target, quaternion=quat_xyzw)._path_points).reshape(-1).tolist(), dt)
for q in route[::15]:
    arm.set_joint_positions(q, disable_dynamics=True)
    ghost.set(q)
    error = max(np.abs(g.get_matrix() - s.get_matrix()).max() for g, s in zip(ghost.shapes, ghost.live_shapes))
    assert error < 2e-3, error
arm.set_joint_positions(q0, disable_dynamics=True)
arm.set_joint_target_positions(q0)

# EE waypoints along the nominal route (VoxPoser traj_world format: xyz, wxyz quaternion, speed, gripper)
traj_world = []
for q in route[::20] + [route[-1]]:
    ghost.set(q)
    x, y, z, w = ghost.arm.get_tip().get_quaternion()
    traj_world.append((ghost.arm.get_tip().get_position(), np.array([w, x, y, z]), 1., 1.))
current, plan, _ = h2.remaining_plan(traj_world, 0)
ghost.set(plan[-1])
assert np.linalg.norm(ghost.arm.get_tip().get_position() - traj_world[-1][0]) < 5e-3 or len(plan) > h2.horizon

# anchor: a point near the tip at a future step j <= 19 (inside the 1 s horizon) where a static 5 cm box
# blocks the plan at step j but does not touch the arm now
def box_at(position):
    return [dict(p0=np.asarray(position), v=np.zeros(3), t0=0., size=.05)]


def find_anchor():
    for j in range(19, 9, -1):
        ghost.set(plan[j])
        tip = ghost.arm.get_tip().get_position()
        for offset in np.array(np.meshgrid(*[[0., -.04, .04]]*3)).reshape(3, -1).T:
            p = tip + offset
            if ghost.touches_now(plan[j], box_at(p), 0., ghost.all) and not ghost.touches_now(current, box_at(p), 0., ghost.all):
                return j, p
    raise AssertionError('no anchor that blocks the plan but not the current arm')


lead_steps, anchor = find_anchor()
print('anchor at step', lead_steps, anchor)


def observe(velocity, t=1.0, lead=lead_steps*dt):
    """The box reaches the anchor `lead` s after the latest observation (when the arm gets there)."""
    obs['previous'] = dict(time_s=t - dt, boxes=[dict(position=anchor - velocity*(lead + dt), size=.05)])
    obs['latest'] = dict(time_s=t, boxes=[dict(position=anchor - velocity*lead, size=.05)])


live_before = np.array(arm.get_joint_positions())
# 2. far away: no event
anchor_saved, anchor = anchor, anchor + [0, 0, 1.5]
observe(np.zeros(3))
assert h2.assess(None, traj_world, 0) is None
anchor = anchor_saved
# 3. passing obstacle (2 m/s along the first axis direction that never touches the holding arm): hold
for velocity in [np.array(v)*2. for v in ([0, 0, 1], [0, 0, -1], [0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0])]:
    observe(velocity)
    boxes = forecast(obs['previous'], obs['latest'])
    if ghost.first_contact([current]*80, 1.0, dt, boxes, ghost.all) is None:
        break
d = h2.assess(None, traj_world, 0)
assert d is not None and d['decision'] == 'hold' and 0 < d['hold_s'] <= 2, d
# 4. parked on the path: holding never clears, so evade along a route predicted clear
observe(np.zeros(3))
d = h2.assess(None, traj_world, 0)
assert d is not None and d['decision'] == 'evade' and not d.get('fallback'), d
boxes = forecast(obs['previous'], obs['latest'])
assert ghost.first_contact(d['candidate']['route'], 1.0, dt, boxes, ghost.all) is None
# 5. the checks and planning did not move the live arm
assert np.abs(np.array(arm.get_joint_positions()) - live_before).max() == 0
# 7. decisions.md 41: the sphere-prefiltered first_contact equals the exhaustive reference on random queries
rng = np.random.default_rng(0)
mismatch, hits = 0, 0
for n in range(150):
    j0 = rng.integers(len(route) - 20)
    plan = route[j0:j0 + rng.integers(1, 20)]
    ghost.set(plan[len(plan)//2])
    centre = ghost.shapes[rng.integers(len(ghost.shapes))].get_position() + rng.uniform(-.15, .15, 3)
    boxes = [dict(t0=0., p0=centre, v=rng.uniform(-.5, .5, 3), size=float(rng.choice([.06, .09, .12])))]
    if n % 3 == 0:
        boxes.append(dict(t0=0., p0=centre + rng.uniform(-.2, .2, 3), v=np.zeros(3), size=.09))
    indices = ghost.ee if n % 4 == 0 else ghost.all
    a = ghost.first_contact(plan, 0., dt, boxes, indices)
    b = ghost.first_contact_reference(plan, 0., dt, boxes, indices)
    mismatch += a != b
    hits += b is not None
assert mismatch == 0 and 20 < hits < 140, (mismatch, hits)
print('fast == reference on 150 queries,', hits, 'with contact')
# 6. execute(hold) keeps the targets for hold_s
steps = []
h2.step = lambda: (steps.append(1), scene.step())
h2.execute(dict(decision='hold', hold_s=.25), None)
assert len(steps) == 5
env.shutdown()
print('ok')
