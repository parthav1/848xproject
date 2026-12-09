"""Simulator-side intervention for the moving destination benchmark."""
from contextlib import contextmanager


@contextmanager
def bowl_shift(env, shift_cm, trial_meta):
    if shift_cm is None:
        yield
        return

    import mujoco

    sim = env.sim
    model = sim.model._model
    data = sim.data._data
    body = sim.model.body_name2id('akita_black_bowl_1_main')
    joint = int(model.body_jntadr[body])
    if (int(model.body_jntnum[body]) != 1
            or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE):
        raise ValueError('Expected a free-jointed akita_black_bowl_1_main')
    pos = int(model.jnt_qposadr[joint])
    vel = int(model.jnt_dofadr[joint])
    record = {'requested_shift_cm': shift_cm, 'triggered': False}
    trial_meta['bowl_shift'] = record

    def intervene():
        if record['triggered']:
            return
        before = data.qpos[pos:pos + 3].copy()
        if shift_cm:
            data.qpos[pos + 1] += shift_cm / 100.0
            data.qvel[vel:vel + 6] = 0.0
            sim.forward()
        record.update(triggered=True, sim_step=int(env.env.timestep),
                      before_xyz=before.tolist(), after_xyz=data.qpos[pos:pos + 3].tolist())

    env._bowl_shift_checkpoint = intervene
    try:
        yield
    finally:
        del env._bowl_shift_checkpoint
