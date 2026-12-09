"""Simulator-side intervention for the moving destination benchmark."""
from contextlib import contextmanager


def _audit_checkpoint(sim, body, xyz):
    """Read the actual table bounds and bowl contacts directly after the intervention."""
    import numpy as np
    import mujoco

    model, data = sim.model._model, sim.data._data
    table = sim.model.geom_name2id('table_collision')
    rotation = data.geom_xmat[table].reshape(3, 3)
    local = rotation.T @ (xyz - data.geom_xpos[table])
    size = model.geom_size[table]
    contacts = []
    for contact in data.contact[:data.ncon]:
        b1, b2 = model.geom_bodyid[[contact.geom1, contact.geom2]]
        if body != b1 and body != b2:
            continue
        other = int(contact.geom2 if body == b1 else contact.geom1)
        contacts.append({
            'geom': mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other),
            'body': mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[other])),
            'distance_m': float(contact.dist),
        })
    return {'table_center_xyz': data.geom_xpos[table].tolist(), 'table_half_size': size.tolist(),
            'table_rotation': rotation.tolist(), 'bowl_center_xy_edge_margin_m': float(np.min(size[:2] - abs(local[:2]))),
            'bowl_center_height_above_table_m': float(local[2] - size[2]), 'contacts': contacts}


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
        try:
            record['checkpoint_geometry'] = _audit_checkpoint(sim, body, data.qpos[pos:pos + 3])
        except Exception as exc:
            record['checkpoint_geometry_error'] = str(exc)[:150]

    env._bowl_shift_checkpoint = intervene
    try:
        yield
    finally:
        del env._bowl_shift_checkpoint
