"""Check the scene intervention and endpoint telemetry on real MuJoCo contacts."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from spark_bench.fair.avoidance_distractor import BottleDistractor


@pytest.mark.parametrize("blocker_pos,blocker_size", [(None, None), (".2 0 .1", ".015"), (".2 .035 .1", ".09")])
def test_existing_bottle_moves_and_report_counts_each_step_once(blocker_pos, blocker_size):
    blocker = (f'<body name="bowl" pos="{blocker_pos}"><geom type="sphere" size="{blocker_size}"/></body>'
               if blocker_pos else "")
    model = mujoco.MjModel.from_xml_string(f"""<mujoco><worldbody>
      <body name="robot0_hand" mocap="true" pos="0 0 .2">
        <site name="gripper0_grip_site"/><geom type="sphere" size=".03"/>
        <geom type="sphere" size=".03" pos=".001 0 0"/>
      </body>
      <body name="wine_bottle_1_main" pos=".4 -.2 .1">
        <freejoint/><geom type="sphere" size=".04"/>
      </body>
      <body name="plate_1_main" pos=".4 0 .05"><geom type="sphere" size=".04"/></body>
      {blocker}
    </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # Keep bodies stationary during the 20-step settle; teleport the robot only to create
    # controlled real contact in the measurement stage.
    obs = object()
    def step(_):
        mujoco.mj_forward(model, data)
        return obs
    env = SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(_model=model),
                                               data=SimpleNamespace(_data=data)), step=step)
    fixture = BottleDistractor(env)
    fraction = fixture.record["segment_fraction"]
    offset = fixture.record["lateral_offset_m"]
    assert (fraction != .5) == bool(blocker_pos)
    if blocker_size == ".09":
        assert offset != 0
    np.testing.assert_allclose(fixture.record['bottle_commanded_m'], [.4*fraction, offset, .11])
    with pytest.raises(RuntimeError, match="episode ended"):
        with fixture.observe():
            assert env.step([]) is obs
            data.mocap_pos[0] = [.4*fraction, offset, .13]
            assert env.step([]) is obs
            data.qpos[0] += .1
            assert env.step([]) is obs
            raise RuntimeError("episode ended")
    assert env.step is step
    rec = fixture.record
    assert rec["observed_control_steps"] == 3
    assert rec["robot_bottle_contact_steps"] == 1
    assert rec["first_contact_step"] == 2
    assert rec["final_displacement_m"] == pytest.approx(.1)
    assert rec["max_displacement_m"] == pytest.approx(.1)
