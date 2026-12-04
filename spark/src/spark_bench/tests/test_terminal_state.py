import mujoco
import numpy as np
from spark_bench.libero_pro.terminal_state import read_terminal_state

XML = """
<mujoco><worldbody>
  <body name="cab"><geom type="box" size=".1 .1 .1"/>
    <body name="drawer_a"><joint name="slide_a" type="slide" axis="0 1 0"/><geom type="box" size=".05 .05 .05"/></body>
    <body name="drawer_b"><joint name="slide_b" type="slide" axis="0 1 0"/><geom type="box" size=".05 .05 .05"/></body>
  </body>
  <body name="cup" pos="0.3 0.2 0.5"><freejoint name="cup_free"/><geom type="sphere" size=".02"/></body>
</worldbody></mujoco>
"""

def test_reads_each_joint_separately_and_free_body_position():
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "slide_a")]] = 0.123
    mujoco.mj_forward(m, d)
    s = read_terminal_state(m, d)
    assert s["joints"] == {"slide_a": 0.123, "slide_b": 0.0}   # distinct drawers are not conflated
    assert s["bodies"]["cup"] == [0.3, 0.2, 0.5]

def test_does_not_modify_state():
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    before = (d.qpos.copy(), d.qvel.copy(), d.time)
    read_terminal_state(m, d)
    assert np.array_equal(before[0], d.qpos) and np.array_equal(before[1], d.qvel) and before[2] == d.time
