"""MuJoCo 基础功能测试。"""
import numpy as np

from simulation.mujoco_sim import MujocoSimulation, SimulationConfig
from simulation.rendering import RenderConfig

XML = """
<mujoco>
  <worldbody>
    <light pos="0 0 2"/>
    <geom type="plane" size="1 1 .1"/>
    <body pos="0 0 .5">
      <joint name="j" type="slide" axis="0 0 1"/>
      <geom type="sphere" size=".1"/>
    </body>
    <camera name="cam" pos="1 -1 1" xyaxes="0.707 0.707 0 -0.707 0.707 0"/>
  </worldbody>
</mujoco>
"""


def test_model_load_and_step(tmp_path):
    path = tmp_path / "scene.xml"
    path.write_text(XML)
    sim = MujocoSimulation(SimulationConfig(path, RenderConfig(width=64, height=48, camera="cam")))
    try:
        q0 = float(sim.data.qpos[0])
        sim.step(10)
        assert sim.data.qpos.shape == (1,)
        assert len(sim.step_times) == 10
        assert np.isfinite(q0)
    finally:
        sim.close()


def test_render_rgb(tmp_path):
    path = tmp_path / "scene.xml"
    path.write_text(XML)
    sim = MujocoSimulation(SimulationConfig(path, RenderConfig(width=64, height=48, camera="cam")))
    try:
        image = sim.render()
        assert image.shape == (48, 64, 3)
        assert image.dtype == np.uint8
        assert len(sim.render_times) == 1
    finally:
        sim.close()
