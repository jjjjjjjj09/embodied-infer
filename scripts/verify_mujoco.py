"""MuJoCo 基础验证：模型加载、物理步进、相机 RGB、离屏渲染、图像保存与计时。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["MUJOCO_GL"] = "egl"
os.environ["EGL_PLATFORM"] = "surfaceless"
os.environ.pop("DISPLAY", None)

import imageio
import mujoco

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.timing import TimingStats
from simulation.mujoco_sim import MujocoSimulation, SimulationConfig
from simulation.rendering import RenderConfig

RESULTS = ROOT / "results" / "phase1"

MODEL_XML = """
<mujoco model="basic_verification">
  <visual><global azimuth="90" elevation="-25"/></visual>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="1 1 0.1" rgba="0.2 0.3 0.4 1"/>
    <body name="ball" pos="0 0 0.5">
      <joint name="slide" type="slide" axis="0 0 1" range="0 2"/>
      <geom type="sphere" size="0.15" rgba="0.9 0.35 0.2 1"/>
    </body>
    <camera name="verify_camera" pos="1.2 -1.2 0.9" xyaxes="0.707 0.707 0 -0.707 0.707 0" fovy="45"/>
  </worldbody>
</mujoco>
"""


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    model_path = RESULTS / "basic_scene.xml"
    model_path.write_text(MODEL_XML)

    sim = MujocoSimulation(SimulationConfig(
        model_path=model_path,
        render=RenderConfig(width=320, height=240, camera="verify_camera"),
    ))
    try:
        sim.data.qvel[0] = 0.35
        n_steps = 300
        image = None
        for _ in range(n_steps):
            sim.step()
        image = sim.render()
        imageio.imwrite(RESULTS / "mujoco_basic.png", image)

        step_stats = TimingStats(sim.step_times).summary()
        render_stats = TimingStats(sim.render_times).summary()
        report = {
            "model": "basic_verification",
            "mujoco_version": mujoco.__version__,
            "render_env": sim.env,
            "n_steps": n_steps,
            "sim_time_s": round(sim.time, 4),
            "image_shape": list(image.shape),
            "image_dtype": str(image.dtype),
            "step_timing": step_stats,
            "render_timing": render_stats,
        }
        (RESULTS / "mujoco_basic_stats.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    finally:
        sim.close()


if __name__ == "__main__":
    main()
