"""MuJoCo 仿真通用封装：模型加载、步进、相机 RGB 渲染与计时。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from .rendering import RenderConfig, configure_headless

# MuJoCo 在导入时决定 OpenGL 平台库，必须在 import mujoco 前设置无窗口环境变量。
configure_headless()

import mujoco
import numpy as np


@dataclass
class SimulationConfig:
    model_path: str | Path
    render: RenderConfig = field(default_factory=RenderConfig)


class MujocoSimulation:
    """一个轻量 MuJoCo 仿真器，负责物理步进与离屏图像采集。"""

    def __init__(self, config: SimulationConfig):
        self.config = config
        self.env = configure_headless(config.render)
        self.model = mujoco.MjModel.from_xml_path(str(config.model_path))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self._renderer: mujoco.Renderer | None = None
        self.step_times: list[float] = []
        self.render_times: list[float] = []

    @property
    def time(self) -> float:
        return float(self.data.time)

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.step_times.clear()
        self.render_times.clear()

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            t0 = time.perf_counter()
            mujoco.mj_step(self.model, self.data)
            self.step_times.append((time.perf_counter() - t0) * 1000.0)

    def _get_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model,
                height=self.config.render.height,
                width=self.config.render.width,
            )
        return self._renderer

    def render(self, camera: str | None = None) -> np.ndarray:
        """返回 RGB uint8 图像，形状 (height, width, 3)。"""
        t0 = time.perf_counter()
        renderer = self._get_renderer()
        renderer.update_scene(self.data, camera=camera or self.config.render.camera)
        image = renderer.render()
        self.render_times.append((time.perf_counter() - t0) * 1000.0)
        return image

    def close(self) -> None:
        if self._renderer is not None:
            # MuJoCo 3.x 提供 close()；2.3.x 的 Renderer 由 GC 回收上下文。
            close = getattr(self._renderer, "close", None)
            if callable(close):
                close()
            self._renderer = None
