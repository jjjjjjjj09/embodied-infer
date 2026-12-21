"""无窗口渲染后端配置。

MuJoCo 在 Linux 上通过 MUJOCO_GL 选择平台库：egl / osmesa / glfw。
本阶段实测可用后端为 EGL + surfaceless（Mesa 软件渲染）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class RenderConfig:
    backend: str = "egl"
    egl_platform: str = "surfaceless"
    width: int = 320
    height: int = 240
    camera: str = "external_camera"


def configure_headless(config: RenderConfig | None = None) -> dict[str, str]:
    """设置无窗口渲染所需环境变量，返回实际生效值（用于记录）。"""
    cfg = config or RenderConfig()
    os.environ["MUJOCO_GL"] = cfg.backend
    os.environ["EGL_PLATFORM"] = cfg.egl_platform
    os.environ.pop("DISPLAY", None)
    return {
        "MUJOCO_GL": os.environ["MUJOCO_GL"],
        "EGL_PLATFORM": os.environ["EGL_PLATFORM"],
        "DISPLAY": "<unset>",
    }
