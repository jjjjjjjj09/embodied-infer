"""策略接口定义。"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class Action:
    arm_qpos: np.ndarray
    gripper: float


class Policy:
    """给定仿真时间，输出一个机械臂控制动作。"""

    def act(self, t: float) -> Action:
        raise NotImplementedError
