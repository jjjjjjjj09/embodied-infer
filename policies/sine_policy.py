"""用于基础验证的正弦位置控制策略。

每个臂关节以不同相位绕 home 位姿摆动，夹爪周期性开合；
所有指令最终由 FrankaPanda.set_arm_position 按官方范围裁剪。
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .base import Action, Policy


@dataclass
class SinePolicyConfig:
    amplitude: float = 0.12
    frequency: float = 0.35
    gripper_cycle_s: float = 3.0


class SinePositionPolicy(Policy):
    def __init__(self, home: np.ndarray, config: SinePolicyConfig | None = None):
        self.home = np.asarray(home, dtype=np.float64)
        self.config = config or SinePolicyConfig()
        self._phases = np.linspace(0.0, np.pi, self.home.size)

    def act(self, t: float) -> Action:
        omega = 2.0 * np.pi * self.config.frequency
        arm = self.home + self.config.amplitude * np.sin(omega * t + self._phases)
        gripper = 0.5 + 0.5 * np.sin(2.0 * np.pi * t / self.config.gripper_cycle_s)
        return Action(arm_qpos=arm, gripper=float(gripper))
