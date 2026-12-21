"""Observation / Action Adapter。

严格复用 LeRobot 官方预处理器/后处理器中的归一化统计量、tokenizer 与动作反归一化，
不在项目侧自行假设动作维度、坐标系或归一化方式。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


@dataclass
class ObservationAdapterStats:
    calls: int = 0
    preprocess_ms: list[float] = field(default_factory=list)


class ObservationAdapter:
    """把 LIBERO 观测转换为 SmolVLA 输入 batch。"""

    def __init__(self, policy_preprocessor, rename_map: dict[str, str] | None = None,
                 expected_state_dim: int | None = None):
        self.preprocessor = policy_preprocessor
        self.rename_map = dict(rename_map or {})
        self.expected_state_dim = expected_state_dim
        self.stats = ObservationAdapterStats()

    def __call__(self, observation: dict[str, Any]) -> dict[str, torch.Tensor]:
        batch = dict(observation)
        # task 必须为 batch 维列表；图像/状态已由 LiberoTaskEnv 转成 BCHW float32。
        if isinstance(batch.get("task"), str):
            batch["task"] = [batch["task"]]
        for src, dst in self.rename_map.items():
            if src in batch:
                batch[dst] = batch.pop(src)
        state = batch.get("observation.state")
        if self.expected_state_dim is not None and state is not None:
            if getattr(state, "shape", None) is None or tuple(state.shape)[-1] != self.expected_state_dim:
                raise ValueError(
                    f"状态维度应为 {self.expected_state_dim}，实际 {tuple(getattr(state, 'shape', ()))}"
                )
        return self.preprocessor(batch)


@dataclass
class ActionAdapterStats:
    calls: int = 0
    postprocess_ms: list[float] = field(default_factory=list)
    rejected: int = 0
    executed_actions: int = 0


class ActionAdapter:
    """解析模型动作、反归一化、校验维度与范围，并管理动作块执行。"""

    def __init__(self, policy_postprocessor, action_dim: int = 7, n_action_steps: int = 50,
                 action_low: float = -1.0, action_high: float = 1.0):
        self.postprocessor = policy_postprocessor
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.action_low = action_low
        self.action_high = action_high
        self.stats = ActionAdapterStats()
        self._queue: list[np.ndarray] = []

    def reset(self) -> None:
        self._queue.clear()

    def process(self, raw_action: Any) -> list[np.ndarray]:
        """把模型原始动作（可能是一整块）反归一化后拆成单步动作列表。"""
        action = self.postprocessor(raw_action)
        if hasattr(action, "to"):
            action = action.detach().cpu().numpy()
        arr = np.asarray(action, dtype=np.float32)
        if arr.ndim == 3:
            # 模型输出动作块 (B, T, D)，闭环 batch=1；拆成 T 个单步动作。
            if arr.shape[0] != 1:
                raise ValueError(f"闭环仅支持 batch=1，实际 batch={arr.shape[0]}")
            arr = arr[0]
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim == 2 and arr.shape[-1] == 1 and arr.shape[0] == self.action_dim:
            arr = arr.T
        if arr.ndim != 2 or arr.shape[-1] != self.action_dim:
            raise ValueError(f"动作形状应为 (T,{self.action_dim})，实际 {arr.shape}")
        if not np.all(np.isfinite(arr)):
            self.stats.rejected += 1
            raise ValueError("模型输出含 NaN/Inf")
        if np.min(arr) < self.action_low - 0.2 or np.max(arr) > self.action_high + 0.2:
            self.stats.rejected += 1
            raise ValueError(f"动作越界: min={arr.min():.4f}, max={arr.max():.4f}")
        clipped = np.clip(arr, self.action_low, self.action_high)
        self.stats.calls += 1
        return [row.copy() for row in clipped]

    def push(self, raw_action: Any) -> None:
        self._queue.extend(self.process(raw_action)[: self.n_action_steps])

    def pop(self) -> np.ndarray:
        if not self._queue:
            raise RuntimeError("动作队列为空，需先调用 push()")
        self.stats.executed_actions += 1
        return self._queue.pop(0)

    def __len__(self) -> int:
        return len(self._queue)
