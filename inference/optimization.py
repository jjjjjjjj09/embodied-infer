"""PyTorch 推理优化配置与对比指标工具。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


SUPPORTED_PRECISIONS = ("fp32", "fp16")


def validate_optimization_config(precision: str, num_denoising_steps: int) -> None:
    """校验精度和去噪步数配置。"""
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(f"不支持的推理精度: {precision}，可选 {SUPPORTED_PRECISIONS}")
    if not isinstance(num_denoising_steps, int) or num_denoising_steps <= 0:
        raise ValueError(f"去噪步数必须为正整数，实际 {num_denoising_steps}")


def speedup(baseline_ms: float, optimized_ms: float) -> float:
    """推理加速比。"""
    if optimized_ms <= 0:
        return 0.0
    return round(baseline_ms / optimized_ms, 4)


def latency_reduction_pct(baseline_ms: float, optimized_ms: float) -> float:
    """延迟降低百分比。"""
    if baseline_ms <= 0:
        return 0.0
    return round((baseline_ms - optimized_ms) / baseline_ms * 100.0, 4)


def memory_reduction_pct(baseline_gib: float, optimized_gib: float) -> float:
    """显存降低百分比。"""
    if baseline_gib <= 0:
        return 0.0
    return round((baseline_gib - optimized_gib) / baseline_gib * 100.0, 4)


def validate_action_output(action: Any, expected_shape: tuple[int, ...], expected_dim: int) -> None:
    """校验动作输出形状、有限性与维度。"""
    import numpy as np

    arr = np.asarray(action)
    if arr.shape != expected_shape:
        raise ValueError(f"动作形状应为 {expected_shape}，实际 {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("动作输出包含 NaN 或 Inf")
    if arr.shape[-1] != expected_dim:
        raise ValueError(f"动作维度应为 {expected_dim}，实际 {arr.shape[-1]}")


@dataclass(frozen=True)
class ExperimentGroup:
    name: str
    precision: str
    num_denoising_steps: int
    n_action_steps: int = 10

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "precision": self.precision,
            "num_denoising_steps": self.num_denoising_steps,
            "n_action_steps": self.n_action_steps,
        }
