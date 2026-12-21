"""第三阶段 PyTorch 推理优化轻量级测试。"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.timing import TimingStats
from inference.optimization import (
    ExperimentGroup,
    latency_reduction_pct,
    memory_reduction_pct,
    speedup,
    validate_action_output,
    validate_optimization_config,
)
from inference.pytorch_backend import PyTorchBackend, PyTorchBackendConfig


def test_fp32_default_config_compatible():
    cfg = PyTorchBackendConfig(model_path="unused")
    assert cfg.precision == "fp32"
    assert cfg.num_denoising_steps == 10
    assert cfg.n_action_steps == 50
    validate_optimization_config(cfg.precision, cfg.num_denoising_steps)


def test_fp16_and_denoising_config():
    cfg = PyTorchBackendConfig(
        model_path="unused", precision="fp16", num_denoising_steps=5,
        n_action_steps=10, benchmark_iterations=20, warmup_iterations=3,
    )
    assert cfg.precision == "fp16"
    assert cfg.num_denoising_steps == 5
    backend = PyTorchBackend(cfg)
    assert backend.autocast_dtype == pytest.importorskip("torch").float16


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        validate_optimization_config("bf16", 10)
    with pytest.raises(ValueError):
        validate_optimization_config("fp16", 0)
    with pytest.raises(ValueError):
        PyTorchBackendConfig(model_path="unused", benchmark_iterations=0)


def test_action_output_shape_and_finite():
    action = np.zeros((10, 7), dtype=np.float32)
    validate_action_output(action, (10, 7), 7)
    with pytest.raises(ValueError):
        validate_action_output(np.zeros((10, 6)), (10, 7), 7)
    bad = np.zeros((10, 7))
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        validate_action_output(bad, (10, 7), 7)
    bad = np.zeros((10, 7))
    bad[0, 0] = np.inf
    with pytest.raises(ValueError):
        validate_action_output(bad, (10, 7), 7)


def test_experiment_groups():
    groups = [
        ExperimentGroup("B0", "fp32", 10),
        ExperimentGroup("B1", "fp16", 10),
        ExperimentGroup("B2", "fp32", 5),
        ExperimentGroup("B3", "fp16", 5),
    ]
    assert [g.num_denoising_steps for g in groups] == [10, 10, 5, 5]
    assert all(g.n_action_steps == 10 for g in groups)


def test_performance_metrics():
    stats = TimingStats([100.0, 200.0, 300.0, 400.0])
    s = stats.summary()
    assert s["p50_ms"] == 250.0
    assert speedup(400.0, 200.0) == 2.0
    assert latency_reduction_pct(400.0, 200.0) == 50.0
    assert memory_reduction_pct(2.0, 1.0) == 50.0
