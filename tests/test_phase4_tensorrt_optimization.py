"""Phase4 Day2 TensorRT 优化与公平评测测试。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from inference.tensorrt.runtime import TensorRTEngineRunner
from scripts.benchmark_phase4_formal import stats
from scripts.benchmark_tensorrt import compare


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01"
ENGINE = RESULT / "engines/trt_fp32_from_fp32_onnx.engine"
INPUT = ROOT / "results/phase3/onnx/benchmark/input_pixel_values.npy"
INPUT_SHAPE = (1, 3, 512, 512)
OUTPUT_SHAPE = (1, 64, 960)


def available() -> bool:
    try:
        import tensorrt  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not available(), reason="TensorRT or CUDA unavailable")


@pytest.fixture(scope="module")
def runner() -> TensorRTEngineRunner:
    if not ENGINE.is_file():
        pytest.skip("R2 TensorRT engine not built")
    return TensorRTEngineRunner(ENGINE)


@pytest.fixture(scope="module")
def real_input() -> np.ndarray:
    return np.ascontiguousarray(np.load(INPUT))


def test_engine_metadata_reading():
    path = RESULT / "engine_build_report.json"
    if not path.is_file():
        pytest.skip("build report not generated")
    report = json.loads(path.read_text())
    assert report["path"] == "trt_fp32_from_fp32_onnx"
    assert report["fp16_flag"] is False
    assert report["parse_errors"] == []
    assert report["io"][0]["shape"] == list(INPUT_SHAPE)
    assert report["io"][1]["shape"] == list(OUTPUT_SHAPE)


def test_input_output_validation(runner):
    info = runner.info()
    assert info["input_name"] == "pixel_values"
    assert info["output_name"] == "visual_tokens"
    assert tuple(info["input_shape"]) == INPUT_SHAPE
    assert tuple(info["output_shape"]) == OUTPUT_SHAPE
    with pytest.raises(ValueError):
        runner.infer(np.zeros((1, 3), dtype=np.float32))
    with pytest.raises(TypeError):
        runner.infer(np.zeros(INPUT_SHAPE, dtype=np.float64))


def test_gpu_resident_interface(runner, real_input):
    x_cuda = torch.from_numpy(real_input).cuda().contiguous()
    y = runner.infer_gpu(x_cuda)
    assert isinstance(y, torch.Tensor)
    assert y.is_cuda
    assert tuple(y.shape) == OUTPUT_SHAPE
    assert torch.isfinite(y).all()
    with pytest.raises(TypeError):
        runner.infer_gpu(real_input)


def test_precision_configuration_and_inspection():
    path = RESULT / "precision_analysis.json"
    if not path.is_file():
        pytest.skip("precision analysis not generated")
    data = json.loads(path.read_text())
    assert data["day1_final_engine"]["precision_counts_available"] is False
    assert "strongly_typed_candidate" in data
    assert "obey_control_fp32_candidate" in data


def test_error_calculation():
    ref = np.ones((1, 64, 960), dtype=np.float32)
    out = ref.copy()
    out[0, 0, 0] = 1.1
    result = compare("synthetic", ref, out)
    assert result["max_abs_error"] == pytest.approx(0.1)
    assert result["mean_abs_error"] < 0.01
    assert result["passed"] is True
    result = compare("synthetic_fail", ref, out + 1.0)
    assert result["passed"] is False


def test_performance_stats():
    result = stats([10.0, 12.0, 14.0, 16.0])
    assert result["runs"] == 4
    assert result["mean_ms"] == 13.0
    assert result["p50_ms"] == 13.0
    assert result["throughput_samples_per_s"] == pytest.approx(76.9231, rel=1e-4)


def test_runner_stats_and_close(runner, real_input):
    runner.infer(real_input)
    result = runner.get_stats()
    assert result["device"] == "cuda:0"
    assert result["latency"]["count"] >= 1
    assert "hardware_compatibility_hint" in result
    assert "stream_synchronization" in result
    # 不关闭 module-scope runner，避免影响其他测试顺序。
