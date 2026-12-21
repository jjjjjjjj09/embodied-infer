"""Phase4 TensorRT 部署测试。

使用已构建的最终 Engine，不重新构建；TensorRT 不可用时给出明确跳过/错误。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from inference.tensorrt.runtime import TensorRTEngineRunner


ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "results/phase4/tensorrt_initial/Tesla_V100_SXM2_32GB_run01/engines/vision_connector.engine"
INPUT = ROOT / "results/phase3/onnx/benchmark/input_pixel_values.npy"
INPUT_SHAPE = (1, 3, 512, 512)
OUTPUT_SHAPE = (1, 64, 960)


def tensorrt_installed() -> bool:
    try:
        import tensorrt  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not tensorrt_installed(), reason="TensorRT or CUDA unavailable")


@pytest.fixture(scope="module")
def runner() -> TensorRTEngineRunner:
    if not ENGINE.is_file():
        pytest.skip("TensorRT engine not built")
    return TensorRTEngineRunner(ENGINE)


@pytest.fixture(scope="module")
def real_input() -> np.ndarray:
    return np.ascontiguousarray(np.load(INPUT))


def test_engine_file_exists_and_load(runner):
    assert ENGINE.is_file() and ENGINE.stat().st_size > 0
    info = runner.info()
    assert info["input_name"] == "pixel_values"
    assert info["output_name"] == "visual_tokens"
    assert tuple(info["input_shape"]) == INPUT_SHAPE
    assert tuple(info["output_shape"]) == OUTPUT_SHAPE
    assert info["input_dtype"] == "torch.float32"
    assert info["output_dtype"] == "torch.float32"


def test_missing_engine_file_raises_clear_error():
    with pytest.raises(FileNotFoundError):
        TensorRTEngineRunner(ROOT / "results/phase4/does_not_exist.engine")


def test_input_shape_validation(runner):
    with pytest.raises(ValueError):
        runner.infer(np.zeros((1, 3), dtype=np.float32))


def test_input_dtype_validation(runner):
    with pytest.raises(TypeError):
        runner.infer(np.zeros(INPUT_SHAPE, dtype=np.float64))


def test_output_shape_and_finite(runner, real_input):
    output = np.asarray(runner.infer(real_input))
    assert output.shape == OUTPUT_SHAPE
    assert output.dtype == np.float32
    assert not np.isnan(output).any()
    assert not np.isinf(output).any()


def test_performance_stats_helper():
    from scripts.benchmark_tensorrt import stats

    result = stats([10.0, 12.0, 14.0])
    assert result["runs"] == 3
    assert result["mean_ms"] == 12.0
    assert result["min_ms"] == 10.0
    assert result["max_ms"] == 14.0
    assert result["throughput_samples_per_s"] == pytest.approx(83.3333, rel=1e-4)


def test_tensorrt_unavailable_clear_error():
    vla_python = ROOT / ".venv-vla/bin/python"
    if not vla_python.is_file():
        pytest.skip(".venv-vla not available")
    code = "from inference.tensorrt.runtime import TensorRTEngineRunner"
    result = subprocess.run(
        [str(vla_python), "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "TensorRT unavailable" in result.stderr
