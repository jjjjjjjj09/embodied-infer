"""第三阶段 Day 8：FP16 ONNX 转换与推理测试。

同时包含：
- 实际 FP16 模型的加载、接口、形状与数值检查；
- 不加载大模型的轻量级单元测试。

导入顺序固定为 torch → onnxruntime。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import onnxruntime as ort
from inference.onnx.backend import OnnxCudaBackend
from inference.onnx.fp16_benchmark import percentile, timing_stats


ROOT = Path(__file__).resolve().parents[1]
FP16_MODEL = ROOT / "results/phase3/onnx/fp16/vision_connector_fp16_v5.onnx"
INPUT = ROOT / "results/phase3/onnx/benchmark/input_pixel_values.npy"
REF = ROOT / "results/phase3/onnx/fp16_benchmark/Tesla_T4_Day8/b0_reference_output.npy"
SHAPE = (1, 3, 512, 512)
OUT_SHAPE = (1, 64, 960)


def cuda_available() -> bool:
    return torch.cuda.is_available() and "CUDAExecutionProvider" in ort.get_available_providers()


def test_timing_stats_lightweight():
    values = [10.0, 20.0, 30.0, 40.0]
    stats = timing_stats(values)
    assert stats["runs"] == 4
    assert stats["mean_ms"] == 25.0
    assert stats["min_ms"] == 10.0
    assert stats["max_ms"] == 40.0
    assert percentile(values, 50) == 25.0


def test_fp16_conversion_report_lightweight():
    report_path = FP16_MODEL.with_suffix(".conversion_report.json")
    if not report_path.is_file():
        pytest.skip("FP16 conversion report not generated")
    report = json.loads(report_path.read_text())
    assert report["external_input_type"] == "FLOAT"
    assert report["external_output_type"] == "FLOAT"
    assert report["output_size_mib"] < report["source_size_mib"]
    assert report["onnx_checker_passed"] is True
    assert report["original_model_modified"] is False


@pytest.mark.skipif(not cuda_available(), reason="CUDAExecutionProvider unavailable")
def test_fp16_model_load_interface():
    if not FP16_MODEL.is_file():
        pytest.skip("FP16 model not generated")
    session = ort.InferenceSession(str(FP16_MODEL), providers=["CUDAExecutionProvider"])
    assert "CUDAExecutionProvider" in session.get_providers()
    assert session.get_inputs()[0].name == "pixel_values"
    assert session.get_outputs()[0].name == "visual_tokens"
    assert session.get_inputs()[0].type == "tensor(float)"
    assert session.get_outputs()[0].type == "tensor(float)"
    assert tuple(session.get_inputs()[0].shape) == SHAPE
    assert tuple(session.get_outputs()[0].shape) == OUT_SHAPE


@pytest.mark.skipif(not cuda_available(), reason="CUDAExecutionProvider unavailable")
def test_fp16_actual_inference_shape_and_finite():
    if not FP16_MODEL.is_file() or not INPUT.is_file():
        pytest.skip("FP16 model or input not generated")
    backend = OnnxCudaBackend(FP16_MODEL, input_shape=SHAPE, output_shape=OUT_SHAPE).load()
    try:
        x = np.load(INPUT)
        y = np.asarray(backend.infer(x))
        assert y.shape == OUT_SHAPE
        assert not np.isnan(y).any()
        assert not np.isinf(y).any()
    finally:
        backend.close()


@pytest.mark.skipif(not cuda_available(), reason="CUDAExecutionProvider unavailable")
def test_fp16_actual_numerical_screening():
    if not FP16_MODEL.is_file() or not INPUT.is_file() or not REF.is_file():
        pytest.skip("FP16 model, input or reference not generated")
    ref = np.load(REF)
    x = np.load(INPUT)
    backend = OnnxCudaBackend(FP16_MODEL, input_shape=SHAPE, output_shape=OUT_SHAPE).load()
    try:
        y = np.asarray(backend.infer(x))
        diff = np.abs(ref.astype(np.float64) - y.astype(np.float64))
        cosine = float(
            np.dot(ref.ravel(), y.ravel())
            / (np.linalg.norm(ref) * np.linalg.norm(y))
        )
        assert y.shape == ref.shape == OUT_SHAPE
        assert diff.max() <= 0.12
        assert diff.mean() <= 0.01
        assert cosine >= 0.9999
    finally:
        backend.close()


@pytest.mark.skipif(not cuda_available(), reason="CUDAExecutionProvider unavailable")
def test_input_shape_validation():
    if not FP16_MODEL.is_file():
        pytest.skip("FP16 model not generated")
    backend = OnnxCudaBackend(FP16_MODEL, input_shape=SHAPE, output_shape=OUT_SHAPE).load()
    try:
        with pytest.raises(ValueError):
            backend.infer(np.zeros((1, 3), dtype=np.float32))
    finally:
        backend.close()
