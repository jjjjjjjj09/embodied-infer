"""第三阶段 Day 7：ONNX Runtime GPU 后端自动化测试。

使用 ORT 自带小型 sigmoid.onnx，避免每次测试加载 374 MB 视觉模型。
导入顺序固定为 torch → onnxruntime。
"""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch

import onnxruntime as ort
from inference.onnx.backend import OnnxCudaBackend


SHAPE = (3, 4, 5)
MODEL_PATH = os.path.join(os.path.dirname(ort.__file__), "datasets", "sigmoid.onnx")


def cuda_provider_available() -> bool:
    return torch.cuda.is_available() and "CUDAExecutionProvider" in ort.get_available_providers()


pytestmark = pytest.mark.skipif(not cuda_provider_available(), reason="CUDAExecutionProvider unavailable")


@pytest.fixture
def small_input() -> np.ndarray:
    return np.random.RandomState(7).rand(*SHAPE).astype(np.float32)


def test_cuda_provider_check():
    assert torch.cuda.is_available()
    assert "CUDAExecutionProvider" in ort.get_available_providers()


def test_onnx_gpu_model_load():
    backend = OnnxCudaBackend(MODEL_PATH, input_shape=SHAPE, output_shape=SHAPE).load()
    try:
        stats = backend.get_stats()
        assert stats["device"] == "cuda:0"
        assert stats["provider"] == "CUDAExecutionProvider"
        assert stats["load_time_s"] >= 0
    finally:
        backend.close()


def test_input_shape_check():
    backend = OnnxCudaBackend(MODEL_PATH, input_shape=SHAPE, output_shape=SHAPE).load()
    try:
        with pytest.raises(ValueError):
            backend.infer(np.zeros((3, 4), dtype=np.float32))
    finally:
        backend.close()


def test_output_shape_check(small_input):
    backend = OnnxCudaBackend(MODEL_PATH, input_shape=SHAPE, output_shape=SHAPE).load()
    try:
        output = backend.infer(small_input)
        assert tuple(output.shape) == SHAPE
    finally:
        backend.close()


def test_iobinding_output_consistency(small_input):
    normal = OnnxCudaBackend(MODEL_PATH, input_shape=SHAPE, output_shape=SHAPE).load()
    cpu_binding = OnnxCudaBackend(
        MODEL_PATH, input_shape=SHAPE, output_shape=SHAPE,
        use_iobinding=True, iobinding_mode="cpu",
    ).load()
    gpu_binding = OnnxCudaBackend(
        MODEL_PATH, input_shape=SHAPE, output_shape=SHAPE,
        use_iobinding=True, iobinding_mode="gpu_resident",
    ).load()
    try:
        ref = np.asarray(normal.infer(small_input))
        cpu_out = np.asarray(cpu_binding.infer(small_input))
        gpu_tensor = gpu_binding.infer(torch.from_numpy(small_input).cuda())
        gpu_out = gpu_tensor.detach().cpu().numpy()
        assert np.abs(ref - cpu_out).max() <= 1e-6
        assert np.abs(ref - gpu_out).max() <= 1e-6
        assert not np.isnan(gpu_out).any()
        assert not np.isinf(gpu_out).any()
    finally:
        normal.close()
        cpu_binding.close()
        gpu_binding.close()


def test_exception_input_handling(small_input):
    backend = OnnxCudaBackend(MODEL_PATH, input_shape=SHAPE, output_shape=SHAPE)
    with pytest.raises(RuntimeError):
        backend.infer(small_input)
    backend = backend.load()
    try:
        with pytest.raises(TypeError):
            backend.infer(small_input.astype(np.float64))
        binding_cpu = OnnxCudaBackend(
            MODEL_PATH, input_shape=SHAPE, output_shape=SHAPE,
            use_iobinding=True, iobinding_mode="cpu",
        ).load()
        try:
            with pytest.raises(ValueError):
                binding_cpu.infer(torch.from_numpy(small_input).cuda())
        finally:
            binding_cpu.close()
    finally:
        backend.close()
