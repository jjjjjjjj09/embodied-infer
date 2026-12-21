"""Day9：ONNX 视觉前端闭环适配测试。

轻量测试使用 ORT 自带 sigmoid.onnx；真实模型只做一次接口检查，避免重复加载大模型。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import onnxruntime as ort

from inference.onnx import vision_policy_adapter as adapter
from inference.onnx.vision_policy_adapter import VisionPolicyBackend, VisionPolicyBackendConfig
from inference.pytorch_backend import PyTorchBackend
from policies.adapters import ActionAdapter


ROOT = Path(__file__).resolve().parents[1]
SMALL_MODEL = Path(os.path.dirname(ort.__file__)) / "datasets" / "sigmoid.onnx"
SMALL_SHAPE = (3, 4, 5)
REAL_MODELS = [
    ROOT / "results/phase3/onnx/exported_models/vision_connector.onnx",
    ROOT / "results/phase3/onnx/fp16/vision_connector_fp16_v5.onnx",
]


def cuda_provider_available() -> bool:
    return torch.cuda.is_available() and "CUDAExecutionProvider" in ort.get_available_providers()


pytestmark = pytest.mark.skipif(not cuda_provider_available(), reason="CUDAExecutionProvider unavailable")


class FakeVision:
    dtype = torch.bfloat16


class FakeVLM:
    def __init__(self) -> None:
        self.vision_model = FakeVision()


class FakeVWE:
    def __init__(self) -> None:
        self.vlm = FakeVLM()

    def get_vlm_model(self) -> FakeVLM:
        return self.vlm

    def embed_image(self, image: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(image)


class FakeModel:
    def __init__(self) -> None:
        self.vlm_with_expert = FakeVWE()


def make_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, mode: str, cast: bool = True) -> VisionPolicyBackend:
    monkeypatch.setattr(adapter, "INPUT_SHAPE", SMALL_SHAPE)
    monkeypatch.setattr(adapter, "OUTPUT_SHAPE", SMALL_SHAPE)
    config = VisionPolicyBackendConfig(
        model_path=SMALL_MODEL,
        task="libero_spatial",
        task_ids=(8,),
        image_size=256,
        n_action_steps=10,
        precision="fp32",
        vision_backend=mode,
        vision_model_path=SMALL_MODEL,
        cast_to_native_vision_dtype=cast,
    )
    backend = VisionPolicyBackend(config)

    def fake_load(self: Any, _overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        self.policy = type("Policy", (), {"model": FakeModel()})()
        return {}

    monkeypatch.setattr(PyTorchBackend, "load_model", fake_load)
    backend.load_model()
    return backend


def test_vision_output_shape_check():
    x = torch.randn(SMALL_SHAPE, dtype=torch.float32)
    backend = OnnxWrapper = None
    # 避免在此测试中加载真实 policy；直接验证小模型 session 接口。
    session = ort.InferenceSession(str(SMALL_MODEL), providers=["CUDAExecutionProvider"])
    y = np.asarray(session.run(["y"], {"x": x.numpy()})[0])
    assert y.shape == SMALL_SHAPE
    assert np.isfinite(y).all()


@pytest.mark.parametrize("mode", ["onnx_fp32", "onnx_fp16"])
def test_onnx_backend_interface(monkeypatch, tmp_path, mode):
    backend = make_backend(monkeypatch, tmp_path, mode=mode)
    try:
        x = torch.randn(SMALL_SHAPE, dtype=torch.float32)
        y = backend.policy.model.vlm_with_expert.embed_image(x)
        assert tuple(y.shape) == SMALL_SHAPE
        assert y.dtype == torch.bfloat16
        assert torch.isfinite(y).all()
        stats = backend.get_stats()["vision_backend"]
        assert stats["mode"] == mode
        assert "CUDAExecutionProvider" in stats["session_providers"]
        assert stats["output_shape"] == list(SMALL_SHAPE)
    finally:
        backend.close()


def test_dtype_cast_can_be_disabled(monkeypatch, tmp_path):
    backend = make_backend(monkeypatch, tmp_path, mode="onnx_fp16", cast=False)
    try:
        x = torch.randn(SMALL_SHAPE, dtype=torch.float32)
        y = backend.policy.model.vlm_with_expert.embed_image(x)
        assert y.dtype == torch.float32
    finally:
        backend.close()


def test_onnx_backend_exception_handling(monkeypatch, tmp_path):
    backend = make_backend(monkeypatch, tmp_path, mode="onnx_fp16")
    try:
        embed = backend.policy.model.vlm_with_expert.embed_image
        with pytest.raises(ValueError):
            embed(torch.randn((3, 4), dtype=torch.float32))
        with pytest.raises(ValueError):
            bad = torch.randn(SMALL_SHAPE)
            bad[0, 0, 0] = float("nan")
            embed(bad)
        backend._session.run = lambda *_args, **_kwargs: [np.full(SMALL_SHAPE, np.nan, dtype=np.float32)]
        with pytest.raises(RuntimeError):
            embed(torch.randn(SMALL_SHAPE))
        assert backend.get_stats()["vision_backend"]["errors"]
    finally:
        backend.close()


def test_action_dimension_check():
    postprocessor = lambda x: x  # noqa: E731
    adapter_actions = ActionAdapter(postprocessor, action_dim=7, n_action_steps=10)
    block = np.zeros((1, 50, 7), dtype=np.float32)
    actions = adapter_actions.process(block)
    assert len(actions) == 50
    assert all(a.shape == (7,) for a in actions)
    with pytest.raises(ValueError):
        adapter_actions.process(np.zeros((1, 50, 6), dtype=np.float32))
    with pytest.raises(ValueError):
        bad = np.zeros((1, 50, 7), dtype=np.float32)
        bad[0, 0, 0] = np.nan
        adapter_actions.process(bad)


@pytest.mark.parametrize("model_path", REAL_MODELS)
def test_real_onnx_model_interface(model_path):
    if not model_path.is_file():
        pytest.skip(f"model not found: {model_path}")
    session = ort.InferenceSession(str(model_path), providers=["CUDAExecutionProvider"])
    assert "CUDAExecutionProvider" in session.get_providers()
    assert session.get_inputs()[0].name == "pixel_values"
    assert session.get_outputs()[0].name == "visual_tokens"
    assert session.get_inputs()[0].type == "tensor(float)"
    assert session.get_outputs()[0].type == "tensor(float)"
    assert tuple(session.get_inputs()[0].shape) == (1, 3, 512, 512)
    assert tuple(session.get_outputs()[0].shape) == (1, 64, 960)
