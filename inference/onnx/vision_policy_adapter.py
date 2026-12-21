"""可切换 SmolVLA 视觉前端适配器。

三种模式：
- pytorch：保留原始 PyTorch vision_model + connector；
- onnx_fp32：用 Day3 FP32 ONNX 替换视觉前端；
- onnx_fp16：用 Day8 FP16 ONNX 替换视觉前端。

只替换 `vlm_with_expert.embed_image()`，SmolVLA 主体网络、state、language、
action head、KV cache 和去噪流程保持不变。不修改原始模型权重或 PyTorchBackend。
"""
from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np
import torch

import onnxruntime as ort

from benchmark.timing import TimingStats
from inference.pytorch_backend import PyTorchBackend, PyTorchBackendConfig


ROOT = Path(__file__).resolve().parents[2]
FP32_ONNX = ROOT / "results/phase3/onnx/exported_models/vision_connector.onnx"
FP16_ONNX = ROOT / "results/phase3/onnx/fp16/vision_connector_fp16_v5.onnx"
MODELS = {"onnx_fp32": FP32_ONNX, "onnx_fp16": FP16_ONNX}
VALID_MODES = {"pytorch", "onnx_fp32", "onnx_fp16"}
INPUT_SHAPE = (1, 3, 512, 512)
OUTPUT_SHAPE = (1, 64, 960)


@dataclass
class VisionPolicyBackendConfig(PyTorchBackendConfig):
    vision_backend: str = "pytorch"
    vision_model_path: Path | None = None
    cast_to_native_vision_dtype: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.vision_backend not in VALID_MODES:
            raise ValueError(f"vision_backend must be one of {sorted(VALID_MODES)}")
        if self.vision_backend != "pytorch":
            path = self.vision_model_path or MODELS[self.vision_backend]
            if not Path(path).is_file():
                raise FileNotFoundError(path)


class VisionPolicyBackend(PyTorchBackend):
    """在 PyTorchBackend 之上按配置替换视觉前端。"""

    def __init__(self, config: VisionPolicyBackendConfig):
        super().__init__(config)
        self.vision_config = config
        self._session: ort.InferenceSession | None = None
        self._original_embed_image: Any = None
        self._patched_embed_image: Any = None
        self._vwe: Any = None
        self._native_vision_dtype: torch.dtype | None = None
        self._vision_calls = 0
        self._vision_ms: TimingStats = TimingStats()
        self._vision_errors: list[str] = []
        self._vision_output_shape: tuple[int, ...] | None = None

    def load_model(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        info = super().load_model(overrides)
        if self.vision_config.vision_backend != "pytorch":
            self._install_onnx_vision()
        info.update({
            "vision_backend": self.vision_config.vision_backend,
            "vision_model_path": None
            if self.vision_config.vision_backend == "pytorch"
            else str(self._resolved_vision_model_path().relative_to(ROOT)),
            "native_vision_dtype": str(self._native_vision_dtype),
            "output_cast_to_native_dtype": self.vision_config.cast_to_native_vision_dtype,
        })
        return info

    def _resolved_vision_model_path(self) -> Path:
        return self.vision_config.vision_model_path or MODELS[self.vision_config.vision_backend]

    def _install_onnx_vision(self) -> None:
        if self.policy is None:
            raise RuntimeError("policy is not loaded")
        vwe = self.policy.model.vlm_with_expert
        vlm = vwe.get_vlm_model()
        self._vwe = vwe
        self._native_vision_dtype = vlm.vision_model.dtype

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(self._resolved_vision_model_path()),
            sess_options=options,
            providers=["CUDAExecutionProvider"],
        )
        providers = self._session.get_providers()
        if "CUDAExecutionProvider" not in providers:
            raise RuntimeError(f"CUDAExecutionProvider unavailable in vision session: {providers}")
        input_info = self._session.get_inputs()[0]
        output_info = self._session.get_outputs()[0]
        if tuple(input_info.shape) != INPUT_SHAPE or input_info.type != "tensor(float)":
            raise RuntimeError(f"unexpected ONNX input interface: {input_info.shape} {input_info.type}")
        if tuple(output_info.shape) != OUTPUT_SHAPE or output_info.type != "tensor(float)":
            raise RuntimeError(f"unexpected ONNX output interface: {output_info.shape} {output_info.type}")

        self._original_embed_image = vwe.embed_image
        backend = self

        def onnx_embed_image(_self: Any, image: torch.Tensor) -> torch.Tensor:
            started = time.perf_counter()
            try:
                if tuple(image.shape) != INPUT_SHAPE:
                    raise ValueError(f"unexpected image shape {tuple(image.shape)}, expected {INPUT_SHAPE}")
                arr = np.ascontiguousarray(image.detach().float().cpu().numpy())
                if not np.isfinite(arr).all():
                    raise ValueError("image input contains NaN or Inf")
                outputs = backend._session.run([output_info.name], {input_info.name: arr})
                out = np.asarray(outputs[0])
                if out.shape != OUTPUT_SHAPE:
                    raise RuntimeError(f"unexpected ONNX visual output shape {out.shape}")
                if not np.isfinite(out).all():
                    raise RuntimeError("ONNX visual output contains NaN or Inf")
                dtype = backend._native_vision_dtype if backend.vision_config.cast_to_native_vision_dtype else torch.float32
                result = torch.from_numpy(out).to(device=image.device, dtype=dtype)
                backend._vision_output_shape = tuple(result.shape)
                return result
            except Exception as exc:
                backend._vision_errors.append(f"{type(exc).__name__}: {exc}")
                raise
            finally:
                backend._vision_calls += 1
                backend._vision_ms.add((time.perf_counter() - started) * 1000.0)

        self._patched_embed_image = MethodType(onnx_embed_image, vwe)
        vwe.embed_image = self._patched_embed_image

    def native_embed_image(self, image: torch.Tensor) -> torch.Tensor:
        """调用被替换前的原始视觉前端，用于同一输入下的数值对照。"""
        if self._original_embed_image is None:
            if self.policy is None:
                raise RuntimeError("policy is not loaded")
            return self.policy.model.vlm_with_expert.embed_image(image)
        return self._original_embed_image(image)

    def visual_feature_probe(self, observation: dict[str, Any]) -> dict[str, Any]:
        if self.policy is None or self.observation_adapter is None:
            raise RuntimeError("backend is not loaded")
        batch = self.preprocess(observation)
        images, masks = self.policy.prepare_images(batch)
        if not images or tuple(images[0].shape) != INPUT_SHAPE:
            raise RuntimeError(f"unexpected prepared images: {[tuple(x.shape) for x in images]}")
        with torch.inference_mode():
            native = self.native_embed_image(images[0])
            deployed = self.policy.model.vlm_with_expert.embed_image(images[0])
        native_np = native.detach().float().cpu().numpy().copy()
        deployed_np = deployed.detach().float().cpu().numpy().copy()
        diff = np.abs(native_np.astype(np.float64) - deployed_np.astype(np.float64))
        denom = np.linalg.norm(native_np) * np.linalg.norm(deployed_np)
        return {
            "vision_backend": self.vision_config.vision_backend,
            "native_output_dtype": str(native.dtype),
            "deployed_output_dtype": str(deployed.dtype),
            "native_shape": list(native.shape),
            "deployed_shape": list(deployed.shape),
            "mask_shape": list(masks[0].shape),
            "mask_all_true": bool(masks[0].all()),
            "max_abs_error": float(diff.max()),
            "mean_abs_error": float(diff.mean()),
            "cosine_similarity": float(np.dot(native_np.ravel(), deployed_np.ravel()) / denom) if denom else 0.0,
            "native_has_nan": bool(np.isnan(native_np).any()),
            "native_has_inf": bool(np.isinf(native_np).any()),
            "deployed_has_nan": bool(np.isnan(deployed_np).any()),
            "deployed_has_inf": bool(np.isinf(deployed_np).any()),
            "native_output": native_np,
            "deployed_output": deployed_np,
        }

    def get_stats(self) -> dict[str, Any]:
        stats = super().get_stats()
        stats["vision_backend"] = {
            "mode": self.vision_config.vision_backend,
            "model_path": None
            if self.vision_config.vision_backend == "pytorch"
            else str(self._resolved_vision_model_path().relative_to(ROOT)),
            "session_providers": self._session.get_providers() if self._session else None,
            "native_vision_dtype": str(self._native_vision_dtype) if self._native_vision_dtype else None,
            "output_cast_to_native_dtype": self.vision_config.cast_to_native_vision_dtype,
            "calls": self._vision_calls,
            "latency": self._vision_ms.summary(),
            "output_shape": list(self._vision_output_shape) if self._vision_output_shape else None,
            "errors": self._vision_errors,
        }
        return stats

    def restore_vision(self) -> None:
        if self._vwe is not None and self._original_embed_image is not None:
            self._vwe.embed_image = self._original_embed_image
        self._session = None

    def close(self) -> None:
        self.restore_vision()
