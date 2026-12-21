"""ONNX Runtime CUDA 推理后端，支持普通执行与 I/O Binding。

注意：
- 模块导入顺序固定为 torch → onnxruntime，避免 CUDA/cuDNN 动态库加载失败；
- 不替换或修改现有 PyTorchBackend；
- 默认输入/输出对应 SmolVLA 视觉前端，但可通过构造参数用于小型测试模型。
"""
from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

import onnxruntime as ort


class OnnxCudaBackend:
    """统一 ONNX Runtime CUDA 推理接口。"""

    def __init__(
        self,
        model_path: str | Path,
        *,
        input_shape: Sequence[int] = (1, 3, 512, 512),
        output_shape: Sequence[int] = (1, 64, 960),
        input_name: str | None = None,
        output_name: str | None = None,
        use_iobinding: bool = False,
        iobinding_mode: str = "gpu_resident",
        device_id: int = 0,
    ):
        self.model_path = Path(model_path)
        self.input_shape = tuple(int(v) for v in input_shape)
        self.output_shape = tuple(int(v) for v in output_shape)
        self.input_name = input_name
        self.output_name = output_name
        self.use_iobinding = bool(use_iobinding)
        if iobinding_mode not in {"gpu_resident", "cpu"}:
            raise ValueError("iobinding_mode must be 'gpu_resident' or 'cpu'")
        self.iobinding_mode = iobinding_mode
        self.device_id = int(device_id)

        self.session: ort.InferenceSession | None = None
        self._binding: ort.IOBinding | None = None
        self._input_cpu: np.ndarray | None = None
        self._output_cpu: np.ndarray | None = None
        self._input_gpu: torch.Tensor | None = None
        self._output_gpu: torch.Tensor | None = None
        self._latencies_ms: list[float] = []
        self._load_time_s: float | None = None
        self._provider: str | None = None

    def load(self) -> "OnnxCudaBackend":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; cannot load OnnxCudaBackend")
        available = ort.get_available_providers()
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(f"CUDAExecutionProvider unavailable; providers={available}")
        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        t0 = time.perf_counter()
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=["CUDAExecutionProvider"],
        )
        self._load_time_s = time.perf_counter() - t0
        self.input_name = self.input_name or self.session.get_inputs()[0].name
        self.output_name = self.output_name or self.session.get_outputs()[0].name

        session_providers = self.session.get_providers()
        if "CUDAExecutionProvider" not in session_providers:
            raise RuntimeError(f"session does not use CUDAExecutionProvider: {session_providers}")
        self._provider = "CUDAExecutionProvider"

        if self.use_iobinding:
            self._binding = self.session.io_binding()
            if self.iobinding_mode == "gpu_resident":
                self._input_gpu = torch.empty(
                    self.input_shape, dtype=torch.float32, device=f"cuda:{self.device_id}"
                )
                self._output_gpu = torch.empty(
                    self.output_shape, dtype=torch.float32, device=f"cuda:{self.device_id}"
                )
                self._binding.bind_input(
                    self.input_name,
                    device_type="cuda",
                    device_id=self.device_id,
                    element_type=np.float32,
                    shape=self.input_shape,
                    buffer_ptr=self._input_gpu.data_ptr(),
                )
                self._binding.bind_output(
                    self.output_name,
                    device_type="cuda",
                    device_id=self.device_id,
                    element_type=np.float32,
                    shape=self.output_shape,
                    buffer_ptr=self._output_gpu.data_ptr(),
                )
            else:
                self._input_cpu = np.empty(self.input_shape, dtype=np.float32)
                self._output_cpu = np.empty(self.output_shape, dtype=np.float32)
                # CPU bind_input 会在绑定时复制缓冲区内容，因此不能在此处提前绑定；
                # 每次 infer() 写入输入后再创建绑定。
                self._binding = None
        return self

    def _validate(self, value: np.ndarray | torch.Tensor) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            arr = value.detach().cpu().numpy()
        elif isinstance(value, np.ndarray):
            arr = value
        else:
            raise TypeError("input must be np.ndarray or torch.Tensor")
        if arr.dtype != np.float32:
            raise TypeError(f"input dtype must be float32, got {arr.dtype}")
        if tuple(arr.shape) != self.input_shape:
            raise ValueError(f"input shape must be {self.input_shape}, got {tuple(arr.shape)}")
        return np.ascontiguousarray(arr)

    def infer(self, value: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        if self.session is None or self._provider is None:
            raise RuntimeError("backend is not loaded; call load() first")
        is_cuda_tensor = isinstance(value, torch.Tensor) and value.is_cuda
        if is_cuda_tensor:
            tensor = value
            if tensor.dtype != torch.float32:
                raise TypeError(f"input dtype must be float32, got {tensor.dtype}")
            if tuple(tensor.shape) != self.input_shape:
                raise ValueError(f"input shape must be {self.input_shape}, got {tuple(tensor.shape)}")
            arr: np.ndarray | None = None
        else:
            arr = self._validate(value)
        t0 = time.perf_counter()
        if self.use_iobinding and self._binding is not None:
            if self.iobinding_mode == "gpu_resident":
                assert self._input_gpu is not None and self._output_gpu is not None
                source = tensor if is_cuda_tensor else torch.from_numpy(arr).to(device=self._input_gpu.device)
                self._input_gpu.copy_(source)
                self.session.run_with_iobinding(self._binding)
                torch.cuda.synchronize(self.device_id)
                result: np.ndarray | torch.Tensor = self._output_gpu
            else:
                assert self._input_cpu is not None and self._output_cpu is not None
                if is_cuda_tensor:
                    raise ValueError("CPU I/O Binding mode requires a CPU numpy input")
                np.copyto(self._input_cpu, arr)
                binding = self.session.io_binding()
                binding.bind_input(
                    self.input_name,
                    device_type="cpu",
                    device_id=0,
                    element_type=np.float32,
                    shape=self.input_shape,
                    buffer_ptr=self._input_cpu.ctypes.data,
                )
                binding.bind_output(
                    self.output_name,
                    device_type="cpu",
                    device_id=0,
                    element_type=np.float32,
                    shape=self.output_shape,
                    buffer_ptr=self._output_cpu.ctypes.data,
                )
                self.session.run_with_iobinding(binding)
                torch.cuda.synchronize(self.device_id)
                result = self._output_cpu.copy()
        else:
            if is_cuda_tensor:
                raise ValueError("normal CUDA session mode requires a CPU numpy input")
            result = np.asarray(
                self.session.run([self.output_name], {self.input_name: arr})[0]
            )
            torch.cuda.synchronize(self.device_id)
        self._latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        result_shape = tuple(result.shape)
        if result_shape != self.output_shape:
            raise RuntimeError(f"output shape {result_shape} != expected {self.output_shape}")
        return result

    def get_device(self) -> str:
        if not torch.cuda.is_available():
            return "cpu"
        return f"cuda:{self.device_id}"

    def get_stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "backend": "OnnxCudaBackend",
            "device": self.get_device(),
            "provider": self._provider,
            "iobinding": self.use_iobinding,
            "iobinding_mode": self.iobinding_mode if self.use_iobinding else None,
            "input_shape": list(self.input_shape),
            "output_shape": list(self.output_shape),
            "load_time_s": self._load_time_s,
            "inference_count": len(self._latencies_ms),
        }
        if self._latencies_ms:
            stats.update({
                "last_latency_ms": round(self._latencies_ms[-1], 4),
                "mean_latency_ms": round(statistics.fmean(self._latencies_ms), 4),
                "min_latency_ms": round(min(self._latencies_ms), 4),
                "max_latency_ms": round(max(self._latencies_ms), 4),
            })
        return stats

    def close(self) -> None:
        self._binding = None
        self._input_cpu = None
        self._output_cpu = None
        self._input_gpu = None
        self._output_gpu = None
        self.session = None
