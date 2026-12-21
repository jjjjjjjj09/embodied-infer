"""TensorRT Engine 加载与 CUDA 执行。"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    import tensorrt as trt
except ImportError as exc:  # pragma: no cover - 取决于运行环境
    raise RuntimeError(
        "TensorRT unavailable. Activate .venv-trt or install a compatible TensorRT package."
    ) from exc


class TensorRTEngineRunner:
    """固定 shape TensorRT Engine 的最小可用 Runtime。"""

    def __init__(self, engine_path: str | Path, logger: trt.Logger | None = None):
        self.engine_path = Path(engine_path)
        self.logger = logger or trt.Logger(trt.Logger.WARNING)
        self._load_started = time.perf_counter()
        self._load_time_s: float | None = None
        self._latencies_ms: list[float] = []
        self._errors: list[str] = []
        self._closed = False
        self.load()

    def load(self) -> "TensorRTEngineRunner":
        engine_path = self.engine_path
        if not engine_path.is_file():
            raise FileNotFoundError(engine_path)
        self.runtime = trt.Runtime(self.logger)
        data = engine_path.read_bytes()
        if not data:
            raise RuntimeError("empty TensorRT engine file")
        self.engine = self.runtime.deserialize_cuda_engine(data)
        if self.engine is None:
            raise RuntimeError("failed to deserialize TensorRT engine")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("failed to create TensorRT execution context")

        self.input_name: str | None = None
        self.output_name: str | None = None
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT and self.input_name is None:
                self.input_name = name
            elif mode == trt.TensorIOMode.OUTPUT and self.output_name is None:
                self.output_name = name
        if self.input_name is None or self.output_name is None:
            raise RuntimeError("engine does not expose one input and one output")

        self.input_shape = tuple(int(x) for x in self.engine.get_tensor_shape(self.input_name))
        self.output_shape = tuple(int(x) for x in self.engine.get_tensor_shape(self.output_name))
        self.input_dtype = self._torch_dtype(self.engine.get_tensor_dtype(self.input_name))
        self.output_dtype = self._torch_dtype(self.engine.get_tensor_dtype(self.output_name))
        if self.input_dtype != torch.float32 or self.output_dtype != torch.float32:
            raise RuntimeError(f"unexpected engine dtype: {self.input_dtype}, {self.output_dtype}")

        self._device = torch.device("cuda:0")
        self._stream = torch.cuda.Stream(device=self._device)
        self._input_tensors: list[torch.Tensor] = []
        self._output_tensors: list[torch.Tensor] = []
        self._load_time_s = time.perf_counter() - self._load_started
        self._closed = False
        return self

    @staticmethod
    def _torch_dtype(dtype: trt.DataType) -> torch.dtype:
        if dtype == trt.float32:
            return torch.float32
        if dtype == trt.float16:
            return torch.float16
        if dtype == trt.int32:
            return torch.int32
        if dtype == trt.int64:
            return torch.int64
        raise TypeError(f"unsupported TensorRT dtype: {dtype}")

    def _allocate_buffers(self) -> None:
        self._input_tensors.clear()
        self._output_tensors.clear()
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            shape = tuple(int(x) for x in self.engine.get_tensor_shape(name))
            dtype = self._torch_dtype(self.engine.get_tensor_dtype(name))
            tensor = torch.empty(shape, dtype=dtype, device=self._device).contiguous()
            if mode == trt.TensorIOMode.INPUT:
                self._input_tensors.append(tensor)
            else:
                self._output_tensors.append(tensor)
            self.context.set_tensor_address(name, tensor.data_ptr())

    def _bind_input(self, value: np.ndarray | torch.Tensor) -> None:
        if len(self._input_tensors) != 1:
            raise RuntimeError("expected exactly one input tensor")
        target = self._input_tensors[0]
        if isinstance(value, torch.Tensor):
            if not value.is_cuda:
                raise TypeError("device-resident inference requires a CUDA tensor")
            if not value.is_contiguous():
                raise ValueError("CUDA input tensor must be contiguous")
            source = value
        else:
            arr = np.ascontiguousarray(value)
            if arr.dtype != np.float32:
                raise TypeError(f"input dtype must be float32, got {arr.dtype}")
            source = torch.from_numpy(arr).to(device=self._device)
        if tuple(source.shape) != self.input_shape:
            raise ValueError(f"input shape must be {self.input_shape}, got {tuple(source.shape)}")
        target.copy_(source)

    def infer(
        self,
        value: np.ndarray | torch.Tensor,
        *,
        return_cpu: bool = True,
        stream: torch.cuda.Stream | None = None,
    ) -> np.ndarray | torch.Tensor:
        if self._closed:
            raise RuntimeError("TensorRT runner is closed")
        started = time.perf_counter()
        try:
            if not self._input_tensors:
                self._allocate_buffers()
            stream = stream or self._stream
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self._bind_input(value)
                if not self.context.execute_async_v3(stream.cuda_stream):
                    raise RuntimeError("TensorRT execute_async_v3 failed")
            stream.synchronize()
            if len(self._output_tensors) != 1:
                raise RuntimeError("expected exactly one output tensor")
            output = self._output_tensors[0]
            return output.detach().cpu().numpy().copy() if return_cpu else output
        except Exception as exc:
            self._errors.append(f"{type(exc).__name__}: {exc}")
            raise
        finally:
            self._latencies_ms.append((time.perf_counter() - started) * 1000.0)

    def infer_gpu(self, value: torch.Tensor) -> torch.Tensor:
        if not isinstance(value, torch.Tensor) or not value.is_cuda:
            raise TypeError("infer_gpu requires a CUDA torch.Tensor")
        return self.infer(value, return_cpu=False)

    def get_device(self) -> str:
        return "cuda:0"

    def get_stats(self) -> dict[str, Any]:
        values = np.asarray(self._latencies_ms, dtype=np.float64)
        latency: dict[str, Any] = {"count": len(values)}
        if values.size:
            latency.update({
                "mean_ms": round(float(values.mean()), 4),
                "p50_ms": round(float(np.percentile(values, 50)), 4),
                "p95_ms": round(float(np.percentile(values, 95)), 4),
                "p99_ms": round(float(np.percentile(values, 99)), 4),
                "min_ms": round(float(values.min()), 4),
                "max_ms": round(float(values.max()), 4),
            })
        info = self.info()
        info.update({
            "load_time_s": self._load_time_s,
            "latency": latency,
            "errors": self._errors,
            "device": self.get_device(),
            "stream_synchronization": "torch.cuda.Stream + execute_async_v3 + stream.synchronize()",
            "hardware_compatibility_hint": "Serialized TensorRT engines are not portable across GPU architecture or TensorRT version.",
        })
        return info

    def close(self) -> None:
        self._input_tensors.clear()
        self._output_tensors.clear()
        self.context = None
        self.engine = None
        self.runtime = None
        self._closed = True

    def info(self) -> dict[str, Any]:
        return {
            "engine_path": str(self.engine_path),
            "input_name": self.input_name,
            "output_name": self.output_name,
            "input_shape": list(self.input_shape),
            "output_shape": list(self.output_shape),
            "input_dtype": str(self.input_dtype),
            "output_dtype": str(self.output_dtype),
            "num_io_tensors": self.engine.num_io_tensors,
        }
