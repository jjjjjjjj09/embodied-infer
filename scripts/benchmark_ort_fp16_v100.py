"""当前 V100 上的 ONNX Runtime FP16 基线，用于 TensorRT 初步对比。"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from inference.onnx.backend import OnnxCudaBackend


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results/phase4/tensorrt_initial/Tesla_V100_SXM2_32GB_run01"
MODEL = ROOT / "results/phase3/onnx/fp16/vision_connector_fp16_v5.onnx"
INPUT = ROOT / "results/phase3/onnx/benchmark/input_pixel_values.npy"


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def stats(values: list[float]) -> dict[str, Any]:
    mean = statistics.fmean(values)
    return {
        "runs": len(values),
        "mean_ms": round(mean, 4),
        "p50_ms": round(percentile(values, 50), 4),
        "p95_ms": round(percentile(values, 95), 4),
        "min_ms": round(min(values), 4),
        "max_ms": round(max(values), 4),
        "throughput_samples_per_s": round(1000.0 / mean, 4),
    }


def main() -> None:
    x = np.ascontiguousarray(np.load(INPUT))
    warmup, runs = 5, 20
    t0 = time.perf_counter()
    backend = OnnxCudaBackend(MODEL, input_shape=(1, 3, 512, 512), output_shape=(1, 64, 960)).load()
    iobinding = OnnxCudaBackend(
        MODEL, input_shape=(1, 3, 512, 512), output_shape=(1, 64, 960),
        use_iobinding=True, iobinding_mode="gpu_resident",
    ).load()
    load_s = time.perf_counter() - t0
    x_cuda = torch.from_numpy(x).cuda().contiguous()
    e2e: list[float] = []
    resident: list[float] = []
    output: np.ndarray | None = None

    for _ in range(warmup):
        backend.infer(x)
        iobinding.infer(x_cuda)
    torch.cuda.synchronize()
    for i in range(runs):
        t0 = time.perf_counter()
        y = np.asarray(backend.infer(x))
        torch.cuda.synchronize()
        e2e.append((time.perf_counter() - t0) * 1000.0)
        if i == 0:
            output = y.copy()
        t0 = time.perf_counter()
        iobinding.infer(x_cuda)
        torch.cuda.synchronize()
        resident.append((time.perf_counter() - t0) * 1000.0)
    np.save(RESULT_DIR / "outputs/onnxruntime_fp16_v100_output.npy", output)
    result = {
        "gpu": torch.cuda.get_device_name(0),
        "model": str(MODEL.relative_to(ROOT)),
        "load_time_s": round(load_s, 4),
        "warmup_runs": warmup,
        "measured_runs": runs,
        "e2e_cpu_to_cpu": stats(e2e),
        "device_resident": stats(resident),
        "output_shape": list(output.shape),
        "output_has_nan": bool(np.isnan(output).any()),
        "output_has_inf": bool(np.isinf(output).any()),
    }
    (RESULT_DIR / "ort_fp16_v100_baseline.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    backend.close()
    iobinding.close()


if __name__ == "__main__":
    main()
