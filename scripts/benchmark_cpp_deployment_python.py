"""C++ TensorRT 部署对比用的 Python TensorRT FP32 正式基准。"""
from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from inference.tensorrt.runtime import TensorRTEngineRunner

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01"
ENGINE = ROOT / "results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/engines/trt_fp32_from_fp32_onnx.engine"
INPUT = RESULT / "input_pixel_values.bin"
WARMUP = 10
RUNS = 50


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def stats(values: list[float]) -> dict[str, Any]:
    mean = float(np.mean(values))
    return {
        "runs": len(values),
        "mean_ms": round(mean, 4),
        "p50_ms": round(percentile(values, 50), 4),
        "p95_ms": round(percentile(values, 95), 4),
        "p99_ms": round(percentile(values, 99), 4),
        "min_ms": round(min(values), 4),
        "max_ms": round(max(values), 4),
        "throughput_samples_per_s": round(1000.0 / mean, 4),
    }


def process_memory_mib() -> float | None:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    )
    pid = str(os.getpid())
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0] == pid:
            return float(parts[1])
    return None


def main() -> None:
    x = np.fromfile(INPUT, dtype=np.float32).reshape(1, 3, 512, 512)
    t0 = time.perf_counter()
    runner = TensorRTEngineRunner(ENGINE)
    load_s = time.perf_counter() - t0
    mem_after_load = process_memory_mib()

    t0 = time.perf_counter()
    first = np.asarray(runner.infer(x))
    first_s = time.perf_counter() - t0
    np.save(RESULT / "python_reference.npy", first)
    x_cuda = torch.from_numpy(x).cuda().contiguous()

    e2e: list[float] = []
    resident: list[float] = []
    rows: list[list[Any]] = []

    for _ in range(WARMUP):
        runner.infer(x)
        runner.infer_gpu(x_cuda)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    runner.infer(x)
    first_e2e_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    runner.infer_gpu(x_cuda)
    first_resident_s = time.perf_counter() - t0

    for i in range(RUNS):
        t0 = time.perf_counter()
        runner.infer(x)
        torch.cuda.synchronize()
        e2e.append((time.perf_counter() - t0) * 1000.0)
        rows.append(["e2e_cpu_to_cpu", i + 1, round(e2e[-1], 4)])
    for i in range(RUNS):
        t0 = time.perf_counter()
        runner.infer_gpu(x_cuda)
        torch.cuda.synchronize()
        resident.append((time.perf_counter() - t0) * 1000.0)
        rows.append(["device_resident", i + 1, round(resident[-1], 4)])

    mem_after = process_memory_mib()
    summary = {
        "backend": "Python TensorRT FP32",
        "engine": str(ENGINE.relative_to(ROOT)),
        "input": str(INPUT.relative_to(ROOT)),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "warmup_runs": WARMUP,
        "measured_runs": RUNS,
        "load_time_s": round(load_s, 4),
        "first_inference_s": round(first_s, 4),
        "first_e2e_s": round(first_e2e_s, 4),
        "first_resident_s": round(first_resident_s, 4),
        "e2e_cpu_to_cpu": {
            "latency": stats(e2e),
            "first_inference_ms": round(first_e2e_s * 1000.0, 4),
            "process_gpu_memory_mib": {"after_load": mem_after_load, "after_benchmark": mem_after},
        },
        "device_resident": {
            "latency": stats(resident),
            "first_inference_ms": round(first_resident_s * 1000.0, 4),
            "process_gpu_memory_mib": {"after_load": mem_after_load, "after_benchmark": mem_after},
        },
        "output_shape": list(first.shape),
        "output_dtype": str(first.dtype),
        "has_nan": bool(np.isnan(first).any()),
        "has_inf": bool(np.isinf(first).any()),
    }
    (RESULT / "python_benchmark_summary.json").write_text(json.dumps(summary, indent=2))
    with (RESULT / "python_inference_latency.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scope", "iteration", "wall_ms"])
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
