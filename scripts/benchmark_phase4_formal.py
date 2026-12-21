"""Phase4 正式公平性能基准：R0 ORT FP32 / R1 ORT FP16 / R2 TRT FP32 / S1 TRT Day1 supplement。"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01"
INPUT = ROOT / "results/phase3/onnx/benchmark/input_pixel_values.npy"
INPUT_SHAPE = (1, 3, 512, 512)
OUTPUT_SHAPE = (1, 64, 960)
GROUPS = {
    "R0_ort_fp32": ("ort", ROOT / "results/phase3/onnx/exported_models/vision_connector.onnx"),
    "R1_ort_fp16": ("ort", ROOT / "results/phase3/onnx/fp16/vision_connector_fp16_v5.onnx"),
    "R2_trt_fp32": ("trt", RESULT_DIR / "engines/trt_fp32_from_fp32_onnx.engine"),
    "S1_trt_day1_fp32equiv": ("trt", ROOT / "results/phase4/tensorrt_initial/Tesla_V100_SXM2_32GB_run01/engines/vision_connector.engine"),
}


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"runs": 0}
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
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
        entries: list[float] = []
        pid = str(os.getpid())
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            if parts[0] == pid:
                return float(parts[1])
            entries.append(float(parts[1]))
        if len(entries) == 1:
            return entries[0]
    except Exception:
        return None
    return None


def load_ort(model: Path, gpu_resident: bool) -> tuple[Any, float]:
    from inference.onnx.backend import OnnxCudaBackend

    t0 = time.perf_counter()
    backend = OnnxCudaBackend(
        model, input_shape=INPUT_SHAPE, output_shape=OUTPUT_SHAPE,
        use_iobinding=gpu_resident,
        iobinding_mode="gpu_resident" if gpu_resident else "cpu",
    ).load()
    return backend, time.perf_counter() - t0


def load_trt(engine: Path) -> tuple[Any, float]:
    from inference.tensorrt.runtime import TensorRTEngineRunner

    t0 = time.perf_counter()
    runner = TensorRTEngineRunner(engine)
    return runner, time.perf_counter() - t0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=sorted(GROUPS), required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    args = parser.parse_args()

    backend_kind, artifact = GROUPS[args.group]
    x = np.ascontiguousarray(np.load(INPUT))
    if x.shape != INPUT_SHAPE or x.dtype != np.float32:
        raise ValueError(f"unexpected input {x.shape} {x.dtype}")
    if torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError("GPU changed; abort to avoid cross-GPU comparison")

    out_dir = RESULT_DIR / "groups" / args.group
    out_dir.mkdir(parents=True, exist_ok=True)
    x_cuda = torch.from_numpy(x).cuda().contiguous()

    result: dict[str, Any] = {
        "group": args.group,
        "backend_kind": backend_kind,
        "artifact": str(artifact.relative_to(ROOT)),
        "artifact_size_bytes": artifact.stat().st_size,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_uuid": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader,nounits"], text=True
        ).strip(),
        "warmup_runs": args.warmup,
        "measured_runs": args.runs,
        "python": platform.python_version(),
        "python_executable": os.sys.executable,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "environment": "ORT groups use .venv-ort-gpu; TRT groups use .venv-trt",
        "timing_method": "wall clock with torch.cuda.synchronize() after every inference",
        "memory_source": "nvidia-smi compute-apps used_gpu_memory for this process",
    }

    rows: list[list[Any]] = []
    for scope in ("e2e_cpu_to_cpu", "device_resident"):
        gpu_resident = scope == "device_resident"
        if backend_kind == "ort":
            backend, load_s = load_ort(artifact, gpu_resident)
            mem_after_load = process_memory_mib()
        else:
            backend, load_s = load_trt(artifact)
            mem_after_load = process_memory_mib()

        output: np.ndarray | None = None
        if backend_kind == "ort":
            for _ in range(args.warmup):
                if gpu_resident:
                    backend.infer(x_cuda)
                else:
                    backend.infer(x)
            torch.cuda.synchronize()
            values: list[float] = []
            for i in range(args.runs):
                t0 = time.perf_counter()
                if gpu_resident:
                    y = backend.infer(x_cuda)
                    torch.cuda.synchronize()
                else:
                    y = np.asarray(backend.infer(x))
                    torch.cuda.synchronize()
                values.append((time.perf_counter() - t0) * 1000.0)
                if i == 0:
                    output = np.asarray(y.detach().cpu().numpy() if hasattr(y, "detach") else y).copy()
                rows.append([args.group, scope, i + 1, round(values[-1], 4), ""])
            backend.close()
        else:
            for _ in range(args.warmup):
                if gpu_resident:
                    backend.infer(x_cuda, return_cpu=False)
                else:
                    backend.infer(x)
            torch.cuda.synchronize()
            values = []
            for i in range(args.runs):
                t0 = time.perf_counter()
                if gpu_resident:
                    y = backend.infer(x_cuda, return_cpu=False)
                    torch.cuda.synchronize()
                else:
                    y = np.asarray(backend.infer(x))
                    torch.cuda.synchronize()
                values.append((time.perf_counter() - t0) * 1000.0)
                if i == 0:
                    output = np.asarray(y.detach().cpu().numpy() if hasattr(y, "detach") else y).copy()
                rows.append([args.group, scope, i + 1, round(values[-1], 4), ""])
            backend = None
            gc.collect()

        mem_after = process_memory_mib()
        result[scope] = {
            "load_time_s": round(load_s, 4),
            "latency": stats(values),
            "process_gpu_memory_mib": {"after_load": mem_after_load, "after_benchmark": mem_after},
        }
        if output is not None:
            np.save(out_dir / f"output_{scope}.npy", output)
            result[scope]["output"] = {
                "shape": list(output.shape),
                "dtype": str(output.dtype),
                "has_nan": bool(np.isnan(output).any()),
                "has_inf": bool(np.isinf(output).any()),
                "min": float(output.min()), "max": float(output.max()), "mean": float(output.mean()),
            }

    with (out_dir / "inference_latency.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "scope", "iteration", "wall_ms", "gpu_event_ms"])
        writer.writerows(rows)
    (out_dir / "benchmark_summary.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
