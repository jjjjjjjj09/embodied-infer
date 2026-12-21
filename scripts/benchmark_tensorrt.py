"""TensorRT Engine 小规模初步性能基准。"""
from __future__ import annotations

import csv
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from inference.tensorrt.runtime import TensorRTEngineRunner


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results/phase4/tensorrt_initial/Tesla_V100_SXM2_32GB_run01"
ENGINE = RESULT_DIR / "engines/vision_connector.engine"
INPUT = ROOT / "results/phase3/onnx/benchmark/input_pixel_values.npy"
REFERENCE = RESULT_DIR / "outputs/onnxruntime_fp16_reference.npy"
THRESHOLD = {
    "max_abs_error": 0.12,
    "mean_abs_error": 0.01,
    "cosine_similarity": 0.9999,
    "basis": "沿用 Day8 FP16 ONNX 实测误差量级；仅用于视觉前端初筛，不代表完整 VLA 任务容差。",
}


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"runs": 0}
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


def compare(name: str, ref: np.ndarray, out: np.ndarray) -> dict[str, Any]:
    diff = np.abs(ref.astype(np.float64) - out.astype(np.float64))
    denom = np.linalg.norm(ref) * np.linalg.norm(out)
    result = {
        "name": name,
        "reference_shape": list(ref.shape),
        "output_shape": list(out.shape),
        "shape_match": ref.shape == out.shape == (1, 64, 960),
        "max_abs_error": float(diff.max()),
        "mean_abs_error": float(diff.mean()),
        "cosine_similarity": float(np.dot(ref.ravel(), out.ravel()) / denom) if denom else 0.0,
        "reference_has_nan": bool(np.isnan(ref).any()),
        "reference_has_inf": bool(np.isinf(ref).any()),
        "has_nan": bool(np.isnan(out).any()),
        "has_inf": bool(np.isinf(out).any()),
        "threshold": THRESHOLD,
    }
    result["passed"] = bool(
        result["shape_match"]
        and result["max_abs_error"] <= THRESHOLD["max_abs_error"]
        and result["mean_abs_error"] <= THRESHOLD["mean_abs_error"]
        and result["cosine_similarity"] >= THRESHOLD["cosine_similarity"]
        and not result["has_nan"] and not result["has_inf"]
    )
    return result


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()

    x = np.ascontiguousarray(np.load(INPUT))
    if x.shape != (1, 3, 512, 512) or x.dtype != np.float32:
        raise ValueError(f"unexpected input: {x.shape} {x.dtype}")
    ref = np.load(REFERENCE)

    t0 = time.perf_counter()
    runner = TensorRTEngineRunner(ENGINE)
    load_s = time.perf_counter() - t0
    info = runner.info()
    mem_after_load = process_memory_mib()

    t0 = time.perf_counter()
    first = np.asarray(runner.infer(x))
    first_s = time.perf_counter() - t0
    np.save(RESULT_DIR / "outputs/tensorrt_final_output.npy", first)
    numerical = compare("TensorRT_final_vs_ONNXRuntime_FP16", ref, first)

    x_cuda = torch.from_numpy(x).cuda().contiguous()
    e2e_wall: list[float] = []
    e2e_gpu: list[float] = []
    resident_wall: list[float] = []
    resident_gpu: list[float] = []
    stream = runner._stream

    for _ in range(args.warmup):
        runner.infer(x)
        runner.infer(x_cuda, return_cpu=False)
    torch.cuda.synchronize()

    for i in range(args.runs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        start.record(stream)
        runner.infer(x, stream=stream)
        end.record(stream)
        end.synchronize()
        e2e_wall.append((time.perf_counter() - t0) * 1000.0)
        e2e_gpu.append(start.elapsed_time(end))

    for i in range(args.runs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        start.record(stream)
        runner.infer(x_cuda, return_cpu=False, stream=stream)
        end.record(stream)
        end.synchronize()
        resident_wall.append((time.perf_counter() - t0) * 1000.0)
        resident_gpu.append(start.elapsed_time(end))

    mem_after = process_memory_mib()
    rows: list[list[Any]] = []
    for i in range(args.runs):
        rows.append(["E2E_CPU_to_GPU_to_CPU", i + 1, round(e2e_wall[i], 4), round(e2e_gpu[i], 4), "", "measured"])
        rows.append(["GPU_resident", i + 1, "", "", round(resident_wall[i], 4), round(resident_gpu[i], 4), "measured"])
    with (RESULT_DIR / "inference_latency.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scope", "iteration", "e2e_wall_ms", "e2e_gpu_event_ms", "resident_wall_ms", "resident_gpu_event_ms", "phase"])
        writer.writerows(rows)

    summary = {
        "engine": str(ENGINE.relative_to(ROOT)),
        "engine_info": info,
        "load_time_s": round(load_s, 4),
        "first_inference_s": round(first_s, 4),
        "warmup_runs": args.warmup,
        "measured_runs": args.runs,
        "e2e_cpu_to_cpu": {
            "wall": stats(e2e_wall),
            "gpu_event": stats(e2e_gpu),
        },
        "device_resident": {
            "wall": stats(resident_wall),
            "gpu_event": stats(resident_gpu),
        },
        "process_gpu_memory_mib": {
            "after_load": mem_after_load,
            "after_benchmark": mem_after,
        },
        "output_stats": {
            "min": float(first.min()), "max": float(first.max()),
            "mean": float(first.mean()), "std": float(first.std()),
            "has_nan": bool(np.isnan(first).any()), "has_inf": bool(np.isinf(first).any()),
        },
        "numerical_validation": numerical,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "python_executable": os.sys.executable,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
    }
    (RESULT_DIR / "inference_summary.json").write_text(json.dumps(summary, indent=2))
    (RESULT_DIR / "numerical_validation.json").write_text(json.dumps(numerical, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
