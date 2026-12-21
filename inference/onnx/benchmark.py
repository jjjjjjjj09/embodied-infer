"""ONNX Runtime CPU 与 FP32 PyTorch wrapper 的延迟基准。"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import resource
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference.onnx.export import load_policy_for_input
from inference.onnx.wrapper import VisionConnectorOnnxWrapper


BACKENDS = ("pytorch_cpu_fp32", "onnxruntime_cpu")


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1024**2


def peak_rss_mb() -> float:
    # Linux ru_maxrss 单位为 KB。
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summary_stats(latencies_ms: list[float]) -> dict[str, float]:
    mean_ms = statistics.fmean(latencies_ms)
    return {
        "runs": len(latencies_ms),
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(percentile(latencies_ms, 50), 4),
        "p95_ms": round(percentile(latencies_ms, 95), 4),
        "min_ms": round(min(latencies_ms), 4),
        "max_ms": round(max(latencies_ms), 4),
        "throughput_samples_per_s": round(1000.0 / mean_ms, 4),
        "total_inference_s": round(sum(latencies_ms) / 1000.0, 4),
    }


def save_plot(out_path: Path, stats: dict[str, dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(BACKENDS)
    labels = ["PyTorch CPU\nFP32 wrapper", "ONNX Runtime\nCPUExecutionProvider"]
    means = [stats[n]["mean_ms"] for n in names]
    p50s = [stats[n]["p50_ms"] for n in names]
    p95s = [stats[n]["p95_ms"] for n in names]
    throughput = [stats[n]["throughput_samples_per_s"] for n in names]

    x = np.arange(len(names))
    width = 0.27
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=160)
    axes[0].bar(x - width, means, width, label="mean", color="#4C78A8")
    axes[0].bar(x, p50s, width, label="p50", color="#F58518")
    axes[0].bar(x + width, p95s, width, label="p95", color="#54A24B")
    axes[0].set_ylabel("Latency (ms)")
    axes[0].set_title("CPU inference latency (lower is better)")
    axes[0].set_xticks(x, labels)
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, throughput, width=0.5, color=["#72B7B2", "#E45756"])
    axes[1].set_ylabel("Samples / s")
    axes[1].set_title("CPU throughput (higher is better)")
    axes[1].set_xticks(x, labels)
    axes[1].grid(axis="y", alpha=0.3)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()

    import onnxruntime as ort

    out_dir = ROOT / "results/phase3/onnx/benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = ROOT / "results/phase3/onnx/exported_models/vision_connector.onnx"
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    cpu_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    threads = max(1, cpu_count)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    env: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "onnxruntime": ort.__version__,
        "onnxruntime_providers": ort.get_available_providers(),
        "cpu_count_affinity": cpu_count,
        "pytorch_intraop_threads": torch.get_num_threads(),
        "pytorch_interop_threads": torch.get_num_interop_threads(),
        "onnxruntime_intraop_threads": threads,
        "onnxruntime_interop_threads": 1,
        "precision": "float32",
        "provider": "CPUExecutionProvider",
        "memory_metric": "process RSS and peak RSS from psutil/resource",
    }
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
    (out_dir / "environment_snapshot.json").write_text(json.dumps(env, indent=2))

    print("Loading policy and generating real input...", flush=True)
    t0 = time.perf_counter()
    policy, pixel_values, model_path_src = load_policy_for_input(ROOT / "configs/phase3_recommended.yaml")
    policy_load_s = time.perf_counter() - t0
    if tuple(pixel_values.shape) != (1, 3, 512, 512):
        raise ValueError(f"Unexpected input shape: {tuple(pixel_values.shape)}")
    if pixel_values.dtype != torch.float32:
        raise ValueError(f"Unexpected input dtype: {pixel_values.dtype}")

    numpy_input = pixel_values.detach().cpu().numpy().copy()
    np.save(out_dir / "input_pixel_values.npy", numpy_input)
    baseline_rss = rss_mb()

    print(f"Creating FP32 PyTorch wrapper (policy load {policy_load_s:.3f}s)...", flush=True)
    t0 = time.perf_counter()
    wrapper = VisionConnectorOnnxWrapper.from_policy(policy, device="cpu", dtype=torch.float32)
    wrapper_load_s = time.perf_counter() - t0
    pytorch_rss_after = rss_mb()

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    print("Creating ONNX Runtime CPU session...", flush=True)
    t0 = time.perf_counter()
    session = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
    ort_load_s = time.perf_counter() - t0
    ort_rss_after = rss_mb()

    # 同一真实输入、同一 FP32 精度下的输出一致性检查。
    with torch.no_grad():
        pt_out = wrapper(pixel_values).cpu().numpy()
    ort_out = session.run(["visual_tokens"], {"pixel_values": numpy_input})[0]
    ort_out = np.asarray(ort_out)
    diff = np.abs(pt_out.astype(np.float64) - ort_out.astype(np.float64))
    consistency = {
        "pytorch_shape": list(pt_out.shape),
        "onnxruntime_shape": list(ort_out.shape),
        "shape_match": pt_out.shape == ort_out.shape == (1, 64, 960),
        "max_abs_error": float(diff.max()) if diff.size else 0.0,
        "mean_abs_error": float(diff.mean()) if diff.size else 0.0,
        "pytorch_has_nan": bool(np.isnan(pt_out).any()),
        "pytorch_has_inf": bool(np.isinf(pt_out).any()),
        "onnxruntime_has_nan": bool(np.isnan(ort_out).any()),
        "onnxruntime_has_inf": bool(np.isinf(ort_out).any()),
        "max_abs_error_threshold": 1e-3,
    }
    consistency["passed"] = bool(
        consistency["shape_match"]
        and consistency["max_abs_error"] <= consistency["max_abs_error_threshold"]
        and not any(consistency[k] for k in (
            "pytorch_has_nan", "pytorch_has_inf", "onnxruntime_has_nan", "onnxruntime_has_inf"
        ))
    )
    print(json.dumps(consistency, indent=2), flush=True)
    if not consistency["passed"]:
        raise RuntimeError("Backend output consistency check failed; benchmark aborted.")

    timings: dict[str, dict[str, list[float]]] = {name: {"warmup": [], "measured": []} for name in BACKENDS}

    def measure(name: str, fn) -> None:
        for i in range(args.warmup):
            t0 = time.perf_counter()
            fn()
            timings[name]["warmup"].append((time.perf_counter() - t0) * 1000.0)
        for i in range(args.runs):
            t0 = time.perf_counter()
            fn()
            timings[name]["measured"].append((time.perf_counter() - t0) * 1000.0)
            if (i + 1) % 5 == 0:
                print(f"{name}: {i + 1}/{args.runs}", flush=True)

    print("Benchmarking PyTorch CPU wrapper...", flush=True)
    with torch.no_grad():
        measure("pytorch_cpu_fp32", lambda: wrapper(pixel_values))

    print("Benchmarking ONNX Runtime CPU...", flush=True)
    ort_inputs = {"pixel_values": numpy_input}
    measure("onnxruntime_cpu", lambda: session.run(["visual_tokens"], ort_inputs))

    rows: list[list[Any]] = []
    stats: dict[str, dict[str, Any]] = {}
    for name in BACKENDS:
        stats[name] = summary_stats(timings[name]["measured"])
        stats[name]["warmup_runs"] = len(timings[name]["warmup"])
        stats[name]["warmup_mean_ms"] = round(statistics.fmean(timings[name]["warmup"]), 4)
        stats[name]["model_load_s"] = round(
            policy_load_s + wrapper_load_s if name == "pytorch_cpu_fp32" else ort_load_s, 4
        )
        stats[name]["rss_before_load_mb"] = round(baseline_rss, 2)
        stats[name]["rss_after_load_mb"] = round(
            pytorch_rss_after if name == "pytorch_cpu_fp32" else ort_rss_after, 2
        )
        stats[name]["rss_delta_mb"] = round(
            stats[name]["rss_after_load_mb"] - stats[name]["rss_before_load_mb"], 2
        )
        for phase in ("warmup", "measured"):
            for i, ms in enumerate(timings[name][phase], start=1):
                rows.append([name, phase, i, round(ms, 4)])

    with (out_dir / "cpu_benchmark.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["backend", "phase", "iteration", "latency_ms"])
        writer.writerows(rows)

    pt = stats["pytorch_cpu_fp32"]
    ort_s = stats["onnxruntime_cpu"]
    speedup = pt["mean_ms"] / ort_s["mean_ms"]
    summary = {
        "task": "SmolVLA vision_model + connector, FP32, CPU only",
        "input": {
            "name": "pixel_values",
            "shape": [1, 3, 512, 512],
            "dtype": "float32",
            "source": "phase3 reference observation via LeRobot preprocessor and prepare_images",
            "saved_copy": "results/phase3/onnx/benchmark/input_pixel_values.npy",
        },
        "output_shape": [1, 64, 960],
        "warmup_runs": args.warmup,
        "measured_runs": args.runs,
        "consistency_check": consistency,
        "backends": stats,
        "comparison": {
            "ort_vs_pytorch_mean_latency_ratio": round(speedup, 4),
            "ort_speedup_vs_pytorch": round(speedup, 4),
            "ort_latency_change_percent": round((ort_s["mean_ms"] / pt["mean_ms"] - 1.0) * 100.0, 2),
            "pytorch_policy_load_s": round(policy_load_s, 4),
            "pytorch_wrapper_construction_s": round(wrapper_load_s, 4),
            "ort_session_load_s": round(ort_load_s, 4),
            "source_model": str(Path(model_path_src).relative_to(ROOT)),
            "onnx_model": str(model_path.relative_to(ROOT)),
            "process_peak_rss_mb": round(peak_rss_mb(), 2),
            "note": "PyTorch model_load_s includes policy loading from pretrained weights plus wrapper construction; ORT model_load_s is InferenceSession construction.",
        },
        "limits": [
            "CPUExecutionProvider only; no CUDAExecutionProvider",
            "No GPU latency or GPU acceleration claimed",
            "No TensorRT installed or benchmarked",
            "No LIBERO closed-loop evaluation",
            "No PyTorchBackend modification",
        ],
    }
    (out_dir / "cpu_benchmark_summary.json").write_text(json.dumps(summary, indent=2))
    save_plot(out_dir / "comparison.png", stats)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
