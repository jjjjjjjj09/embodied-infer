"""汇总 C++ TensorRT 部署的数值验证、性能对比与图表。"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01"
THRESHOLD = {
    "max_abs_error": 0.001,
    "mean_abs_error": 0.0001,
    "cosine_similarity": 0.999999,
    "basis": "Phase4 Day2 pre-declared strict FP32 tolerance",
}


def compare(ref: np.ndarray, out: np.ndarray) -> dict[str, Any]:
    if ref.shape != out.shape:
        raise ValueError(f"shape mismatch: {ref.shape} vs {out.shape}")
    diff = np.abs(ref.astype(np.float64) - out.astype(np.float64))
    denom = float(np.linalg.norm(ref) * np.linalg.norm(out))
    cosine = float(np.dot(ref.ravel(), out.ravel()) / denom) if denom else 0.0
    result = {
        "reference": "python_reference.npy",
        "candidate": "cpp_output.bin",
        "shape": list(out.shape),
        "dtype": str(out.dtype),
        "max_abs_error": float(diff.max()),
        "mean_abs_error": float(diff.mean()),
        "cosine_similarity": cosine,
        "has_nan": bool(np.isnan(out).any()),
        "has_inf": bool(np.isinf(out).any()),
        "threshold": THRESHOLD,
    }
    result["passed"] = bool(
        result["shape"] == [1, 64, 960]
        and result["max_abs_error"] <= THRESHOLD["max_abs_error"]
        and result["mean_abs_error"] <= THRESHOLD["mean_abs_error"]
        and result["cosine_similarity"] >= THRESHOLD["cosine_similarity"]
        and not result["has_nan"] and not result["has_inf"]
    )
    return result


def main() -> None:
    ref = np.load(R / "python_reference.npy")
    cpp = np.fromfile(R / "cpp_output.bin", dtype=np.float32).reshape(1, 64, 960)
    numerical = compare(ref, cpp)
    (R / "numerical_validation.json").write_text(json.dumps(numerical, indent=2))

    cpp_summary = json.loads((R / "cpp_output.bin.summary.json").read_text())
    py_summary = json.loads((R / "python_benchmark_summary.json").read_text())
    monitor = json.loads((R / "memory_monitor.json").read_text())

    scopes = ["e2e_cpu_to_cpu", "device_resident"]
    comparison = []
    for scope in scopes:
        cs = cpp_summary[scope]["latency"]
        ps = py_summary[scope]["latency"]
        comparison.append({
            "scope": scope,
            "python_mean_ms": ps["mean_ms"],
            "cpp_mean_ms": cs["mean_ms"],
            "python_p50_ms": ps["p50_ms"],
            "cpp_p50_ms": cs["p50_ms"],
            "python_p95_ms": ps["p95_ms"],
            "cpp_p95_ms": cs["p95_ms"],
            "python_p99_ms": ps["p99_ms"],
            "cpp_p99_ms": cs["p99_ms"],
            "python_throughput": ps["throughput_samples_per_s"],
            "cpp_throughput": cs["throughput_samples_per_s"],
            "python_over_cpp_mean_speedup": round(ps["mean_ms"] / cs["mean_ms"], 4),
        })
    with (R / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(comparison[0].keys()))
        writer.writeheader()
        writer.writerows(comparison)

    combined = {
        "gpu": "Tesla V100-SXM2-32GB",
        "engine": cpp_summary["engine"],
        "input": cpp_summary["input"],
        "same_engine": True,
        "same_input": True,
        "warmup_runs": 10,
        "measured_runs": 50,
        "numerical_validation": numerical,
        "B0_python_tensorrt_fp32": py_summary,
        "B1_cpp_tensorrt_fp32": cpp_summary,
        "comparison": comparison,
        "gpu_memory_monitor": monitor,
        "memory_note": "Per-process nvidia-smi query was unavailable in this container; device memory delta is reported separately and must not be interpreted as an exact single-process allocation.",
        "conclusion": "C++ and Python invoke the same TensorRT engine/runtime; the value of this experiment is to demonstrate an independent C++ deployment path, not to claim a C++-specific CUDA kernel speedup.",
    }
    (R / "benchmark_summary.json").write_text(json.dumps(combined, indent=2))

    labels = ["Python C++", "C++"]
    means = [comparison[0]["python_mean_ms"], comparison[0]["cpp_mean_ms"]]
    means_res = [comparison[1]["python_mean_ms"], comparison[1]["cpp_mean_ms"]]
    fig, ax = plt.subplots(figsize=(8, 5), dpi=160)
    x = np.arange(2)
    ax.bar(x, means, 0.35, label="CPU→GPU→CPU")
    ax.bar(x + 0.35, means_res, 0.35, label="GPU resident")
    ax.set_xticks(x + 0.17, labels)
    ax.set_ylabel("Mean latency (ms)")
    ax.set_title("Python vs C++ TensorRT FP32")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(R / "plots/01_latency_python_vs_cpp.png")
    plt.close(fig)

    percentiles = ["p50_ms", "p95_ms", "p99_ms"]
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    x = np.arange(3)
    py_vals = [comparison[0][f"python_{p}"] for p in percentiles]
    cpp_vals = [comparison[0][f"cpp_{p}"] for p in percentiles]
    ax.bar(x, py_vals, 0.35, label="Python")
    ax.bar(x + 0.35, cpp_vals, 0.35, label="C++")
    ax.set_xticks(x + 0.17, ["P50", "P95", "P99"])
    ax.set_ylabel("E2E latency (ms)")
    ax.set_title("E2E latency percentiles")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(R / "plots/02_percentiles_python_vs_cpp.png")
    plt.close(fig)

    print(json.dumps(numerical, indent=2))
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
