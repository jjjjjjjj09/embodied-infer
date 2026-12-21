"""Tesla T4 上的 PyTorch/ONNX Runtime GPU 正式基准。

计时口径严格分开：
- e2e_cpu_to_cpu：CPU numpy 输入 → GPU → CPU numpy 输出；
- gpu_compute：CUDA Event 或 ORT profiling 的 kernel/node 时间；
- device_resident：输入/输出均在 GPU，使用 I/O Binding。
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference.onnx.backend import OnnxCudaBackend
from inference.onnx.export import load_policy_for_input
from inference.onnx.wrapper import VisionConnectorOnnxWrapper


MODEL = ROOT / "results/phase3/onnx/exported_models/vision_connector.onnx"
INPUT = ROOT / "results/phase3/onnx/benchmark/input_pixel_values.npy"
CONFIG = ROOT / "configs/phase3_recommended.yaml"
INPUT_SHAPE = (1, 3, 512, 512)
OUTPUT_SHAPE = (1, 64, 960)


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def timing_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"runs": 0}
    mean = statistics.fmean(values)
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


def process_gpu_memory_mib() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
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
        # Cloud Studio 容器内 PID 与 nvidia-smi 主机 PID 不同；
        # 当 GPU 上只有当前基准进程时，使用唯一条目的显存占用。
        if len(entries) == 1:
            return entries[0]
    except Exception:
        return None
    return None


def cuda_allocator_stats() -> dict[str, float]:
    if not torch.cuda.is_available():
        return {}
    return {
        "allocated_mib": round(torch.cuda.memory_allocated() / 1024**2, 2),
        "reserved_mib": round(torch.cuda.memory_reserved() / 1024**2, 2),
        "max_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
        "max_reserved_mib": round(torch.cuda.max_memory_reserved() / 1024**2, 2),
    }


def compare_outputs(name: str, ref: np.ndarray, value: np.ndarray, threshold: float = 1e-3) -> dict[str, Any]:
    diff = np.abs(ref.astype(np.float64) - value.astype(np.float64))
    return {
        "name": name,
        "reference_shape": list(ref.shape),
        "shape": list(value.shape),
        "shape_match": ref.shape == value.shape == OUTPUT_SHAPE,
        "max_abs_error": float(diff.max()) if diff.size else 0.0,
        "mean_abs_error": float(diff.mean()) if diff.size else 0.0,
        "reference_has_nan": bool(np.isnan(ref).any()),
        "reference_has_inf": bool(np.isinf(ref).any()),
        "has_nan": bool(np.isnan(value).any()),
        "has_inf": bool(np.isinf(value).any()),
        "threshold": threshold,
        "passed": bool(ref.shape == value.shape == OUTPUT_SHAPE and diff.max() <= threshold and np.isfinite(value).all()),
    }


def parse_profile(profile_path: Path) -> dict[str, Any]:
    events = json.loads(profile_path.read_text()) if profile_path.is_file() else []
    node_events = [e for e in events if e.get("cat") == "Node"]
    providers: dict[str, int] = {}
    ops: dict[str, int] = {}
    duration_us = 0
    for event in node_events:
        args = event.get("args", {})
        provider = str(args.get("provider", "<unknown>"))
        op = str(args.get("op_name", "<unknown>"))
        providers[provider] = providers.get(provider, 0) + 1
        ops[op] = ops.get(op, 0) + 1
        duration_us += int(event.get("dur", 0))
    return {
        "profile_file": str(profile_path.relative_to(ROOT)),
        "node_event_count": len(node_events),
        "provider_distribution": providers,
        "op_distribution": dict(sorted(ops.items(), key=lambda kv: kv[1], reverse=True)),
        "node_time_total_ms": round(duration_us / 1000.0, 4),
        "all_nodes_cuda": bool(node_events and set(providers) == {"CUDAExecutionProvider"}),
    }


def run_profile(name: str, x_np: np.ndarray, out_dir: Path, gpu_resident: bool) -> dict[str, Any]:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.enable_profiling = True
    options.profile_file_prefix = str(out_dir / f"profile_{name}")
    session = ort.InferenceSession(str(MODEL), sess_options=options, providers=["CUDAExecutionProvider"])
    providers = session.get_providers()
    if gpu_resident:
        x_gpu = torch.from_numpy(x_np).cuda()
        y_gpu = torch.empty(OUTPUT_SHAPE, dtype=torch.float32, device="cuda")
        binding = session.io_binding()
        binding.bind_input("pixel_values", "cuda", 0, np.float32, INPUT_SHAPE, x_gpu.data_ptr())
        binding.bind_output("visual_tokens", "cuda", 0, np.float32, OUTPUT_SHAPE, y_gpu.data_ptr())
        session.run_with_iobinding(binding)
        torch.cuda.synchronize()
    else:
        session.run(["visual_tokens"], {"pixel_values": x_np})
        torch.cuda.synchronize()
    raw = Path(session.end_profiling())
    final = out_dir / f"profile_{name}.json"
    if raw != final:
        final.write_bytes(raw.read_bytes())
    result = parse_profile(final)
    result.update({"name": name, "session_providers": providers, "gpu_resident": gpu_resident})
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    args = parser.parse_args()

    out_dir = ROOT / "results/phase3/onnx/gpu_benchmark/Tesla_T4_Day7"
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    if not MODEL.is_file() or not INPUT.is_file():
        raise FileNotFoundError("model or input file missing")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; abort")
    gpu_name = torch.cuda.get_device_name(0)
    if "T4" not in gpu_name:
        raise RuntimeError(f"Expected Tesla T4, got {gpu_name}; abort")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("CUDAExecutionProvider unavailable; abort")

    x_np = np.load(INPUT)
    if x_np.shape != INPUT_SHAPE or x_np.dtype != np.float32:
        raise ValueError(f"Unexpected input {x_np.shape} {x_np.dtype}")
    x_np = np.ascontiguousarray(x_np)

    env = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "gpu": gpu_name,
        "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "driver_cuda_version": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader,nounits"], text=True
        ).strip(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "onnxruntime": ort.__version__,
        "onnxruntime_file": ort.__file__,
        "onnxruntime_providers": ort.get_available_providers(),
        "CUDAExecutionProvider": "CUDAExecutionProvider" in ort.get_available_providers(),
        "model": str(MODEL.relative_to(ROOT)),
        "input": str(INPUT.relative_to(ROOT)),
        "input_shape": list(INPUT_SHAPE),
        "output_shape": list(OUTPUT_SHAPE),
        "precision": "float32",
        "environment_note": ".venv-ort-gpu 提供 ORT GPU；进程级 PYTHONPATH 复用 .venv-vla 的 LeRobot/Transformers 以加载 Day3 同一 FP32 wrapper 路径。",
    }
    (out_dir / "environment_snapshot.json").write_text(json.dumps(env, indent=2))

    rows: list[list[Any]] = []
    summary: dict[str, Any] = {
        "gpu": gpu_name,
        "warmup_runs_requested": args.warmup,
        "measured_runs_requested": args.runs,
        "timing_scopes": {
            "e2e_cpu_to_cpu": "CPU numpy 输入 → GPU 计算 → CPU numpy 输出；B0/B1/B2A 可公平比较。",
            "gpu_compute": "B0 使用 CUDA Event；ORT 使用 profiling node time；不可与端到端口径混用。",
            "device_resident": "输入/输出均在 GPU，仅 B2B；不等同于 CPU→GPU→CPU 端到端。",
        },
        "backends": {},
    }

    # ---------------- B0: PyTorch GPU FP32 ----------------
    print("Loading B0 FP32 wrapper via Day3 path...", flush=True)
    t0 = time.perf_counter()
    policy, _, source_model = load_policy_for_input(CONFIG)
    policy_load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    wrapper = VisionConnectorOnnxWrapper.from_policy(policy, device="cuda", dtype=torch.float32)
    wrapper_load_s = time.perf_counter() - t0
    del policy
    gc.collect()
    b0_load_s = policy_load_s + wrapper_load_s
    mem_b0_after_load = process_gpu_memory_mib()
    alloc_b0_after_load = cuda_allocator_stats()
    host_x = torch.from_numpy(x_np)

    b0_e2e: list[float] = []
    b0_compute: list[float] = []
    b0_output: np.ndarray | None = None
    with torch.inference_mode():
        for _ in range(args.warmup):
            dev_x = host_x.cuda(non_blocking=True)
            wrapper(dev_x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for i in range(args.runs):
            e2e_start = time.perf_counter()
            dev_x = host_x.cuda(non_blocking=True)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            y = wrapper(dev_x)
            end_event.record()
            end_event.synchronize()
            b0_compute.append(start_event.elapsed_time(end_event))
            y_cpu = y.detach().cpu().numpy().copy()
            b0_e2e.append((time.perf_counter() - e2e_start) * 1000.0)
            if i == 0:
                b0_output = y_cpu
            rows.append(["B0_pytorch_gpu_fp32", "e2e_cpu_to_cpu", i + 1, round(b0_e2e[-1], 4), round(b0_compute[-1], 4), "", "measured"])
    if b0_output is None:
        raise RuntimeError("B0 produced no output")
    b0_mem_after = process_gpu_memory_mib()
    b0_alloc_after = cuda_allocator_stats()
    summary["backends"]["B0_pytorch_gpu_fp32"] = {
        "description": "Day3 wrapper FP32 copy on CUDA",
        "source_model": str(Path(source_model).relative_to(ROOT)),
        "model_load_s": round(b0_load_s, 4),
        "policy_load_s": round(policy_load_s, 4),
        "wrapper_conversion_s": round(wrapper_load_s, 4),
        "warmup_runs": args.warmup,
        "e2e_cpu_to_cpu": timing_stats(b0_e2e),
        "gpu_compute_cuda_event": timing_stats(b0_compute),
        "process_gpu_memory_mib": {"after_load": mem_b0_after_load, "after_benchmark": b0_mem_after},
        "torch_allocator": {"after_load": alloc_b0_after_load, "after_benchmark": b0_alloc_after},
        "output_shape": list(b0_output.shape),
    }
    del wrapper, host_x, dev_x, y, y_cpu
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- B1: ordinary ORT CUDA ----------------
    print("Loading B1 ONNX Runtime CUDA session...", flush=True)
    t0 = time.perf_counter()
    b1 = OnnxCudaBackend(MODEL, input_shape=INPUT_SHAPE, output_shape=OUTPUT_SHAPE, use_iobinding=False).load()
    b1_load_s = time.perf_counter() - t0
    b1_session_providers = b1.session.get_providers() if b1.session else []
    mem_b1_after_load = process_gpu_memory_mib()
    torch.cuda.reset_peak_memory_stats()
    b1_e2e: list[float] = []
    b1_output: np.ndarray | None = None
    for _ in range(args.warmup):
        b1.infer(x_np)
    torch.cuda.synchronize()
    for i in range(args.runs):
        t0 = time.perf_counter()
        y = np.asarray(b1.infer(x_np))
        torch.cuda.synchronize()
        b1_e2e.append((time.perf_counter() - t0) * 1000.0)
        if i == 0:
            b1_output = y.copy()
        rows.append(["B1_ort_gpu_fp32", "e2e_cpu_to_cpu", i + 1, round(b1_e2e[-1], 4), "", "", "measured"])
    if b1_output is None:
        raise RuntimeError("B1 produced no output")
    mem_b1_after = process_gpu_memory_mib()
    summary["backends"]["B1_ort_gpu_fp32"] = {
        "description": "ordinary CUDAExecutionProvider session",
        "model_load_s": round(b1_load_s, 4),
        "session_load_s": b1.get_stats().get("load_time_s"),
        "session_providers": b1_session_providers,
        "warmup_runs": args.warmup,
        "e2e_cpu_to_cpu": timing_stats(b1_e2e),
        "process_gpu_memory_mib": {"after_load": mem_b1_after_load, "after_benchmark": mem_b1_after},
        "torch_allocator": cuda_allocator_stats(),
        "output_shape": list(b1_output.shape),
    }
    b1.close()
    del b1, y
    gc.collect()

    # ---------------- B2A: CPU input/output I/O Binding ----------------
    print("Loading B2A CPU I/O Binding...", flush=True)
    t0 = time.perf_counter()
    b2a = OnnxCudaBackend(
        MODEL, input_shape=INPUT_SHAPE, output_shape=OUTPUT_SHAPE,
        use_iobinding=True, iobinding_mode="cpu",
    ).load()
    b2a_load_s = time.perf_counter() - t0
    mem_b2a_after_load = process_gpu_memory_mib()
    torch.cuda.reset_peak_memory_stats()
    b2a_e2e: list[float] = []
    b2a_output: np.ndarray | None = None
    for _ in range(args.warmup):
        b2a.infer(x_np)
    torch.cuda.synchronize()
    for i in range(args.runs):
        t0 = time.perf_counter()
        y = np.asarray(b2a.infer(x_np))
        torch.cuda.synchronize()
        b2a_e2e.append((time.perf_counter() - t0) * 1000.0)
        if i == 0:
            b2a_output = y.copy()
        rows.append(["B2a_ort_gpu_iobinding_cpu_io", "e2e_cpu_to_cpu", i + 1, round(b2a_e2e[-1], 4), "", "", "measured"])
    if b2a_output is None:
        raise RuntimeError("B2A produced no output")
    mem_b2a_after = process_gpu_memory_mib()
    summary["backends"]["B2a_ort_gpu_iobinding_cpu_io"] = {
        "description": "CPU input/output buffers bound; binding rebuilt per call after input copy",
        "model_load_s": round(b2a_load_s, 4),
        "session_load_s": b2a.get_stats().get("load_time_s"),
        "warmup_runs": args.warmup,
        "e2e_cpu_to_cpu": timing_stats(b2a_e2e),
        "process_gpu_memory_mib": {"after_load": mem_b2a_after_load, "after_benchmark": mem_b2a_after},
        "torch_allocator": cuda_allocator_stats(),
        "output_shape": list(b2a_output.shape),
    }
    b2a.close()
    del b2a, y
    gc.collect()

    # ---------------- B2B: GPU resident I/O Binding ----------------
    print("Loading B2B GPU resident I/O Binding...", flush=True)
    t0 = time.perf_counter()
    b2b = OnnxCudaBackend(
        MODEL, input_shape=INPUT_SHAPE, output_shape=OUTPUT_SHAPE,
        use_iobinding=True, iobinding_mode="gpu_resident",
    ).load()
    b2b_load_s = time.perf_counter() - t0
    mem_b2b_after_load = process_gpu_memory_mib()
    torch.cuda.reset_peak_memory_stats()
    x_cuda = torch.from_numpy(x_np).cuda()
    b2b_resident: list[float] = []
    b2b_output: np.ndarray | None = None
    for _ in range(args.warmup):
        b2b.infer(x_cuda)
    torch.cuda.synchronize()
    for i in range(args.runs):
        t0 = time.perf_counter()
        y = b2b.infer(x_cuda)
        torch.cuda.synchronize()
        b2b_resident.append((time.perf_counter() - t0) * 1000.0)
        if i == 0:
            b2b_output = y.detach().cpu().numpy().copy()
        rows.append(["B2b_ort_gpu_iobinding_gpu_resident", "device_resident", i + 1, "", "", round(b2b_resident[-1], 4), "measured"])
    if b2b_output is None:
        raise RuntimeError("B2B produced no output")
    mem_b2b_after = process_gpu_memory_mib()
    summary["backends"]["B2b_ort_gpu_iobinding_gpu_resident"] = {
        "description": "GPU input/output pointers bound once; includes GPU→GPU copy into bound buffer",
        "model_load_s": round(b2b_load_s, 4),
        "session_load_s": b2b.get_stats().get("load_time_s"),
        "warmup_runs": args.warmup,
        "device_resident": timing_stats(b2b_resident),
        "process_gpu_memory_mib": {"after_load": mem_b2b_after_load, "after_benchmark": mem_b2b_after},
        "torch_allocator": cuda_allocator_stats(),
        "output_shape": list(b2b_output.shape),
    }
    b2b.close()
    del b2b, y, x_cuda
    gc.collect()

    # ---------------- Profiling ----------------
    print("Running provider profiling...", flush=True)
    profiles = [
        run_profile("b1_standard", x_np, out_dir, gpu_resident=False),
        run_profile("b2a_cpu_binding", x_np, out_dir, gpu_resident=False),
        run_profile("b2b_gpu_binding", x_np, out_dir, gpu_resident=True),
    ]
    (out_dir / "provider_profile.json").write_text(json.dumps(profiles, indent=2))
    for item in profiles:
        summary["backends"].setdefault(
            {"b1_standard": "B1_ort_gpu_fp32", "b2a_cpu_binding": "B2a_ort_gpu_iobinding_cpu_io",
             "b2b_gpu_binding": "B2b_ort_gpu_iobinding_gpu_resident"}[item["name"]], {}
        )["profiling"] = item

    # ---------------- Numerical validation ----------------
    comparisons = [
        compare_outputs("B1_vs_B0", b0_output, b1_output),
        compare_outputs("B2a_vs_B0", b0_output, b2a_output),
        compare_outputs("B2b_vs_B0", b0_output, b2b_output),
    ]
    (out_dir / "numerical_validation.json").write_text(json.dumps({
        "reference": "B0_pytorch_gpu_fp32",
        "threshold": 1e-3,
        "comparisons": comparisons,
    }, indent=2))

    # ---------------- Comparisons ----------------
    b0_mean = summary["backends"]["B0_pytorch_gpu_fp32"]["e2e_cpu_to_cpu"]["mean_ms"]
    b1_mean = summary["backends"]["B1_ort_gpu_fp32"]["e2e_cpu_to_cpu"]["mean_ms"]
    b2a_mean = summary["backends"]["B2a_ort_gpu_iobinding_cpu_io"]["e2e_cpu_to_cpu"]["mean_ms"]
    b2b_mean = summary["backends"]["B2b_ort_gpu_iobinding_gpu_resident"]["device_resident"]["mean_ms"]
    summary["comparisons"] = {
        "ort_vs_pytorch_e2e_speedup": round(b0_mean / b1_mean, 4),
        "ort_vs_pytorch_e2e_latency_change_percent": round((b1_mean / b0_mean - 1.0) * 100.0, 2),
        "iobinding_cpu_vs_ort_e2e_speedup": round(b1_mean / b2a_mean, 4),
        "iobinding_cpu_vs_ort_e2e_latency_change_percent": round((b2a_mean / b1_mean - 1.0) * 100.0, 2),
        "b2b_device_resident_mean_ms": b2b_mean,
        "note": "B2B 是设备驻留口径，不能与 CPU→GPU→CPU 的 B0/B1/B2A 直接计算加速比。",
    }
    summary["numerical_validation_passed"] = all(c["passed"] for c in comparisons)
    summary["provider_profile_passed"] = all(p["all_nodes_cuda"] for p in profiles)

    with (out_dir / "gpu_benchmark.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["backend", "scope", "iteration", "e2e_cpu_to_cpu_ms", "gpu_compute_cuda_event_ms", "device_resident_ms", "phase"])
        writer.writerows(rows)

    (out_dir / "gpu_benchmark_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["comparisons"], indent=2))
    print(json.dumps({"numerical": comparisons, "providers": [p["all_nodes_cuda"] for p in profiles]}, indent=2))


if __name__ == "__main__":
    main()
