"""Day8：Tesla T4 上 ONNX Runtime FP16 与 PyTorch FP16 基准。

严格口径：
- B1 复用 Day7 ORT GPU FP32 结果，不重跑；
- B3 ORT GPU FP16，CPU numpy 输入 → GPU → CPU numpy 输出；
- B4 ORT GPU FP16 + GPU 常驻 I/O Binding；
- B5 PyTorch GPU FP16（可选对照），同样记录 CPU→GPU→CPU。

数值参考 B0 使用 Day3 同一 wrapper 路径实时复现，避免依赖未保存的 Day7 输出数组。
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference.onnx.backend import OnnxCudaBackend
from inference.onnx.export import load_policy_for_input
from inference.onnx.wrapper import VisionConnectorOnnxWrapper


DAY7_DIR = ROOT / "results/phase3/onnx/gpu_benchmark/Tesla_T4_Day7"
FP32_MODEL = ROOT / "results/phase3/onnx/exported_models/vision_connector.onnx"
FP16_MODEL = ROOT / "results/phase3/onnx/fp16/vision_connector_fp16_v5.onnx"
INPUT = ROOT / "results/phase3/onnx/benchmark/input_pixel_values.npy"
CONFIG = ROOT / "configs/phase3_recommended.yaml"
OUT_DIR = ROOT / "results/phase3/onnx/fp16_benchmark/Tesla_T4_Day8"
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
        if len(entries) == 1:
            return entries[0]
    except Exception:
        return None
    return None


def tensor_dtypes_from_args(args: dict[str, Any]) -> tuple[str, str]:
    def first_dtype(value: Any) -> str:
        if isinstance(value, list) and value:
            item = value[0]
            if isinstance(item, dict) and item:
                return next(iter(item.keys()))
        return "unknown"
    return first_dtype(args.get("input_type_shape")), first_dtype(args.get("output_type_shape"))


def parse_profile(profile_path: Path) -> dict[str, Any]:
    events = json.loads(profile_path.read_text()) if profile_path.is_file() else []
    node_events = [e for e in events if e.get("cat") == "Node"]
    providers: dict[str, int] = {}
    ops: dict[str, int] = {}
    cast_transitions: dict[str, int] = {}
    duration_us = 0
    for event in node_events:
        args = event.get("args", {})
        provider = str(args.get("provider", "<unknown>"))
        op = str(args.get("op_name", "<unknown>"))
        providers[provider] = providers.get(provider, 0) + 1
        ops[op] = ops.get(op, 0) + 1
        duration_us += int(event.get("dur", 0))
        if op == "Cast":
            in_dtype, out_dtype = tensor_dtypes_from_args(args)
            key = f"{in_dtype}_to_{out_dtype}"
            cast_transitions[key] = cast_transitions.get(key, 0) + 1
    memcpy_events = [e for e in events if any(token in str(e.get("name", "")).lower() for token in ("memcpy", "copy"))]
    return {
        "profile_file": str(profile_path.relative_to(ROOT)),
        "node_event_count": len(node_events),
        "provider_distribution": providers,
        "op_distribution": dict(sorted(ops.items(), key=lambda kv: kv[1], reverse=True)),
        "cast_node_count": ops.get("Cast", 0),
        "cast_transitions": cast_transitions,
        "copy_like_event_count": len(memcpy_events),
        "node_time_total_ms": round(duration_us / 1000.0, 4),
        "all_nodes_cuda": bool(node_events and set(providers) == {"CUDAExecutionProvider"}),
    }


def run_profile(name: str, x_np: np.ndarray, model: Path, out_dir: Path, gpu_resident: bool) -> dict[str, Any]:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.enable_profiling = True
    options.profile_file_prefix = str(out_dir / f"profile_{name}")
    session = ort.InferenceSession(str(model), sess_options=options, providers=["CUDAExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    session_providers = session.get_providers()
    if gpu_resident:
        x_gpu = torch.from_numpy(x_np).cuda()
        y_gpu = torch.empty(OUTPUT_SHAPE, dtype=torch.float32, device="cuda")
        binding = session.io_binding()
        binding.bind_input(input_name, "cuda", 0, np.float32, INPUT_SHAPE, x_gpu.data_ptr())
        binding.bind_output(output_name, "cuda", 0, np.float32, OUTPUT_SHAPE, y_gpu.data_ptr())
        session.run_with_iobinding(binding)
        torch.cuda.synchronize()
    else:
        session.run([output_name], {input_name: x_np})
        torch.cuda.synchronize()
    raw = Path(session.end_profiling())
    final = out_dir / f"profile_{name}.json"
    if raw != final:
        shutil.copyfile(raw, final)
    result = parse_profile(final)
    result.update({
        "name": name,
        "model": str(model.relative_to(ROOT)),
        "session_providers": session_providers,
        "gpu_resident": gpu_resident,
    })
    return result


def compare_reference(name: str, ref: np.ndarray, value: np.ndarray) -> dict[str, Any]:
    r = ref.astype(np.float64)
    v = value.astype(np.float64)
    abs_err = np.abs(r - v)
    rel_err = abs_err / np.maximum(np.abs(r), 1e-6)
    denom = np.linalg.norm(r) * np.linalg.norm(v)
    cosine = float(np.dot(r.ravel(), v.ravel()) / denom) if denom else 0.0
    max_abs = float(abs_err.max())
    return {
        "name": name,
        "reference_shape": list(ref.shape),
        "shape": list(v.shape),
        "shape_match": ref.shape == v.shape == OUTPUT_SHAPE,
        "max_abs_error": max_abs,
        "mean_abs_error": float(abs_err.mean()),
        "abs_error_p50": float(np.percentile(abs_err, 50)),
        "abs_error_p95": float(np.percentile(abs_err, 95)),
        "abs_error_p99": float(np.percentile(abs_err, 99)),
        "max_relative_error": float(rel_err.max()),
        "mean_relative_error": float(rel_err.mean()),
        "cosine_similarity": cosine,
        "reference_has_nan": bool(np.isnan(ref).any()),
        "reference_has_inf": bool(np.isinf(ref).any()),
        "has_nan": bool(np.isnan(value).any()),
        "has_inf": bool(np.isinf(value).any()),
        "suggested_tolerance_informational": round(max(max_abs * 1.2, 1e-4), 6),
        "note": "未套用 FP32 的 1e-3 固定阈值；建议容差仅用于记录，最终需结合闭环任务确定。",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "plots").mkdir(parents=True, exist_ok=True)
    if not FP16_MODEL.is_file() or not INPUT.is_file() or not DAY7_DIR.is_dir():
        raise FileNotFoundError("FP16 model, input or Day7 summary is missing")
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4":
        raise RuntimeError("Expected Tesla T4; abort")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("CUDAExecutionProvider unavailable; abort")

    x_np = np.ascontiguousarray(np.load(INPUT))
    if x_np.shape != INPUT_SHAPE or x_np.dtype != np.float32:
        raise ValueError(f"Unexpected input {x_np.shape} {x_np.dtype}")

    day7 = json.loads((DAY7_DIR / "gpu_benchmark_summary.json").read_text())
    conversion = json.loads(FP16_MODEL.with_suffix(".conversion_report.json").read_text())
    shutil.copyfile(FP16_MODEL.with_suffix(".conversion_report.json"), OUT_DIR / "fp16_conversion_report.json")

    env = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "gpu": torch.cuda.get_device_name(0),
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
        "fp16_model": str(FP16_MODEL.relative_to(ROOT)),
        "fp32_model": str(FP32_MODEL.relative_to(ROOT)),
        "input": str(INPUT.relative_to(ROOT)),
        "input_shape": list(INPUT_SHAPE),
        "output_shape": list(OUTPUT_SHAPE),
        "environment_note": ".venv-ort-gpu 提供 ORT GPU；进程级 PYTHONPATH 复用 .venv-vla 的 LeRobot/Transformers 以复现 Day3 FP32 wrapper。",
    }
    (OUT_DIR / "environment_snapshot.json").write_text(json.dumps(env, indent=2))

    summary: dict[str, Any] = {
        "gpu": "Tesla T4",
        "warmup_runs": args.warmup,
        "measured_runs": args.runs,
        "reused_b1": {
            "source": str((DAY7_DIR / "gpu_benchmark_summary.json").relative_to(ROOT)),
            "e2e_cpu_to_cpu": day7["backends"]["B1_ort_gpu_fp32"]["e2e_cpu_to_cpu"],
            "model_load_s": day7["backends"]["B1_ort_gpu_fp32"]["model_load_s"],
            "process_gpu_memory_mib": day7["backends"]["B1_ort_gpu_fp32"]["process_gpu_memory_mib"],
            "profiling": day7["backends"]["B1_ort_gpu_fp32"]["profiling"],
        },
        "reused_b2b": {
            "source": str((DAY7_DIR / "gpu_benchmark_summary.json").relative_to(ROOT)),
            "device_resident": day7["backends"]["B2b_ort_gpu_iobinding_gpu_resident"]["device_resident"],
            "process_gpu_memory_mib": day7["backends"]["B2b_ort_gpu_iobinding_gpu_resident"]["process_gpu_memory_mib"],
        },
        "model_size": {
            "fp32_mib": conversion["source_size_mib"],
            "fp16_mib": conversion["output_size_mib"],
            "ratio": conversion["size_ratio"],
        },
        "backends": {},
        "timing_scopes": {
            "e2e_cpu_to_cpu": "CPU numpy 输入 → GPU → CPU numpy 输出；B1/B3/B5 可比较。",
            "device_resident": "输入/输出均在 GPU；B4 与 Day7 B2B 可比较，不能与 e2e 直接比较。",
        },
    }
    rows: list[list[Any]] = []

    # ---- Recreate B0 reference with Day3 wrapper path ----
    print("Recreating B0 FP32 reference...", flush=True)
    t0 = time.perf_counter()
    policy, _, source_model = load_policy_for_input(CONFIG)
    wrapper32 = VisionConnectorOnnxWrapper.from_policy(policy, device="cuda", dtype=torch.float32)
    del policy
    gc.collect()
    reference_load_s = time.perf_counter() - t0
    host_x = torch.from_numpy(x_np)
    with torch.inference_mode():
        y_ref = wrapper32(host_x.cuda(non_blocking=True))
        torch.cuda.synchronize()
    ref_np = y_ref.detach().float().cpu().numpy().copy()
    np.save(OUT_DIR / "b0_reference_output.npy", ref_np)
    summary["reference"] = {
        "backend": "B0 PyTorch GPU FP32",
        "recreated_via": "Day3 wrapper conversion path, identical to Day7 B0",
        "source_model": str(Path(source_model).relative_to(ROOT)),
        "load_s": round(reference_load_s, 4),
        "output_file": "results/phase3/onnx/fp16_benchmark/Tesla_T4_Day8/b0_reference_output.npy",
        "shape": list(ref_np.shape),
    }

    # ---- B5 PyTorch FP16 optional comparison ----
    print("Benchmarking B5 PyTorch GPU FP16...", flush=True)
    t0 = time.perf_counter()
    wrapper16 = wrapper32.half()
    b5_half_s = time.perf_counter() - t0
    mem_b5_load = process_gpu_memory_mib()
    torch.cuda.reset_peak_memory_stats()
    b5_e2e: list[float] = []
    b5_compute: list[float] = []
    b5_output: np.ndarray | None = None
    with torch.inference_mode():
        for _ in range(args.warmup):
            y = wrapper16(host_x.to(device="cuda", dtype=torch.float16, non_blocking=True))
        torch.cuda.synchronize()
        for i in range(args.runs):
            t0 = time.perf_counter()
            dev_x = host_x.to(device="cuda", dtype=torch.float16, non_blocking=True)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            y = wrapper16(dev_x)
            end.record()
            end.synchronize()
            b5_compute.append(start.elapsed_time(end))
            y_cpu = y.detach().float().cpu().numpy().copy()
            b5_e2e.append((time.perf_counter() - t0) * 1000.0)
            if i == 0:
                b5_output = y_cpu
            rows.append(["B5_pytorch_gpu_fp16", "e2e_cpu_to_cpu", i + 1, round(b5_e2e[-1], 4), round(b5_compute[-1], 4), "", "measured"])
    np.save(OUT_DIR / "b5_output.npy", b5_output)
    summary["backends"]["B5_pytorch_gpu_fp16"] = {
        "description": "Day3 FP32 wrapper converted to FP16 in-place on CUDA",
        "model_load_s": round(reference_load_s + b5_half_s, 4),
        "fp16_conversion_s": round(b5_half_s, 4),
        "warmup_runs": args.warmup,
        "e2e_cpu_to_cpu": timing_stats(b5_e2e),
        "gpu_compute_cuda_event": timing_stats(b5_compute),
        "process_gpu_memory_mib": {"after_load": mem_b5_load, "after_benchmark": process_gpu_memory_mib()},
        "torch_allocator": {
            "allocated_mib": round(torch.cuda.memory_allocated() / 1024**2, 2),
            "reserved_mib": round(torch.cuda.memory_reserved() / 1024**2, 2),
            "max_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
            "max_reserved_mib": round(torch.cuda.max_memory_reserved() / 1024**2, 2),
        },
        "output_shape": list(b5_output.shape),
    }
    del wrapper16, wrapper32, y, y_cpu, dev_x
    gc.collect()
    torch.cuda.empty_cache()

    # ---- B3 ORT GPU FP16 standard ----
    print("Benchmarking B3 ORT GPU FP16...", flush=True)
    t0 = time.perf_counter()
    b3 = OnnxCudaBackend(FP16_MODEL, input_shape=INPUT_SHAPE, output_shape=OUTPUT_SHAPE, use_iobinding=False).load()
    b3_load_s = time.perf_counter() - t0
    mem_b3_load = process_gpu_memory_mib()
    torch.cuda.reset_peak_memory_stats()
    b3_e2e: list[float] = []
    b3_output: np.ndarray | None = None
    for _ in range(args.warmup):
        b3.infer(x_np)
    torch.cuda.synchronize()
    for i in range(args.runs):
        t0 = time.perf_counter()
        y = np.asarray(b3.infer(x_np))
        torch.cuda.synchronize()
        b3_e2e.append((time.perf_counter() - t0) * 1000.0)
        if i == 0:
            b3_output = y.copy()
        rows.append(["B3_ort_gpu_fp16", "e2e_cpu_to_cpu", i + 1, round(b3_e2e[-1], 4), "", "", "measured"])
    np.save(OUT_DIR / "b3_output.npy", b3_output)
    summary["backends"]["B3_ort_gpu_fp16"] = {
        "description": "FP32 external interface, internal FP16 CUDA EP session",
        "model_load_s": round(b3_load_s, 4),
        "session_load_s": b3.get_stats().get("load_time_s"),
        "session_providers": b3.session.get_providers() if b3.session else [],
        "warmup_runs": args.warmup,
        "e2e_cpu_to_cpu": timing_stats(b3_e2e),
        "process_gpu_memory_mib": {"after_load": mem_b3_load, "after_benchmark": process_gpu_memory_mib()},
        "torch_allocator": {
            "allocated_mib": round(torch.cuda.memory_allocated() / 1024**2, 2),
            "reserved_mib": round(torch.cuda.memory_reserved() / 1024**2, 2),
            "max_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
            "max_reserved_mib": round(torch.cuda.max_memory_reserved() / 1024**2, 2),
        },
        "output_shape": list(b3_output.shape),
    }
    b3.close()
    del b3, y
    gc.collect()

    # ---- B4 ORT GPU FP16 + GPU I/O Binding ----
    print("Benchmarking B4 ORT GPU FP16 I/O Binding...", flush=True)
    t0 = time.perf_counter()
    b4 = OnnxCudaBackend(
        FP16_MODEL, input_shape=INPUT_SHAPE, output_shape=OUTPUT_SHAPE,
        use_iobinding=True, iobinding_mode="gpu_resident",
    ).load()
    b4_load_s = time.perf_counter() - t0
    mem_b4_load = process_gpu_memory_mib()
    torch.cuda.reset_peak_memory_stats()
    x_cuda = torch.from_numpy(x_np).cuda()
    b4_resident: list[float] = []
    b4_output: np.ndarray | None = None
    for _ in range(args.warmup):
        b4.infer(x_cuda)
    torch.cuda.synchronize()
    for i in range(args.runs):
        t0 = time.perf_counter()
        y = b4.infer(x_cuda)
        torch.cuda.synchronize()
        b4_resident.append((time.perf_counter() - t0) * 1000.0)
        if i == 0:
            b4_output = y.detach().cpu().numpy().copy()
        rows.append(["B4_ort_gpu_fp16_iobinding", "device_resident", i + 1, "", "", round(b4_resident[-1], 4), "measured"])
    np.save(OUT_DIR / "b4_output.npy", b4_output)
    summary["backends"]["B4_ort_gpu_fp16_iobinding"] = {
        "description": "GPU input/output pointers bound once; includes GPU→GPU copy into bound buffer",
        "model_load_s": round(b4_load_s, 4),
        "session_load_s": b4.get_stats().get("load_time_s"),
        "warmup_runs": args.warmup,
        "device_resident": timing_stats(b4_resident),
        "process_gpu_memory_mib": {"after_load": mem_b4_load, "after_benchmark": process_gpu_memory_mib()},
        "torch_allocator": {
            "allocated_mib": round(torch.cuda.memory_allocated() / 1024**2, 2),
            "reserved_mib": round(torch.cuda.memory_reserved() / 1024**2, 2),
            "max_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
            "max_reserved_mib": round(torch.cuda.max_memory_reserved() / 1024**2, 2),
        },
        "output_shape": list(b4_output.shape),
    }
    b4.close()
    del b4, y, x_cuda
    gc.collect()

    # ---- Profiling ----
    print("Profiling FP16 sessions...", flush=True)
    profiles = [
        run_profile("b3_fp16_standard", x_np, FP16_MODEL, OUT_DIR, gpu_resident=False),
        run_profile("b4_fp16_gpu_binding", x_np, FP16_MODEL, OUT_DIR, gpu_resident=True),
    ]
    (OUT_DIR / "provider_profile.json").write_text(json.dumps(profiles, indent=2))
    summary["backends"]["B3_ort_gpu_fp16"]["profiling"] = profiles[0]
    summary["backends"]["B4_ort_gpu_fp16_iobinding"]["profiling"] = profiles[1]

    # ---- Numerical validation ----
    comparisons = [
        compare_reference("B3_vs_B0", ref_np, b3_output),
        compare_reference("B4_vs_B0", ref_np, b4_output),
        compare_reference("B5_vs_B0", ref_np, b5_output),
    ]
    (OUT_DIR / "numerical_validation.json").write_text(json.dumps({
        "reference": "B0 PyTorch GPU FP32 recreated via Day3 wrapper path",
        "fp32_threshold_not_applied": True,
        "comparisons": comparisons,
    }, indent=2))

    # ---- Comparisons ----
    b1_mean = summary["reused_b1"]["e2e_cpu_to_cpu"]["mean_ms"]
    b3_mean = summary["backends"]["B3_ort_gpu_fp16"]["e2e_cpu_to_cpu"]["mean_ms"]
    b5_mean = summary["backends"]["B5_pytorch_gpu_fp16"]["e2e_cpu_to_cpu"]["mean_ms"]
    b2b_mean = summary["reused_b2b"]["device_resident"]["mean_ms"]
    b4_mean = summary["backends"]["B4_ort_gpu_fp16_iobinding"]["device_resident"]["mean_ms"]
    summary["comparisons"] = {
        "b3_vs_b1_e2e_speedup": round(b1_mean / b3_mean, 4),
        "b3_vs_b1_e2e_latency_change_percent": round((b3_mean / b1_mean - 1.0) * 100.0, 2),
        "b5_vs_b1_e2e_speedup": round(b1_mean / b5_mean, 4),
        "b5_vs_b1_e2e_latency_change_percent": round((b5_mean / b1_mean - 1.0) * 100.0, 2),
        "b4_vs_b2b_device_resident_speedup": round(b2b_mean / b4_mean, 4),
        "b4_vs_b2b_device_resident_latency_change_percent": round((b4_mean / b2b_mean - 1.0) * 100.0, 2),
        "note": "B3/B5 与 B1 同为 CPU→GPU→CPU；B4 与 Day7 B2B 同为设备驻留；两种口径不交叉比较。",
    }
    summary["all_nodes_cuda"] = all(p["all_nodes_cuda"] for p in profiles)
    summary["numerical_finite"] = all(not c["has_nan"] and not c["has_inf"] for c in comparisons)

    with (OUT_DIR / "fp16_benchmark.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["backend", "scope", "iteration", "e2e_cpu_to_cpu_ms", "gpu_compute_cuda_event_ms", "device_resident_ms", "phase"])
        writer.writerows(rows)
    (OUT_DIR / "fp16_benchmark_summary.json").write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary["comparisons"], indent=2))
    print(json.dumps(comparisons, indent=2)[:5000])


if __name__ == "__main__":
    main()
