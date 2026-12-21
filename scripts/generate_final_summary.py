"""Generate final delivery summaries from existing experiment result files."""
from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/final_summary"


def load(path: str | Path) -> dict[str, Any]:
    return json.loads((ROOT / path).read_text())


def mib(gib: float | None) -> float | None:
    return None if gib is None else round(float(gib) * 1024.0, 2)


def row(**kwargs: Any) -> dict[str, Any]:
    return kwargs


def write_csv(name: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for item in rows:
        for key in item:
            if key not in fieldnames:
                fieldnames.append(key)
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    p2 = load("results/phase2/candidate/yutongzhu_smolvla_libero_spatial_only_10k_eval_Tesla_T4/benchmark_summary.json")
    p2_stats = load("results/phase2/candidate/yutongzhu_smolvla_libero_spatial_only_10k_eval_Tesla_T4/inference_stats.json")
    p3_inf = load("results/phase3/pytorch_optimization/Tesla_T4_inference/inference_summary.json")
    p3_loop = load("results/phase3/pytorch_optimization/closed_loop_full/closed_loop_comparison.json")
    p3_loop_files = {
        g: load(f"results/phase3/pytorch_optimization/closed_loop_full/{g}_summary.json")
        for g in p3_loop
    }
    cpu = load("results/phase3/onnx/benchmark/cpu_benchmark_summary.json")
    gpu = load("results/phase3/onnx/gpu_benchmark/Tesla_T4_Day7/gpu_benchmark_summary.json")
    fp16 = load("results/phase3/onnx/fp16_benchmark/Tesla_T4_Day8/fp16_benchmark_summary.json")
    ol = load("results/phase3/onnx/closed_loop/Tesla_T4_Day9/benchmark_summary.json")
    trt = load("results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/benchmark_summary.json")
    cpp = load("results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01/benchmark_summary.json")

    performance: list[dict[str, Any]] = []

    def perf(**kwargs: Any) -> None:
        performance.append(row(**kwargs))

    # Phase 2: baseline full VLA.
    perf(
        stage="phase2", experiment="full_vla_baseline", backend="PyTorch FP32",
        model_scope="full_vla", gpu="Tesla T4", compute_scope="isolated_inference",
        precision="fp32", denoising_steps=10, warmup_runs="", measured_runs=p2_stats["inference"]["count"],
        mean_latency_ms=p2_stats["inference"]["mean_ms"], p50_ms=p2_stats["inference"]["p50_ms"],
        p95_ms=p2_stats["inference"]["p95_ms"], p99_ms=p2_stats["inference"]["p99_ms"],
        throughput_samples_per_s=p2_stats["inference"]["hz"], gpu_memory_mib=mib(p2_stats["gpu_memory"]["peak_allocated_gib"]),
        memory_source="torch.cuda peak allocated", load_time_s=p2["model_load"]["load_time_s"],
        speedup=1.0, speedup_reference="self", task_success="6/9",
        source_file="results/phase2/candidate/yutongzhu_smolvla_libero_spatial_only_10k_eval_Tesla_T4/benchmark_summary.json",
        note="LIBERO-Spatial tasks 0/2/8, 3 seeds each.",
    )

    # Phase 3: PyTorch optimization, isolated model inference.
    for group_id, g in p3_inf["groups"].items():
        cmp = p3_inf["comparison"][group_id]
        perf(
            stage="phase3", experiment=group_id, backend="PyTorch " + g["group"]["precision"].upper(),
            model_scope="full_vla", gpu="Tesla T4", compute_scope="isolated_inference",
            precision=g["group"]["precision"], denoising_steps=g["group"]["num_denoising_steps"],
            warmup_runs="", measured_runs=g["formal_gpu"]["count"],
            mean_latency_ms=g["formal_gpu"]["mean_ms"], p50_ms=g["formal_gpu"]["p50_ms"],
            p95_ms=g["formal_gpu"]["p95_ms"], p99_ms=g["formal_gpu"]["p99_ms"],
            throughput_samples_per_s=g["formal_gpu"]["hz"],
            gpu_memory_mib=mib(g["gpu_memory"]["peak_allocated_gib"]),
            memory_source="torch.cuda peak allocated", load_time_s=g["load"]["load_time_s"],
            speedup=cmp["speedup_vs_b0"], speedup_reference="B0_fp32_steps10",
            task_success="", source_file="results/phase3/pytorch_optimization/Tesla_T4_inference/inference_summary.json",
            note="Same full VLA model and real observation; control task success listed separately.",
        )

    # Phase 3: closed-loop model calls.
    for group_id, cmp in p3_loop.items():
        f = p3_loop_files[group_id]
        e2e = f["end_to_end"]["model_call_ms"]
        perf(
            stage="phase3", experiment=group_id, backend="PyTorch " + f["inference"]["precision_config"].upper(),
            model_scope="full_vla", gpu="Tesla T4", compute_scope="closed_loop_model_call",
            precision=f["inference"]["precision_config"], denoising_steps=f["inference"]["denoising_steps"],
            warmup_runs="", measured_runs=e2e["count"], mean_latency_ms=e2e["mean_ms"],
            p50_ms=e2e["p50_ms"], p95_ms=e2e["p95_ms"], p99_ms=e2e["p99_ms"],
            throughput_samples_per_s=e2e["hz"], gpu_memory_mib=mib(f["inference"]["gpu_memory"]["peak_allocated_gib"]),
            memory_source="torch.cuda peak allocated", load_time_s=f["inference"]["load_time_s"],
            speedup=cmp["speedup_vs_b0"], speedup_reference="B0_fp32_steps10",
            task_success=f"{f['overall']['successes']}/{f['overall']['episodes']}",
            source_file=f"results/phase3/pytorch_optimization/closed_loop_full/{group_id}_summary.json",
            note=f"Control frequency {cmp['control_hz']} Hz; total wall {cmp['total_wall_s']} s.",
        )

    # ONNX CPU visual frontend.
    for backend, key in [("PyTorch CPU FP32", "pytorch_cpu_fp32"), ("ONNX Runtime CPU FP32", "onnxruntime_cpu")]:
        b = cpu["backends"][key]
        perf(
            stage="phase3", experiment="cpu_visual_frontend", backend=backend,
            model_scope="vision_model+connector", gpu="CPU only", compute_scope="cpu_to_cpu",
            precision="fp32", denoising_steps="", warmup_runs=b["warmup_runs"], measured_runs=b["runs"],
            mean_latency_ms=b["mean_ms"], p50_ms=b["p50_ms"], p95_ms=b["p95_ms"], p99_ms="",
            throughput_samples_per_s=b["throughput_samples_per_s"], gpu_memory_mib="",
            memory_source="process RSS", load_time_s=b["model_load_s"],
            speedup=cpu["comparison"]["ort_speedup_vs_pytorch"] if key == "onnxruntime_cpu" else 1.0,
            speedup_reference="PyTorch CPU FP32" if key == "onnxruntime_cpu" else "self",
            task_success="", source_file="results/phase3/onnx/benchmark/cpu_benchmark_summary.json",
            note=f"RSS delta {b['rss_delta_mb']} MB.",
        )

    # ONNX GPU FP32 and FP16 visual frontend.
    onnx_gpu_rows = [
        ("B0_pytorch_gpu_fp32", "PyTorch GPU FP32", "e2e_cpu_to_cpu", "e2e", "fp32"),
        ("B1_ort_gpu_fp32", "ONNX Runtime GPU FP32", "e2e_cpu_to_cpu", "e2e", "fp32"),
        ("B2a_ort_gpu_iobinding_cpu_io", "ONNX Runtime GPU FP32 IOBinding CPU IO", "e2e_cpu_to_cpu", "e2e", "fp32"),
        ("B2b_ort_gpu_iobinding_gpu_resident", "ONNX Runtime GPU FP32 IOBinding GPU resident", "device_resident", "device_resident", "fp32"),
        ("B5_pytorch_gpu_fp16", "PyTorch GPU FP16", "e2e_cpu_to_cpu", "e2e", "fp16"),
        ("B3_ort_gpu_fp16", "ONNX Runtime GPU FP16", "e2e_cpu_to_cpu", "e2e", "fp16"),
        ("B4_ort_gpu_fp16_iobinding", "ONNX Runtime GPU FP16 IOBinding GPU resident", "device_resident", "device_resident", "fp16"),
    ]
    for key, backend, scope_key, scope, precision in onnx_gpu_rows:
        src = gpu if key.startswith("B0") or key.startswith("B1") or key.startswith("B2") else fp16
        b = src["backends"][key]
        st = b[scope_key]
        mem = b["process_gpu_memory_mib"]
        speedup = ""
        ref = ""
        if key == "B1_ort_gpu_fp32":
            speedup, ref = src["comparisons"]["ort_vs_pytorch_e2e_speedup"], "B0_pytorch_gpu_fp32"
        elif key == "B2a_ort_gpu_iobinding_cpu_io":
            speedup, ref = src["comparisons"]["iobinding_cpu_vs_ort_e2e_speedup"], "B1_ort_gpu_fp32"
        elif key == "B3_ort_gpu_fp16":
            speedup, ref = src["comparisons"]["b3_vs_b1_e2e_speedup"], "B1_ort_gpu_fp32"
        elif key == "B5_pytorch_gpu_fp16":
            speedup, ref = src["comparisons"]["b5_vs_b1_e2e_speedup"], "B1_ort_gpu_fp32"
        elif key == "B4_ort_gpu_fp16_iobinding":
            speedup, ref = src["comparisons"]["b4_vs_b2b_device_resident_speedup"], "B2b_ort_gpu_iobinding_gpu_resident"
        perf(
            stage="phase3", experiment=key, backend=backend,
            model_scope="vision_model+connector", gpu="Tesla T4", compute_scope=scope,
            precision=precision, denoising_steps="", warmup_runs=b["warmup_runs"], measured_runs=st["runs"],
            mean_latency_ms=st["mean_ms"], p50_ms=st["p50_ms"], p95_ms=st["p95_ms"], p99_ms=st["p99_ms"],
            throughput_samples_per_s=st["throughput_samples_per_s"],
            gpu_memory_mib=mem["after_load"], memory_source="nvidia-smi process memory after load",
            load_time_s=b["model_load_s"], speedup=speedup, speedup_reference=ref,
            task_success="", source_file=("results/phase3/onnx/gpu_benchmark/Tesla_T4_Day7/gpu_benchmark_summary.json"
                                            if src is gpu else "results/phase3/onnx/fp16_benchmark/Tesla_T4_Day8/fp16_benchmark_summary.json"),
            note="GPU resident values are not compared with CPU-to-CPU values.",
        )

    # ONNX closed-loop: full model calls and vision frontend.
    for key, g in ol["groups"].items():
        overall = g["overall"]
        e2e = g["end_to_end"]
        inf = g["inference"]
        perf(
            stage="phase3", experiment=key, backend="PyTorch policy + " + g["label"],
            model_scope="full_vla", gpu="Tesla T4", compute_scope="closed_loop_model_call",
            precision=inf["precision_config"], denoising_steps=inf["denoising_steps"], warmup_runs="",
            measured_runs=e2e["model_call_mean_ms"] and 9, mean_latency_ms=e2e["model_call_mean_ms"],
            p50_ms="", p95_ms=e2e["model_call_p95_ms"], p99_ms="", throughput_samples_per_s="",
            gpu_memory_mib=mib(inf["gpu_memory"]["peak_allocated_gib"]), memory_source="torch.cuda peak allocated",
            load_time_s=inf["load_time_s"], speedup="", speedup_reference="",
            task_success=f"{overall['successes']}/{overall['episodes']}",
            source_file="results/phase3/onnx/closed_loop/Tesla_T4_Day9/benchmark_summary.json",
            note=f"Episode wall mean {e2e['episode_wall_mean_s']} s; adapter rejected {overall['adapter_rejected']}; action NaN/Inf {overall['action_nan_inf']}.",
        )
        vb = inf["vision_backend"]
        if vb["calls"]:
            vl = vb["latency"]
            perf(
                stage="phase3", experiment=key, backend=vb["mode"],
                model_scope="vision_model+connector", gpu="Tesla T4", compute_scope="closed_loop_vision_frontend",
                precision=vb["mode"], denoising_steps="", warmup_runs="", measured_runs=vl["count"],
                mean_latency_ms=vl["mean_ms"], p50_ms=vl["p50_ms"], p95_ms=vl["p95_ms"], p99_ms=vl["p99_ms"],
                throughput_samples_per_s=vl["hz"], gpu_memory_mib="", memory_source="",
                load_time_s="", speedup="", speedup_reference="", task_success="",
                source_file="results/phase3/onnx/closed_loop/Tesla_T4_Day9/benchmark_summary.json",
                note="Measured inside the closed loop; not directly comparable with standalone microbenchmark.",
            )

    # TensorRT formal groups V100.
    trt_speed = trt["comparison"]
    for group_id, g in trt["groups"].items():
        for scope in ["e2e_cpu_to_cpu", "device_resident"]:
            s = g[scope]
            st = s["latency"]
            sp = ""
            ref = ""
            if group_id == "R2_trt_fp32":
                key = "R2_trt_fp32_vs_R0_ort_fp32_e2e_speedup" if scope == "e2e_cpu_to_cpu" else "R2_trt_fp32_vs_R0_ort_fp32_device_resident_speedup"
                sp, ref = trt_speed[key], "R0_ort_fp32"
            elif group_id == "S1_trt_day1_fp32equiv":
                key = "S1_trt_day1_fp32equiv_vs_R1_ort_fp16_e2e_speedup" if scope == "e2e_cpu_to_cpu" else "S1_trt_day1_fp32equiv_vs_R1_ort_fp16_device_resident_speedup"
                sp, ref = trt_speed[key], "R1_ort_fp16"
            perf(
                stage="phase4", experiment=group_id, backend=g["backend_kind"],
                model_scope="vision_model+connector", gpu="Tesla V100-SXM2-32GB", compute_scope=scope,
                precision="fp32" if "fp32" in group_id else "fp16", denoising_steps="",
                warmup_runs=10, measured_runs=st["runs"], mean_latency_ms=st["mean_ms"],
                p50_ms=st["p50_ms"], p95_ms=st["p95_ms"], p99_ms=st["p99_ms"],
                throughput_samples_per_s=st["throughput_samples_per_s"],
                gpu_memory_mib=s["process_gpu_memory_mib"]["after_load"],
                memory_source="nvidia-smi process memory after load", load_time_s=s["load_time_s"],
                speedup=sp, speedup_reference=ref, task_success="",
                source_file="results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/benchmark_summary.json",
                note="R3 omitted: no numerically valid mixed-precision engine.",
            )

    # C++ deployment comparison.
    for scope in ["e2e_cpu_to_cpu", "device_resident"]:
        for backend, key, source in [
            ("Python TensorRT FP32", "B0_python_tensorrt_fp32", "python"),
            ("C++ TensorRT FP32", "B1_cpp_tensorrt_fp32", "cpp"),
        ]:
            if source == "python":
                s = cpp[key][scope]
                st = s["latency"]
                mem = s["process_gpu_memory_mib"]["after_load"]
            else:
                s = cpp[key][scope]
                st = s["latency"]
                mem = cpp["gpu_memory_monitor"]["cpp"]["peak_delta_mib"]
            row_cmp = next(x for x in cpp["comparison"] if x["scope"] == scope)
            sp = row_cmp["python_over_cpp_mean_speedup"] if source == "cpp" else ""
            perf(
                stage="phase4", experiment="cpp_deployment", backend=backend,
                model_scope="vision_model+connector", gpu="Tesla V100-SXM2-32GB", compute_scope=scope,
                precision="fp32", denoising_steps="", warmup_runs=10, measured_runs=st["runs"],
                mean_latency_ms=st["mean_ms"], p50_ms=st["p50_ms"], p95_ms=st["p95_ms"], p99_ms=st["p99_ms"],
                throughput_samples_per_s=st["throughput_samples_per_s"], gpu_memory_mib=mem,
                memory_source=("nvidia-smi device memory delta" if source == "cpp" else "nvidia-smi process memory after load"),
                load_time_s=cpp["B0_python_tensorrt_fp32"]["load_time_s"] if source == "python" else cpp["B1_cpp_tensorrt_fp32"]["e2e_cpu_to_cpu"]["load_time_s"],
                speedup=sp, speedup_reference="B0_python_tensorrt_fp32" if source == "cpp" else "",
                task_success="", source_file="results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01/benchmark_summary.json",
                note="Same engine and same input; value is deployment capability, not a C++ kernel speedup.",
            )

    write_csv("performance_summary.csv", performance)

    # Hardware summary from existing snapshots plus current GPU query.
    gpu_query = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,driver_version,compute_cap", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    hardware = {
        "current_gpu": {
            "query": gpu_query, "name": "Tesla V100-SXM2-32GB", "uuid": "GPU-8ae1c385-583b-fb4c-ea69-0594d79ba3b4",
            "capability": [7, 0], "driver": "580.178.04",
        },
        "environments": {
            "python": "3.11.1", "torch": "2.7.0+cu126", "cuda": "12.6", "cudnn": 90501,
            "onnxruntime": "1.24.1", "tensorrt": "10.4.0", "cpp_compiler": "g++ 13.3.0", "cmake": "4.0.2",
        },
        "virtualenvs": [".venv", ".venv-vla", ".venv-ort-gpu", ".venv-trt"],
        "historical_gpu_used_in_phase2_3": {
            "name": "Tesla T4", "capability": [7, 5], "sources": [
                "results/phase2/candidate/yutongzhu_smolvla_libero_spatial_only_10k_eval_Tesla_T4/environment_snapshot.json",
                "results/phase3/onnx/gpu_benchmark/Tesla_T4_Day7/environment_snapshot.json",
                "results/phase3/onnx/closed_loop/Tesla_T4_Day9/environment_snapshot.json",
            ],
        },
        "gpu_used_in_phase4": {
            "name": "Tesla V100-SXM2-32GB", "sources": [
                "results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/environment_snapshot.json",
                "results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01/environment_snapshot.json",
            ],
        },
        "comparison_rule": "Do not compare speedups across Tesla T4 and Tesla V100 or across different I/O timing scopes.",
        "model_artifacts": {
            "fp32_onnx": "results/phase3/onnx/exported_models/vision_connector.onnx",
            "fp16_onnx": "results/phase3/onnx/fp16/vision_connector_fp16_v5.onnx",
            "trt_fp32_engine": "results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/engines/trt_fp32_from_fp32_onnx.engine",
        },
    }
    (OUT / "hardware_summary.json").write_text(json.dumps(hardware, indent=2, ensure_ascii=False))

    # Task success summary.
    tasks: list[dict[str, Any]] = []
    tasks.append({
        "stage": "phase2", "experiment": "full_vla_baseline", "backend": "PyTorch FP32", "gpu": "Tesla T4",
        "episodes": p2["overall"]["episodes"], "successes": p2["overall"]["successes"],
        "success_rate": p2["overall"]["success_rate"], "mean_steps": p2["overall"]["mean_steps"],
        "timeouts": p2["overall"]["timeouts"], "exceptions": p2["overall"]["exceptions"],
        "total_wall_s": p2["overall"]["total_wall_s"], "action_dim_mismatch": "", "action_nan_inf": "",
        "source_file": "results/phase2/candidate/yutongzhu_smolvla_libero_spatial_only_10k_eval_Tesla_T4/benchmark_summary.json",
    })
    for gid, cmp in p3_loop.items():
        f = p3_loop_files[gid]
        o = f["overall"]
        tasks.append({
            "stage": "phase3", "experiment": gid, "backend": "PyTorch " + f["inference"]["precision_config"].upper(),
            "gpu": "Tesla T4", "episodes": o["episodes"], "successes": o["successes"],
            "success_rate": o["success_rate"], "mean_steps": o["mean_steps"], "timeouts": o["timeouts"],
            "exceptions": o["exceptions"], "total_wall_s": o["total_wall_s"], "action_dim_mismatch": "",
            "action_nan_inf": "", "source_file": f"results/phase3/pytorch_optimization/closed_loop_full/{gid}_summary.json",
        })
    for gid, g in ol["groups"].items():
        o = g["overall"]
        t = g["end_to_end"]
        tasks.append({
            "stage": "phase3", "experiment": gid, "backend": "PyTorch policy + " + g["label"], "gpu": "Tesla T4",
            "episodes": o["episodes"], "successes": o["successes"], "success_rate": o["success_rate"],
            "mean_steps": o["mean_steps"], "timeouts": o["timeouts"], "exceptions": o["exceptions"],
            "total_wall_s": o["total_eval_s"], "action_dim_mismatch": o["action_dim_mismatch"],
            "action_nan_inf": o["action_nan_inf"],
            "source_file": "results/phase3/onnx/closed_loop/Tesla_T4_Day9/benchmark_summary.json",
            "note": f"model_call_mean_ms={t['model_call_mean_ms']}; episode_wall_mean_s={t['episode_wall_mean_s']}",
        })
    write_csv("task_success_summary.csv", tasks)

    # Numerical validation summary.
    numerical: dict[str, Any] = {
        "threshold_policy": {
            "fp32_strict": {"max_abs_error": 0.001, "mean_abs_error": 0.0001, "cosine_similarity": 0.999999},
            "fp16_visual_feature_screening": {"max_abs_error": 0.12, "mean_abs_error": 0.01, "cosine_similarity": 0.9999},
            "note": "FP16 screening is an engineering filter, not a guarantee of task success.",
        },
        "items": [],
    }

    def add_num(**kwargs: Any) -> None:
        numerical["items"].append(row(**kwargs))

    add_num(
        scope="PyTorch AMP action diff", candidate="B1_fp16_steps10", reference="B0_fp32_steps10", gpu="Tesla T4",
        max_abs_error=load("results/phase3/pytorch_optimization/Tesla_T4_inference/numerical_validation.json")["B1_fp16_steps10"]["max_abs_diff_vs_b0"],
        mean_abs_error=load("results/phase3/pytorch_optimization/Tesla_T4_inference/numerical_validation.json")["B1_fp16_steps10"]["mae_vs_b0"],
        cosine_similarity="", passed="finite action check passed",
        source_file="results/phase3/pytorch_optimization/Tesla_T4_inference/numerical_validation.json",
    )
    add_num(
        scope="PyTorch AMP action diff", candidate="B3_fp16_steps5", reference="B0_fp32_steps10", gpu="Tesla T4",
        max_abs_error=load("results/phase3/pytorch_optimization/Tesla_T4_inference/numerical_validation.json")["B3_fp16_steps5"]["max_abs_diff_vs_b0"],
        mean_abs_error=load("results/phase3/pytorch_optimization/Tesla_T4_inference/numerical_validation.json")["B3_fp16_steps5"]["mae_vs_b0"],
        cosine_similarity="", passed="finite action check passed",
        source_file="results/phase3/pytorch_optimization/Tesla_T4_inference/numerical_validation.json",
    )
    add_num(
        scope="ONNX CPU visual tokens", candidate="ONNX Runtime CPU FP32", reference="PyTorch CPU FP32", gpu="CPU only",
        max_abs_error=cpu["consistency_check"]["max_abs_error"], mean_abs_error=cpu["consistency_check"]["mean_abs_error"],
        cosine_similarity="", passed=cpu["consistency_check"]["passed"],
        source_file="results/phase3/onnx/benchmark/cpu_benchmark_summary.json",
    )
    for c in load("results/phase3/onnx/gpu_benchmark/Tesla_T4_Day7/numerical_validation.json")["comparisons"]:
        add_num(scope="ONNX GPU FP32 visual tokens", candidate=c["name"], reference="B0_pytorch_gpu_fp32", gpu="Tesla T4",
                max_abs_error=c["max_abs_error"], mean_abs_error=c["mean_abs_error"], cosine_similarity="",
                passed=c["passed"], source_file="results/phase3/onnx/gpu_benchmark/Tesla_T4_Day7/numerical_validation.json")
    for c in load("results/phase3/onnx/fp16_benchmark/Tesla_T4_Day8/numerical_validation.json")["comparisons"]:
        add_num(scope="ONNX GPU FP16 visual tokens", candidate=c["name"], reference="B0 PyTorch GPU FP32 recreated", gpu="Tesla T4",
                max_abs_error=c["max_abs_error"], mean_abs_error=c["mean_abs_error"],
                cosine_similarity=c.get("cosine_similarity"), passed=c.get("screening_passed"),
                source_file="results/phase3/onnx/fp16_benchmark/Tesla_T4_Day8/numerical_validation.json",
                note=c.get("empirical_assessment", ""))
    for c in load("results/phase3/onnx/closed_loop/Tesla_T4_Day9/numerical_validation.json")["comparisons"]:
        add_num(scope="ONNX closed-loop visual/action", candidate=c["name"], reference="native PyTorch", gpu="Tesla T4",
                max_abs_error=c.get("max_abs_error", c.get("max_abs_action_error")),
                mean_abs_error=c.get("mean_abs_error", c.get("mean_abs_action_error")),
                cosine_similarity=c.get("cosine_similarity"), passed="informational",
                source_file="results/phase3/onnx/closed_loop/Tesla_T4_Day9/numerical_validation.json",
                note=c.get("note", "Token differences are not used as final task criterion."))
    for c in trt["numerical_validation"]:
        add_num(scope="TensorRT visual tokens", candidate=c["name"], reference="ORT visual tokens", gpu="Tesla V100",
                max_abs_error=c["max_abs_error"], mean_abs_error=c["mean_abs_error"],
                cosine_similarity=c["cosine_similarity"], passed=c["passed"],
                source_file="results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/numerical_validation.json")
    nv_cpp = cpp["numerical_validation"]
    add_num(scope="C++ deployment visual tokens", candidate="C++ TensorRT FP32", reference="Python TensorRT FP32", gpu="Tesla V100",
            max_abs_error=nv_cpp["max_abs_error"], mean_abs_error=nv_cpp["mean_abs_error"],
            cosine_similarity=nv_cpp["cosine_similarity"], passed=nv_cpp["passed"],
            source_file="results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01/numerical_validation.json")
    (OUT / "numerical_validation_summary.json").write_text(json.dumps(numerical, indent=2, ensure_ascii=False))

    summary = {
        "project": "Embodied Infer",
        "positioning": "VLA model deployment, inference optimization and engineering evaluation portfolio",
        "performance_rows": len(performance),
        "task_success_rows": len(tasks),
        "numerical_items": len(numerical["items"]),
        "critical_results": {
            "phase3_pytorch_b3_speedup": p3_inf["comparison"]["B3_fp16_steps5"]["speedup_vs_b0"],
            "phase3_ort_cpu_speedup": cpu["comparison"]["ort_speedup_vs_pytorch"],
            "phase3_ort_fp16_e2e_speedup_vs_fp32": fp16["comparisons"]["b3_vs_b1_e2e_speedup"],
            "phase4_trt_fp32_vs_ort_fp32_e2e": trt["comparison"]["R2_trt_fp32_vs_R0_ort_fp32_e2e_speedup"],
            "phase4_cpp_vs_python_e2e": cpp["comparison"][0]["python_over_cpp_mean_speedup"],
            "onnx_closed_loop_success": {k: v["overall"]["success_rate"] for k, v in ol["groups"].items()},
        },
        "warning": "Do not multiply speedups from different model scopes, GPUs or timing scopes.",
    }
    (OUT / "performance_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
