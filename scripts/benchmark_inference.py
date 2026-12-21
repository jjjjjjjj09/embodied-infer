"""第三阶段：独立 VLA 推理性能与数值验证。

不执行仿真步进；使用同一真实观测和固定噪声，逐组加载模型。
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.benchmark import environment_snapshot
from inference.optimization import (
    ExperimentGroup,
    latency_reduction_pct,
    memory_reduction_pct,
    speedup,
    validate_action_output,
)
from inference.pytorch_backend import PyTorchBackend, PyTorchBackendConfig
from simulation.libero_env import LiberoEnvConfig, LiberoTaskEnv


def load_groups(path: Path) -> tuple[dict[str, Any], list[ExperimentGroup]]:
    cfg = yaml.safe_load(path.read_text())
    groups = [ExperimentGroup(**g) for g in cfg["groups"]]
    return cfg, groups


def collect_observation(task_id: int, seed: int, image_size: int) -> dict[str, Any]:
    env = LiberoTaskEnv(LiberoEnvConfig(
        suite="libero_spatial", task_id=task_id, image_size=image_size
    ))
    obs, _ = env.reset(seed=seed)
    env.close()
    return obs


def copy_observation(observation: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in observation.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().clone()
        elif isinstance(v, list):
            out[k] = list(v)
        else:
            out[k] = v
    return out


def fixed_noise(batch_size: int, seed: int, device: str) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randn(
        batch_size, 50, 32, generator=generator, dtype=torch.float32, device="cpu"
    ).to(device)


def count_denoise_steps(backend: PyTorchBackend) -> int:
    model = getattr(backend.policy, "model", None)
    if model is None or not hasattr(model, "denoise_step"):
        return 0
    original = model.denoise_step
    calls = {"n": 0}

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    model.denoise_step = wrapped
    try:
        backend.infer(backend._last_batch, record=False, noise=backend._last_noise)
    finally:
        model.denoise_step = original
    return calls["n"]


def make_backend(cfg: dict[str, Any], group: ExperimentGroup, seed: int) -> PyTorchBackend:
    model = cfg["model"]
    backend_cfg = PyTorchBackendConfig(
        model_path=ROOT / model["path"],
        task=cfg["env"]["suite"],
        task_ids=(int(cfg["env"]["task_id"]),),
        image_size=int(cfg["env"]["image_size"]),
        device=model.get("device", "cuda"),
        n_action_steps=group.n_action_steps,
        rename_map=model.get("camera_rename", {}),
        seed=seed,
        precision=group.precision,
        num_denoising_steps=group.num_denoising_steps,
        warmup_iterations=int(cfg["inference_benchmark"]["warmup_iterations"]),
        benchmark_iterations=int(cfg["inference_benchmark"]["benchmark_iterations"]),
    )
    return PyTorchBackend(backend_cfg)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "phase3_experiments.yaml"))
    args = parser.parse_args()
    cfg, groups = load_groups(Path(args.config))
    results_dir = ROOT / cfg["output"]["results_dir"]
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    run_dir = results_dir / f"Tesla_T4_inference" if "T4" in gpu_name else results_dir / f"{gpu_name.replace(' ', '_')}_inference"
    run_dir.mkdir(parents=True, exist_ok=True)

    snap = environment_snapshot()
    (run_dir / "environment_snapshot.json").write_text(json.dumps(snap, indent=2))
    (run_dir / "experiment_configs.json").write_text(
        json.dumps({"base": cfg, "groups": [g.as_dict() for g in groups]}, indent=2)
    )

    obs = collect_observation(
        int(cfg["env"]["task_id"]),
        int(cfg["inference_benchmark"]["seed"]),
        int(cfg["env"]["image_size"]),
    )
    torch.save(obs, run_dir / "reference_observation.pt")
    noise = fixed_noise(1, int(cfg["inference_benchmark"]["seed"]), "cuda")
    torch.save(noise.cpu(), run_dir / "fixed_noise.pt")

    latency_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    numerical: dict[str, Any] = {}
    baseline_actions: np.ndarray | None = None

    for group in groups:
        print(f"=== {group.name} precision={group.precision} steps={group.num_denoising_steps} ===")
        backend = make_backend(cfg, group, int(cfg["inference_benchmark"]["seed"]))
        load_info = backend.load_model()
        backend.policy.eval()

        group_obs = copy_observation(obs)
        batch = backend.preprocess(group_obs)
        backend._last_batch = batch
        backend._last_noise = noise

        # 首次推理：真实接口墙钟 + CUDA Event 分开统计。
        backend.reset_stats()
        first_raw = backend.infer(batch, record=True, noise=noise)
        first_gpu = backend.infer_stats.samples_ms[0]
        first_wall = backend.infer_wall_stats.samples_ms[0]

        # 预热后重置统计，再做正式 50 次推理。
        for _ in range(backend.config.warmup_iterations - 1):
            backend.infer(batch, record=False, noise=noise)
        backend.reset_stats()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        formal_start = time.perf_counter()
        for _ in range(backend.config.benchmark_iterations):
            backend.infer(batch, record=True, noise=noise)
        formal_wall = time.perf_counter() - formal_start
        gpu_samples = list(backend.infer_stats.samples_ms)
        wall_samples = list(backend.infer_wall_stats.samples_ms)

        # 实际去噪调用次数：包装 denoise_step 后执行一次固定噪声推理。
        denoise_calls = count_denoise_steps(backend)
        dtype_probe = backend.probe_runtime_dtypes(group_obs, noise=noise)
        memory_stats = backend.memory_stats()

        raw_np = first_raw.detach().cpu().numpy()
        post_actions = backend.postprocess(first_raw)
        post_np = np.asarray(post_actions, dtype=np.float32)
        expected_shape = (group.n_action_steps, backend.config.action_dim)
        try:
            validate_action_output(post_np, expected_shape, backend.config.action_dim)
            valid = True
            validation_error = ""
        except ValueError as exc:
            valid = False
            validation_error = str(exc)

        numerical[group.name] = {
            "group": group.as_dict(),
            "load": load_info,
            "raw_shape": list(raw_np.shape),
            "post_shape": list(post_np.shape),
            "finite": bool(np.all(np.isfinite(post_np))),
            "valid": valid,
            "validation_error": validation_error,
            "post_min": float(post_np.min()) if post_np.size else 0.0,
            "post_max": float(post_np.max()) if post_np.size else 0.0,
            "denoise_step_calls": denoise_calls,
            "denoise_steps_config": group.num_denoising_steps,
            "runtime_dtype_probe": dtype_probe,
            "raw_action_first": raw_np.reshape(-1, raw_np.shape[-1])[0].tolist(),
            "post_action_first": post_np[0].tolist(),
        }
        if baseline_actions is None:
            baseline_actions = post_np.copy()
            numerical[group.name]["mae_vs_b0"] = 0.0
            numerical[group.name]["max_abs_diff_vs_b0"] = 0.0
        else:
            diff = np.abs(post_np - baseline_actions)
            numerical[group.name]["mae_vs_b0"] = round(float(diff.mean()), 6)
            numerical[group.name]["max_abs_diff_vs_b0"] = round(float(diff.max()), 6)

        stats = backend.get_stats()
        summaries[group.name] = {
            "group": group.as_dict(),
            "load": load_info,
            "first_infer_gpu_ms": round(first_gpu, 4),
            "first_infer_wall_ms": round(first_wall, 4),
            "formal_gpu": stats["inference"],
            "formal_wall": stats["inference_wall"],
            "formal_wall_total_ms": round(formal_wall * 1000.0, 3),
            "throughput_calls_per_s": round(
                backend.config.benchmark_iterations / (sum(wall_samples) / 1000.0), 4
            ) if wall_samples else 0.0,
            "gpu_memory": memory_stats,
            "denoise_step_calls": denoise_calls,
            "dtype_probe": dtype_probe,
        }
        for i, (g_ms, w_ms) in enumerate(zip(gpu_samples, wall_samples)):
            latency_rows.append({
                "group": group.name,
                "iteration": i + 1,
                "gpu_event_ms": round(g_ms, 4),
                "wall_ms": round(w_ms, 4),
            })
        print(json.dumps(summaries[group.name], indent=2, default=str))

        del backend
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (run_dir / "numerical_validation.json").write_text(json.dumps(numerical, indent=2))
    with (run_dir / "inference_latency.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["group", "iteration", "gpu_event_ms", "wall_ms"])
        writer.writeheader()
        writer.writerows(latency_rows)

    b0_name = groups[0].name
    b0 = summaries[b0_name]
    comparison = {}
    for name, summary in summaries.items():
        base_ms = b0["formal_gpu"]["mean_ms"]
        opt_ms = summary["formal_gpu"]["mean_ms"]
        base_mem = b0["gpu_memory"].get("peak_allocated_gib", 0)
        opt_mem = summary["gpu_memory"].get("peak_allocated_gib", 0)
        comparison[name] = {
            "mean_gpu_ms": opt_ms,
            "speedup_vs_b0": speedup(base_ms, opt_ms),
            "latency_reduction_pct": latency_reduction_pct(base_ms, opt_ms),
            "peak_allocated_gib": opt_mem,
            "memory_reduction_pct": memory_reduction_pct(base_mem, opt_mem),
        }
    (run_dir / "inference_summary.json").write_text(json.dumps({
        "environment": snap,
        "groups": summaries,
        "comparison": comparison,
    }, indent=2))
    (run_dir / "comparison.csv").write_text("")
    with (run_dir / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "group", "mean_gpu_ms", "speedup_vs_b0", "latency_reduction_pct",
            "peak_allocated_gib", "memory_reduction_pct",
        ])
        writer.writeheader()
        for name, row in comparison.items():
            writer.writerow({"group": name, **row})
    print("saved", run_dir)


if __name__ == "__main__":
    main()
