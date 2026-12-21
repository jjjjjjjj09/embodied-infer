"""Day9：可切换视觉前端的 LIBERO 闭环评测。

只替换 vision_model + connector；SmolVLA 主体、动作适配与成功判定复用现有代码。
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.rollout import RolloutConfig, run_episode
from inference.onnx.vision_policy_adapter import VisionPolicyBackend, VisionPolicyBackendConfig
from policies.vla_policy import VLAPolicy
from simulation.libero_env import LiberoEnvConfig, LiberoTaskEnv


GROUP_NAMES = {
    "pytorch": "A_pytorch",
    "onnx_fp32": "B_onnx_fp32",
    "onnx_fp16": "C_onnx_fp16",
}


def safe_name(value: Any) -> str:
    return str(value).replace(" ", "_")


def action_checks_from_csv(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"available": False}
    dim_bad = 0
    nan_inf = 0
    clipped_detected = 0
    count = 0
    with path.open() as f:
        for row in csv.DictReader(f):
            arr = np.asarray(json.loads(row["action"]), dtype=np.float64)
            count += 1
            if arr.ndim != 1 or arr.shape[0] != 7:
                dim_bad += 1
            if not np.isfinite(arr).all():
                nan_inf += 1
            if np.abs(arr).max() > 1.0001:
                clipped_detected += 1
    return {
        "available": True,
        "actions": count,
        "dimension_mismatch": dim_bad,
        "nan_inf": nan_inf,
        "out_of_range_after_adapter": clipped_detected,
    }


def visual_probe(backend: VisionPolicyBackend, out_dir: Path) -> dict[str, Any]:
    probe_dir = out_dir / "numerical"
    probe_dir.mkdir(parents=True, exist_ok=True)
    env = LiberoTaskEnv(LiberoEnvConfig(
        suite="libero_spatial", task_id=8, image_size=256, max_steps=10,
        control_mode="relative", num_steps_wait=10,
    ))
    try:
        obs, _ = env.reset(seed=1000)
        batch = backend.preprocess(obs)
        images, masks = backend.policy.prepare_images(batch)
        if not images:
            raise RuntimeError("no prepared images")
        with torch.inference_mode():
            native = backend.native_embed_image(images[0])
            deployed = backend.policy.model.vlm_with_expert.embed_image(images[0])
        native_np = native.detach().float().cpu().numpy().copy()
        deployed_np = deployed.detach().float().cpu().numpy().copy()
        np.save(probe_dir / "native_visual.npy", native_np)
        np.save(probe_dir / "deployed_visual.npy", deployed_np)
        np.save(probe_dir / "pixel_values.npy", images[0].detach().float().cpu().numpy().copy())
        diff = np.abs(native_np.astype(np.float64) - deployed_np.astype(np.float64))
        denom = np.linalg.norm(native_np) * np.linalg.norm(deployed_np)
        result = {
            "native_dtype": str(native.dtype),
            "deployed_dtype": str(deployed.dtype),
            "native_shape": list(native_np.shape),
            "deployed_shape": list(deployed_np.shape),
            "mask_shape": list(masks[0].shape),
            "mask_all_true": bool(masks[0].all()),
            "max_abs_error": float(diff.max()),
            "mean_abs_error": float(diff.mean()),
            "cosine_similarity": float(np.dot(native_np.ravel(), deployed_np.ravel()) / denom) if denom else 0.0,
            "native_has_nan": bool(np.isnan(native_np).any()),
            "native_has_inf": bool(np.isinf(native_np).any()),
            "deployed_has_nan": bool(np.isnan(deployed_np).any()),
            "deployed_has_inf": bool(np.isinf(deployed_np).any()),
            "native_file": str(probe_dir / "native_visual.npy"),
            "deployed_file": str(probe_dir / "deployed_visual.npy"),
        }
        return result
    finally:
        env.close()


def environment_snapshot(mode: str) -> dict[str, Any]:
    snap: dict[str, Any] = {
        "python": sys.executable,
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "vision_backend": mode,
        "python_path_bridge": [
            str(ROOT / ".venv-vla/lib/python3.11/site-packages"),
            str(ROOT / "third_party/LIBERO"),
        ],
    }
    if torch.cuda.is_available():
        snap.update({
            "gpu": torch.cuda.get_device_name(0),
            "gpu_capability": list(torch.cuda.get_device_capability(0)),
            "gpu_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        })
    for name in ("lerobot", "mujoco", "robosuite", "onnxruntime"):
        try:
            module = __import__(name)
            snap[name] = getattr(module, "__version__", "unknown")
            if name == "onnxruntime":
                snap["onnxruntime_file"] = module.__file__
                snap["providers"] = module.get_available_providers()
        except Exception as exc:
            snap[name] = f"unavailable: {type(exc).__name__}: {exc}"
    snap["nvidia_smi"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
         "--format=csv,noheader,nounits"], text=True,
    ).strip()
    return snap


def episode_csv_fields() -> list[str]:
    return [
        "group", "task_id", "seed", "success", "failure_type", "error", "steps",
        "sim_time_s", "wall_time_s", "total_wall_s", "reward", "model_calls",
        "cached_action_steps", "model_call_mean_ms", "model_call_p95_ms",
        "policy_mean_ms", "env_step_mean_ms", "action_dim_mismatch",
        "action_nan_inf", "action_out_of_range", "adapter_rejected",
        "video_path", "steps_csv",
    ]


def write_episodes_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=episode_csv_fields())
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/phase3_day9.yaml"))
    parser.add_argument("--mode", choices=sorted(GROUP_NAMES), required=True)
    parser.add_argument("--scope", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--results-root", default=str(ROOT / "results/phase3/onnx/closed_loop/Tesla_T4_Day9"))
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    group = GROUP_NAMES[args.mode]
    results_root = Path(args.results_root)
    scope_name = "single_task" if args.scope == "smoke" else "full_multitask"
    out_dir = results_root / group / scope_name
    videos_dir = out_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    task_ids = [8] if args.scope == "smoke" else list(cfg["env"]["task_ids"])
    seeds = [1000] if args.scope == "smoke" else list(cfg["benchmark"]["seeds"])
    max_steps = int(cfg["env"]["max_steps"])
    model_cfg = cfg["model"]
    backend = VisionPolicyBackend(VisionPolicyBackendConfig(
        model_path=ROOT / model_cfg["path"],
        task=cfg["env"]["suite"],
        task_ids=tuple(task_ids),
        image_size=int(cfg["env"]["image_size"]),
        device=model_cfg.get("device", "cuda"),
        n_action_steps=int(model_cfg["n_action_steps"]),
        rename_map=model_cfg.get("camera_rename", {}),
        precision=model_cfg.get("precision", "fp16"),
        num_denoising_steps=int(model_cfg["num_denoising_steps"]),
        benchmark_iterations=50,
        warmup_iterations=5,
        vision_backend=args.mode,
    ))

    snap = environment_snapshot(args.mode)
    (out_dir / "environment_snapshot.json").write_text(json.dumps(snap, indent=2))

    print(f"[{group}] loading policy...", flush=True)
    load_info = backend.load_model({
        "n_action_steps": int(model_cfg["n_action_steps"]),
        "num_steps": int(model_cfg["num_denoising_steps"]),
    })
    print(f"[{group}] visual probe...", flush=True)
    numerical = visual_probe(backend, out_dir)
    (out_dir / "numerical_validation.json").write_text(json.dumps({
        "reference": "native PyTorch vision frontend on same real observation",
        "comparison": numerical,
    }, indent=2, default=str))

    from lerobot.utils.random_utils import set_seed

    warm_env = LiberoTaskEnv(LiberoEnvConfig(
        suite=cfg["env"]["suite"], task_id=8, image_size=int(cfg["env"]["image_size"]),
        max_steps=max_steps, control_mode=cfg["env"].get("control_mode", "relative"),
        num_steps_wait=int(cfg["env"].get("num_steps_wait", 10)),
    ))
    warm_obs, _ = warm_env.reset(seed=1000)
    warm_info = backend.warmup(warm_obs)
    warm_env.close()
    backend.reset_stats()

    rows: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    per_task: dict[str, Any] = {}
    t0 = time.perf_counter()
    for task_id in task_ids:
        task_eps: list[dict[str, Any]] = []
        for i, seed in enumerate(seeds):
            set_seed(int(seed))
            env = LiberoTaskEnv(LiberoEnvConfig(
                suite=cfg["env"]["suite"], task_id=task_id,
                image_size=int(cfg["env"]["image_size"]), max_steps=max_steps,
                control_mode=cfg["env"].get("control_mode", "relative"),
                num_steps_wait=int(cfg["env"].get("num_steps_wait", 10)),
            ))
            policy = VLAPolicy(backend)
            ep_dir = videos_dir / f"task_{task_id}" / f"episode_{i:02d}"
            adapter = backend.action_adapter
            adapter_rejected_before = adapter.stats.rejected if adapter else 0
            result = run_episode(env, policy, RolloutConfig(
                task_id=task_id, seed=seed, max_steps=max_steps,
                save_video=True, video_every=int(cfg["benchmark"]["render_every"]),
            ), ep_dir)
            env.close()
            checks = action_checks_from_csv(ep_dir / "steps.csv")
            adapter_rejected = (adapter.stats.rejected - adapter_rejected_before) if adapter else 0
            result["action_checks"] = checks
            result["adapter_rejected"] = adapter_rejected
            result["group"] = group
            task_eps.append(result)
            episodes.append(result)
            rows.append({
                "group": group, "task_id": task_id, "seed": seed,
                "success": result["success"], "failure_type": result["failure_type"] or "",
                "error": result["error"] or "", "steps": result["steps"],
                "sim_time_s": result["sim_time_s"], "wall_time_s": result["wall_time_s"],
                "total_wall_s": result["total_wall_s"], "reward": result["reward"],
                "model_calls": result["model_calls"],
                "cached_action_steps": result["cached_action_steps"],
                "model_call_mean_ms": result["model_call_ms"].get("mean_ms", 0),
                "model_call_p95_ms": result["model_call_ms"].get("p95_ms", 0),
                "policy_mean_ms": result["policy_ms"].get("mean_ms", 0),
                "env_step_mean_ms": result["env_step_ms"].get("mean_ms", 0),
                "action_dim_mismatch": checks.get("dimension_mismatch", 0),
                "action_nan_inf": checks.get("nan_inf", 0),
                "action_out_of_range": checks.get("out_of_range_after_adapter", 0),
                "adapter_rejected": adapter_rejected,
                "video_path": result["video_path"] or "", "steps_csv": result["steps_csv"] or "",
            })
            print(f"[{group}] task={task_id} seed={seed} success={result['success']} "
                  f"steps={result['steps']} failure={result['failure_type']} "
                  f"rejected={adapter_rejected}", flush=True)
        successes = sum(e["success"] for e in task_eps)
        per_task[str(task_id)] = {
            "episodes": len(task_eps), "successes": successes,
            "success_rate": round(successes / len(task_eps), 4),
            "mean_steps": round(sum(e["steps"] for e in task_eps) / len(task_eps), 2),
            "timeouts": sum(e["failure_type"] == "max_steps_timeout" for e in task_eps),
            "exceptions": sum(e["failure_type"] == "runtime_exception" for e in task_eps),
        }
    total_wall = time.perf_counter() - t0

    backend_stats = backend.get_stats()
    successes = sum(e["success"] for e in episodes)
    summary = {
        "group": group,
        "mode": args.mode,
        "scope": args.scope,
        "environment": snap,
        "config": {
            "task_ids": task_ids, "seeds": seeds, "max_steps": max_steps,
            "n_action_steps": int(model_cfg["n_action_steps"]),
            "num_denoising_steps": int(model_cfg["num_denoising_steps"]),
            "control_mode": cfg["env"].get("control_mode", "relative"),
            "precision": model_cfg.get("precision", "fp16"),
        },
        "model_load": load_info,
        "warmup": warm_info,
        "numerical_validation": numerical,
        "per_task": per_task,
        "overall": {
            "episodes": len(episodes), "successes": successes,
            "success_rate": round(successes / len(episodes), 4),
            "mean_steps": round(sum(e["steps"] for e in episodes) / len(episodes), 2),
            "timeouts": sum(e["failure_type"] == "max_steps_timeout" for e in episodes),
            "exceptions": sum(e["failure_type"] == "runtime_exception" for e in episodes),
            "total_eval_s": round(total_wall, 3),
            "adapter_rejected": sum(e.get("adapter_rejected", 0) for e in episodes),
            "action_dim_mismatch": sum(e["action_checks"].get("dimension_mismatch", 0) for e in episodes),
            "action_nan_inf": sum(e["action_checks"].get("nan_inf", 0) for e in episodes),
        },
        "inference": backend_stats,
        "end_to_end": {
            "model_call_mean_ms": round(float(np.mean([
                e["model_call_ms"].get("mean_ms", 0) for e in episodes])), 3) if episodes else 0,
            "model_call_p95_ms": round(float(np.mean([
                e["model_call_ms"].get("p95_ms", 0) for e in episodes])), 3) if episodes else 0,
            "episode_wall_mean_s": round(float(np.mean([
                e["wall_time_s"] for e in episodes])), 3) if episodes else 0,
            "env_step_mean_ms": round(float(np.mean([
                e["env_step_ms"].get("mean_ms", 0) for e in episodes])), 3) if episodes else 0,
        },
    }
    write_episodes_csv(out_dir / "episodes.csv", rows)
    (out_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out_dir / "inference_stats.json").write_text(json.dumps(backend_stats, indent=2, default=str))
    failures = [e for e in episodes if not e["success"]]
    (out_dir / "failures.json").write_text(json.dumps(failures, indent=2, default=str))
    backend.close()
    print(json.dumps(summary["overall"], indent=2))
    print(json.dumps(summary["end_to_end"], indent=2))


if __name__ == "__main__":
    main()
