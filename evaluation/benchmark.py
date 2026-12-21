"""多任务自动化评测基线：任务成功率、推理性能与端到端性能。"""
from __future__ import annotations

import csv
import json
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml

from benchmark.timing import TimingStats
from evaluation.rollout import RolloutConfig, run_episode
from inference.pytorch_backend import PyTorchBackend, PyTorchBackendConfig
from policies.vla_policy import VLAPolicy
from simulation.libero_env import LiberoEnvConfig, LiberoTaskEnv


@dataclass
class BenchmarkConfig:
    suite: str
    task_ids: list[int]
    seeds: list[int]
    image_size: int
    max_steps: int
    model_path: Path
    results_dir: Path
    render_every: int = 1
    repo_id: str = ""
    n_action_steps: int = 50
    model_overrides: dict[str, Any] = field(default_factory=dict)
    rename_map: dict[str, str] = field(default_factory=dict)
    control_mode: str = "relative"
    num_steps_wait: int = 10
    precision: str = "fp32"
    num_denoising_steps: int = 10
    group_name: str = ""


def load_config(path: Path) -> BenchmarkConfig:
    cfg = yaml.safe_load(path.read_text())
    root = path.resolve().parents[1]
    model = cfg["model"]
    return BenchmarkConfig(
        suite=cfg["env"]["suite"],
        task_ids=list(cfg["env"]["task_ids"]),
        seeds=cfg["benchmark"]["seeds"],
        image_size=cfg["env"]["image_size"],
        max_steps=cfg["env"]["max_steps"],
        model_path=root / model["path"],
        results_dir=root / cfg["output"]["results_dir"],
        render_every=cfg["benchmark"]["render_every"],
        repo_id=model.get("repo_id", ""),
        n_action_steps=int(model.get("n_action_steps", 50)),
        model_overrides={
            k: v for k, v in model.items()
            if k in {"n_action_steps", "num_steps", "use_amp"}
        },
        rename_map=model.get("camera_rename", {}),
        control_mode=cfg["env"].get("control_mode", "relative"),
        num_steps_wait=cfg["env"].get("num_steps_wait", 10),
        precision=model.get("precision", "fp32"),
        num_denoising_steps=int(model.get("num_denoising_steps", 10)),
        group_name=cfg.get("_group_name", ""),
    )


def environment_snapshot() -> dict[str, Any]:
    snap: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        snap.update({
            "gpu": torch.cuda.get_device_name(0),
            "gpu_capability": list(torch.cuda.get_device_capability(0)),
            "gpu_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        })
    try:
        import lerobot
        snap["lerobot"] = getattr(lerobot, "__version__", "unknown")
    except Exception:
        snap["lerobot"] = "unavailable"
    try:
        import mujoco
        snap["mujoco"] = getattr(mujoco, "__version__", "unknown")
    except Exception:
        snap["mujoco"] = "unavailable"
    try:
        import robosuite
        snap["robosuite"] = getattr(robosuite, "__version__", "unknown")
    except Exception:
        snap["robosuite"] = "unavailable"
    snap["render"] = {"MUJOCO_GL": "egl", "EGL_PLATFORM": "surfaceless",
                      "GL_RENDERER": "Mesa llvmpipe (software)"}
    return snap


def _write_episode_csv(path: Path, episodes: list[dict[str, Any]]) -> None:
    fields = [
        "task_id", "seed", "success", "failure_type", "error", "steps",
        "sim_time_s", "wall_time_s", "action_frequency_hz", "reward",
        "model_calls", "cached_action_steps", "model_call_mean_ms", "model_call_p95_ms",
        "cached_action_mean_ms", "env_step_mean_ms", "video_frames",
        "total_wall_s", "cum_model_call_ms", "cum_cached_action_ms", "cum_env_step_ms",
        "cum_video_capture_ms", "cum_video_encode_ms",
    ]
    rows = []
    for e in episodes:
        rows.append({
            "task_id": e["task_id"], "seed": e["seed"], "success": e["success"],
            "failure_type": e["failure_type"] or "", "error": e["error"] or "",
            "steps": e["steps"], "sim_time_s": e["sim_time_s"],
            "wall_time_s": e["wall_time_s"], "action_frequency_hz": e["action_frequency_hz"],
            "reward": e["reward"], "model_calls": e["model_calls"],
            "cached_action_steps": e["cached_action_steps"],
            "model_call_mean_ms": e["model_call_ms"].get("mean_ms", 0),
            "model_call_p95_ms": e["model_call_ms"].get("p95_ms", 0),
            "cached_action_mean_ms": e["cached_action_ms"].get("mean_ms", 0),
            "env_step_mean_ms": e["env_step_ms"].get("mean_ms", 0),
            "video_frames": e["video_frames"],
            "total_wall_s": e.get("total_wall_s", e["wall_time_s"]),
            "cum_model_call_ms": e.get("cumulative_ms", {}).get("model_call", 0),
            "cum_cached_action_ms": e.get("cumulative_ms", {}).get("cached_action", 0),
            "cum_env_step_ms": e.get("cumulative_ms", {}).get("env_step", 0),
            "cum_video_capture_ms": e.get("cumulative_ms", {}).get("video_capture", 0),
            "cum_video_encode_ms": e.get("cumulative_ms", {}).get("video_encode", 0),
        })
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _env_config(config: BenchmarkConfig, task_id: int) -> LiberoEnvConfig:
    return LiberoEnvConfig(
        suite=config.suite, task_id=task_id, image_size=config.image_size,
        max_steps=config.max_steps, control_mode=config.control_mode,
        num_steps_wait=config.num_steps_wait,
    )


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    config.results_dir.mkdir(parents=True, exist_ok=True)
    snap = environment_snapshot()
    gpu = snap.get("gpu", "cpu")
    suffix = f"_{config.group_name}" if config.group_name else ""
    run_id = f"{Path(config.model_path).name}_{gpu.replace(' ', '_')}{suffix}"
    run_dir = config.results_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    backend = PyTorchBackend(PyTorchBackendConfig(
        model_path=config.model_path,
        task=config.suite,
        task_ids=tuple(config.task_ids),
        image_size=config.image_size,
        n_action_steps=config.n_action_steps,
        rename_map=config.rename_map,
        precision=config.precision,
        num_denoising_steps=config.num_denoising_steps,
        seed=config.seeds[0],
    ))
    load_info = backend.load_model(config.model_overrides)
    episodes: list[dict[str, Any]] = []
    per_task: dict[int, dict[str, Any]] = {}

    warm_env = LiberoTaskEnv(_env_config(config, config.task_ids[0]))
    warm_obs, _ = warm_env.reset(seed=config.seeds[0])
    warm_info = backend.warmup(warm_obs)
    warm_env.close()

    total_t0 = time.perf_counter()
    for task_id in config.task_ids:
        task_dir = run_dir / f"task_{task_id}"
        task_episodes: list[dict[str, Any]] = []
        for i, seed in enumerate(config.seeds):
            env = LiberoTaskEnv(_env_config(config, task_id))
            policy = VLAPolicy(backend)
            ep_dir = task_dir / f"episode_{i:02d}"
            result = run_episode(env, policy, RolloutConfig(
                task_id=task_id, seed=seed, max_steps=config.max_steps,
                save_video=True, video_every=config.render_every,
            ), ep_dir)
            if result["success"]:
                (task_dir / f"episode_{i:02d}_SUCCESS").mkdir(exist_ok=True)
                (task_dir / f"episode_{i:02d}_SUCCESS" / "result.json").write_text(
                    json.dumps(result, indent=2, default=str))
            env.close()
            task_episodes.append(result)
            episodes.append(result)
            print(f"task={task_id} seed={seed} success={result['success']} "
                  f"steps={result['steps']} wall={result['wall_time_s']}s "
                  f"failure={result['failure_type']}", flush=True)
        succeeded = sum(e["success"] for e in task_episodes)
        per_task[str(task_id)] = {
            "episodes": len(task_episodes), "successes": succeeded,
            "success_rate": round(succeeded / len(task_episodes), 4),
            "mean_steps": round(sum(e["steps"] for e in task_episodes) / len(task_episodes), 2),
            "mean_wall_s": round(sum(e["wall_time_s"] for e in task_episodes) / len(task_episodes), 3),
            "timeouts": sum(e["failure_type"] == "max_steps_timeout" for e in task_episodes),
            "exceptions": sum(e["failure_type"] == "runtime_exception" for e in task_episodes),
            "failure_types": sorted({e["failure_type"] for e in task_episodes if e["failure_type"]}),
        }
    total_wall = time.perf_counter() - total_t0

    backend_stats = backend.get_stats()
    summary = {
        "run_id": run_id,
        "environment": snap,
        "config": {
            "suite": config.suite, "task_ids": config.task_ids,
            "seeds": config.seeds, "image_size": config.image_size,
            "max_steps": config.max_steps, "n_action_steps": config.n_action_steps,
            "control_mode": config.control_mode, "repo_id": config.repo_id,
            "precision": config.precision,
            "num_denoising_steps": config.num_denoising_steps,
            "group_name": config.group_name,
        },
        "model_load": load_info,
        "warmup": warm_info,
        "per_task": per_task,
        "overall": {
            "episodes": len(episodes),
            "successes": sum(e["success"] for e in episodes),
            "success_rate": round(sum(e["success"] for e in episodes) / len(episodes), 4),
            "mean_steps": round(sum(e["steps"] for e in episodes) / len(episodes), 2),
            "timeouts": sum(e["failure_type"] == "max_steps_timeout" for e in episodes),
            "exceptions": sum(e["failure_type"] == "runtime_exception" for e in episodes),
            "total_wall_s": round(total_wall, 3),
        },
        "inference": backend_stats,
        "end_to_end": {
            "model_call_ms": TimingStats(
                [e["model_call_ms"].get("mean_ms", 0) for e in episodes]).summary(),
            "cached_action_ms": TimingStats(
                [e["cached_action_ms"].get("mean_ms", 0) for e in episodes]).summary(),
            "env_step_ms": TimingStats(
                [e["env_step_ms"].get("mean_ms", 0) for e in episodes]).summary(),
            "episode_wall_ms": TimingStats(
                [e["wall_time_s"] * 1000.0 for e in episodes]).summary(),
            "action_frequency_hz": {
                "count": len(episodes),
                "mean": round(sum(e["action_frequency_hz"] for e in episodes) / len(episodes), 3),
                "min": round(min(e["action_frequency_hz"] for e in episodes), 3),
                "max": round(max(e["action_frequency_hz"] for e in episodes), 3),
            },
            "cumulative_ms": {
                "model_call": round(sum(e.get("cumulative_ms", {}).get("model_call", 0)
                                        for e in episodes), 3),
                "cached_action": round(sum(e.get("cumulative_ms", {}).get("cached_action", 0)
                                           for e in episodes), 3),
                "env_step": round(sum(e.get("cumulative_ms", {}).get("env_step", 0)
                                      for e in episodes), 3),
                "video_capture": round(sum(e.get("cumulative_ms", {}).get("video_capture", 0)
                                           for e in episodes), 3),
                "video_encode": round(sum(e.get("cumulative_ms", {}).get("video_encode", 0)
                                          for e in episodes), 3),
                "total_wall": round(sum(e.get("total_wall_s", e["wall_time_s"]) * 1000.0
                                        for e in episodes), 3),
            },
        },
    }
    cum = summary["end_to_end"]["cumulative_ms"]
    total = cum["total_wall"]
    summary["end_to_end"]["cumulative_share_pct"] = {
        k: round(v / total * 100.0, 3) if total > 0 else 0.0
        for k, v in cum.items() if k != "total_wall"
    }
    _write_episode_csv(run_dir / "episodes.csv", episodes)
    (run_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (run_dir / "inference_stats.json").write_text(json.dumps(backend_stats, indent=2, default=str))
    (run_dir / "environment_snapshot.json").write_text(json.dumps(snap, indent=2, default=str))
    failures = [e for e in episodes if not e["success"]]
    (run_dir / "failures.json").write_text(json.dumps(failures, indent=2, default=str))
    return summary
