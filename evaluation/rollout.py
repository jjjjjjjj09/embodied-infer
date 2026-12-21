"""模型驱动的机器人闭环 rollout。

流程：初始化环境 → 获取观测 → 策略推理 → 动作适配 → 执行 → 新观测 → 成功/失败判定。
"""
from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio
import numpy as np

from benchmark.timing import TimingStats
from policies.vla_policy import VLAPolicy


@dataclass
class RolloutConfig:
    task_id: int
    seed: int
    max_steps: int
    video_fps: int = 20
    save_video: bool = True
    video_every: int = 2
    failure_type: str | None = None


def run_episode(env, policy: VLAPolicy, config: RolloutConfig, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    policy.reset()
    obs, info = env.reset(seed=config.seed)
    records: list[dict[str, Any]] = []
    frames: list[np.ndarray] = []
    video_capture_ms = 0.0
    wall_start = time.perf_counter()
    success = False
    failure_type: str | None = None
    error: str | None = None
    step = 0

    try:
        for step in range(1, config.max_steps + 1):
            t0 = time.perf_counter()
            action = policy.act(obs)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            obs, reward, terminated, truncated, info = env.step(action)
            env_ms = (time.perf_counter() - t0) * 1000.0
            if config.save_video and step % config.video_every == 0:
                t_video = time.perf_counter()
                frames.append(env.render_image().copy())
                video_capture_ms += (time.perf_counter() - t_video) * 1000.0
            records.append({
                "task_id": config.task_id,
                "seed": config.seed,
                "step": step,
                "sim_time": round(step * env.sim_timestep, 5),
                "reward": reward,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "success": bool(info.get("is_success", False)),
                "action": action.tolist(),
                "policy_ms": round(infer_ms, 4),
                "model_called": bool(policy.last_call_was_inference),
                "env_step_ms": round(env_ms, 4),
                "queued_actions": policy.queued_actions,
            })
            if terminated or info.get("is_success", False):
                success = True
                break
        if not success:
            failure_type = config.failure_type or "max_steps_timeout"
    except Exception as exc:  # 捕获单回合异常，保证评测继续
        error = f"{type(exc).__name__}: {exc}"
        failure_type = "runtime_exception"
    finally:
        wall_s = time.perf_counter() - wall_start

    video_encode_ms = 0.0
    total_wall_s = wall_s
    if config.save_video and frames:
        video_path = out_dir / "episode.mp4"
        t_encode = time.perf_counter()
        writer = imageio.get_writer(
            str(video_path), fps=config.video_fps, codec="libx264",
            output_params=["-pix_fmt", "yuv420p", "-crf", "18"],
        )
        for frame in frames:
            writer.append_data(frame)
        writer.close()
        video_encode_ms = (time.perf_counter() - t_encode) * 1000.0
        total_wall_s = time.perf_counter() - wall_start
    else:
        video_path = None

    csv_path = out_dir / "steps.csv"
    if records:
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

    return {
        "task_id": config.task_id,
        "seed": config.seed,
        "success": success,
        "failure_type": failure_type,
        "error": error,
        "steps": len(records),
        "sim_time_s": round(len(records) * env.sim_timestep, 4),
        "wall_time_s": round(wall_s, 3),
        "total_wall_s": round(total_wall_s, 3),
        "action_frequency_hz": round(len(records) / wall_s, 3) if wall_s > 0 else 0,
        "reward": float(records[-1]["reward"]) if records else 0.0,
        "policy_ms": TimingStats([r["policy_ms"] for r in records]).summary(),
        "model_calls": sum(r["model_called"] for r in records),
        "cached_action_steps": sum(not r["model_called"] for r in records),
        "model_call_ms": TimingStats(
            [r["policy_ms"] for r in records if r["model_called"]]
        ).summary(),
        "cached_action_ms": TimingStats(
            [r["policy_ms"] for r in records if not r["model_called"]]
        ).summary(),
        "env_step_ms": TimingStats([r["env_step_ms"] for r in records]).summary(),
        "cumulative_ms": {
            "policy": round(sum(r["policy_ms"] for r in records), 3),
            "model_call": round(
                sum(r["policy_ms"] for r in records if r["model_called"]), 3),
            "cached_action": round(
                sum(r["policy_ms"] for r in records if not r["model_called"]), 3),
            "env_step": round(sum(r["env_step_ms"] for r in records), 3),
            "video_capture": round(video_capture_ms, 3),
            "video_encode": round(video_encode_ms, 3),
        },
        "video_frames": len(frames),
        "video_path": str(video_path.relative_to(out_dir.parents[1])) if video_path else None,
        "steps_csv": str(csv_path.relative_to(out_dir.parents[1])) if records else None,
    }
