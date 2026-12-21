"""仿真与评测统计汇总。"""
from __future__ import annotations

import numpy as np

from benchmark.timing import TimingStats


def summarize_benchmark(episodes: list[dict]) -> dict:
    """汇总多回合评测指标。"""
    if not episodes:
        return {"episodes": 0}
    successes = sum(bool(e.get("success")) for e in episodes)
    steps = [int(e.get("steps", 0)) for e in episodes]
    wall = [float(e.get("wall_time_s", 0.0)) for e in episodes]
    timeouts = sum(e.get("failure_type") == "max_steps_timeout" for e in episodes)
    exceptions = sum(e.get("failure_type") == "runtime_exception" for e in episodes)
    return {
        "episodes": len(episodes),
        "successes": successes,
        "success_rate": round(successes / len(episodes), 4),
        "mean_steps": round(float(np.mean(steps)), 2),
        "mean_wall_s": round(float(np.mean(wall)), 3),
        "timeouts": timeouts,
        "exceptions": exceptions,
    }


def summarize_records(records: list[dict]) -> dict:
    """records 为逐控制步的字典列表，返回关键统计量。"""
    if not records:
        return {"steps": 0}
    sim_t = np.array([r["sim_time"] for r in records])
    q = np.array([r["joint_angles"] for r in records])
    v = np.array([r["joint_velocities"] for r in records])
    ee = np.array([r["ee_position"] for r in records])
    step_ms = TimingStats([r["step_ms"] for r in records]).summary()
    render_ms = TimingStats(
        [r["render_ms"] for r in records if r.get("render_ms") is not None]
    ).summary()
    return {
        "steps": len(records),
        "sim_time_start": round(float(sim_t[0]), 4),
        "sim_time_end": round(float(sim_t[-1]), 4),
        "joint_angle_min": np.round(q.min(axis=0), 5).tolist(),
        "joint_angle_max": np.round(q.max(axis=0), 5).tolist(),
        "joint_velocity_abs_max": np.round(np.abs(v).max(axis=0), 5).tolist(),
        "ee_position_start": np.round(ee[0], 5).tolist(),
        "ee_position_end": np.round(ee[-1], 5).tolist(),
        "step_timing": step_ms,
        "render_timing": render_ms,
    }
