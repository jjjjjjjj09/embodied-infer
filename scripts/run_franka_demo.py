"""Franka Panda 无窗口仿真演示：位置控制、夹爪、末端位姿读取、数据记录与视频输出。"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import imageio
import imageio_ffmpeg
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.metrics import summarize_records
from policies.sine_policy import SinePolicyConfig, SinePositionPolicy
from simulation.franka import FrankaPanda
from simulation.mujoco_sim import MujocoSimulation, SimulationConfig
from simulation.rendering import RenderConfig

os.environ.setdefault("IMAGEIO_FFMPEG_EXE", imageio_ffmpeg.get_ffmpeg_exe())


def flatten_record(r: dict) -> dict:
    row = {
        "sim_time": r["sim_time"],
        "step_ms": r["step_ms"],
        "render_ms": r["render_ms"] if r["render_ms"] is not None else "",
    }
    for key in ("joint_angles", "joint_velocities", "ee_position", "ee_quaternion",
                "gripper_joint_positions", "command_arm"):
        for i, value in enumerate(r[key]):
            row[f"{key}_{i}"] = value
    row["command_gripper_amount"] = r["command_gripper_amount"]
    row["command_gripper_ctrl"] = r["command_gripper_ctrl"]
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "phase1.yaml"))
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    out_dir = ROOT / cfg["output"]["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    rc = cfg["render"]
    sim = MujocoSimulation(SimulationConfig(
        model_path=ROOT / cfg["model"]["scene"],
        render=RenderConfig(
            backend=rc["backend"], egl_platform=rc["egl_platform"],
            width=rc["width"], height=rc["height"], camera=rc["camera"],
        ),
    ))
    robot = FrankaPanda(sim)
    policy = SinePositionPolicy(
        robot.home_qpos(),
        SinePolicyConfig(
            amplitude=cfg["policy"]["amplitude"],
            frequency=cfg["policy"]["frequency"],
            gripper_cycle_s=cfg["policy"]["gripper_cycle_s"],
        ),
    )

    dt = float(sim.model.opt.timestep)
    render_every = int(cfg["simulation"]["render_every"])
    n_steps = int(cfg["simulation"]["duration_s"] / dt)
    video_fps = round(1.0 / (dt * render_every))
    records: list[dict] = []
    frames: list = []

    try:
        for i in range(n_steps):
            action = policy.act(sim.time)
            arm_cmd = robot.set_arm_position(action.arm_qpos)
            gripper_ctrl = robot.set_gripper(action.gripper)
            sim.step()
            pos, quat = robot.ee_pose()
            record = {
                "sim_time": round(sim.time, 6),
                "joint_angles": robot.joint_angles().tolist(),
                "joint_velocities": robot.joint_velocities().tolist(),
                "ee_position": pos.tolist(),
                "ee_quaternion": quat.tolist(),
                "gripper_joint_positions": robot.gripper_joint_positions().tolist(),
                "command_arm": arm_cmd.tolist(),
                "command_gripper_amount": action.gripper,
                "command_gripper_ctrl": gripper_ctrl,
                "step_ms": sim.step_times[-1],
                "render_ms": None,
            }
            if i % render_every == 0 and len(frames) < 400:
                image = sim.render()
                record["render_ms"] = sim.render_times[-1]
                frames.append(image)
                if len(frames) <= 3:
                    imageio.imwrite(out_dir / f"franka_frame_{len(frames) - 1:04d}.png", image)
            records.append(record)

        csv_path = out_dir / "franka_demo_records.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(flatten_record(records[0]).keys()))
            writer.writeheader()
            writer.writerows(flatten_record(r) for r in records)

        video_path = out_dir / "franka_motion.mp4"
        writer = imageio.get_writer(
            str(video_path), fps=video_fps, codec="libx264",
            output_params=["-pix_fmt", "yuv420p", "-crf", "18"],
        )
        for frame in frames:
            writer.append_data(frame)
        writer.close()

        summary = summarize_records(records)
        summary.update({
            "model": str(cfg["model"]["scene"]),
            "render_env": sim.env,
            "render_backend": "EGL surfaceless (Mesa software)",
            "model_timestep_s": dt,
            "video_frames": len(frames),
            "video_fps": video_fps,
            "video_path": str(video_path.relative_to(ROOT)),
            "csv_path": str(csv_path.relative_to(ROOT)),
            "joint_names": robot.joint_names,
            "arm_joint_names": [f"joint{i}" for i in range(1, 8)],
            "arm_ctrl_ranges": robot.arm_ctrl_ranges.tolist(),
            "gripper_ctrl_range": list(robot.gripper_ctrl_range),
        })
        (out_dir / "franka_demo_summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
    finally:
        sim.close()


if __name__ == "__main__":
    main()
