"""单任务闭环验证：一个 LIBERO-Spatial 任务 + SmolVLA 模型。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.rollout import RolloutConfig, run_episode
from inference.pytorch_backend import PyTorchBackend, PyTorchBackendConfig
from policies.vla_policy import VLAPolicy
from simulation.libero_env import LiberoEnvConfig, LiberoTaskEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=280)
    parser.add_argument("--control-mode", default="relative",
                        choices=["relative", "absolute"])
    parser.add_argument("--config", default=str(ROOT / "configs" / "phase2.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    out = ROOT / cfg["output"]["results_dir"] / "single_task_n10_seeded"
    out.mkdir(parents=True, exist_ok=True)
    n_action_steps = int(cfg["model"].get("n_action_steps", 50))
    backend = PyTorchBackend(PyTorchBackendConfig(
        model_path=ROOT / cfg["model"]["path"],
        task=cfg["env"]["suite"], task_ids=(args.task_id,),
        image_size=cfg["env"]["image_size"],
        n_action_steps=n_action_steps,
        rename_map=cfg["model"].get("camera_rename", {}),
        seed=args.seed,
    ))
    overrides = {
        k: v for k, v in cfg["model"].items()
        if k in {"n_action_steps", "num_steps", "use_amp"}
    }
    load_info = backend.load_model(overrides)
    env = LiberoTaskEnv(LiberoEnvConfig(
        suite=cfg["env"]["suite"], task_id=args.task_id,
        image_size=cfg["env"]["image_size"], max_steps=args.max_steps,
        control_mode=args.control_mode,
    ))
    warm_obs, _ = env.reset(seed=args.seed)
    warm_info = backend.warmup(warm_obs)
    result = run_episode(
        env, VLAPolicy(backend),
        RolloutConfig(task_id=args.task_id, seed=args.seed, max_steps=args.max_steps,
                      save_video=True, video_every=1),
        out,
    )
    env.close()
    report = {"load": load_info, "warmup": warm_info, "episode": result,
              "backend": backend.get_stats()}
    (out / "single_task_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
