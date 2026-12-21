"""LIBERO 任务环境封装：无窗口、语言指令、图像、本体状态与成功判定。"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LIBERO_REPO = ROOT / "third_party" / "LIBERO"

# 必须在 import libero / robosuite 前设置。
os.environ.setdefault("LIBERO_CONFIG_PATH", str(ROOT / "configs" / "libero"))
os.environ["MUJOCO_GL"] = "egl"
os.environ["EGL_PLATFORM"] = "surfaceless"
os.environ.pop("DISPLAY", None)
if str(LIBERO_REPO) not in sys.path:
    sys.path.insert(0, str(LIBERO_REPO))

import numpy as np
import torch

from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv

from lerobot.envs.libero import (
    ACTION_DIM,
    TASK_SUITE_MAX_STEPS,
    get_libero_dummy_action,
    get_task_init_states,
)
from lerobot.envs.utils import preprocess_observation
from lerobot.processor.env_processor import LiberoProcessorStep


@dataclass
class LiberoEnvConfig:
    suite: str = "libero_spatial"
    task_id: int = 8
    image_size: int = 256
    max_steps: int | None = None
    control_mode: str = "relative"
    num_steps_wait: int = 10


class LiberoTaskEnv:
    """单任务 LIBERO 环境，直接基于官方 OffScreenRenderEnv。"""

    def __init__(self, config: LiberoEnvConfig):
        self.config = config
        suites = benchmark.get_benchmark_dict()
        if config.suite not in suites:
            raise ValueError(f"未知 LIBERO suite: {config.suite}")
        self.suite = suites[config.suite]()
        if not 0 <= config.task_id < len(self.suite.tasks):
            raise ValueError(f"task_id {config.task_id} 超出范围")
        self.task = self.suite.get_task(config.task_id)
        self.task_id = config.task_id
        self.suite_name = config.suite
        self.task_name = self.task.name
        self.task_description = self.task.language
        self.max_steps = config.max_steps or TASK_SUITE_MAX_STEPS.get(config.suite, 280)
        self._init_states = get_task_init_states(self.suite, config.task_id)
        self._init_state_id = 0
        self._env = OffScreenRenderEnv(
            bddl_file_name=self._bddl_path(),
            camera_heights=config.image_size,
            camera_widths=config.image_size,
        )
        self._processor = LiberoProcessorStep()
        self._env.reset()
        self._episode_step = 0
        self.last_rgb = None
        sim = getattr(self._env, "sim", None)
        if sim is not None and hasattr(sim, "model"):
            self.sim_timestep = float(sim.model.opt.timestep)
        elif hasattr(self._env, "model"):
            self.sim_timestep = float(self._env.model.opt.timestep)
        else:
            self.sim_timestep = 1.0 / 60.0

    def _bddl_path(self) -> str:
        from libero.libero import get_libero_path
        return os.path.join(
            get_libero_path("bddl_files"), self.task.problem_folder, self.task.bddl_file
        )

    def reset(self, seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        if seed is not None:
            self._init_state_id = int(seed) % len(self._init_states)
            self.seed = int(seed)
        self._env.seed(seed)
        raw = self._env.reset()
        raw = self._env.set_init_state(self._init_states[self._init_state_id])
        for _ in range(self.config.num_steps_wait):
            raw, _, _, _ = self._env.step(get_libero_dummy_action())
        for robot in self._env.robots:
            robot.controller.use_delta = self.config.control_mode == "relative"
        self._init_state_id += 1
        self._episode_step = 0
        self.last_rgb = np.asarray(raw["agentview_image"])[::-1, ::-1].copy()
        # 使用官方格式转换（eef pos + axis-angle + gripper qpos，图像翻转 180°）。
        structured = {
            "pixels": {"image": raw["agentview_image"], "image2": raw["robot0_eye_in_hand_image"]},
            "robot_state": {
                "eef": {"pos": raw["robot0_eef_pos"], "quat": raw["robot0_eef_quat"]},
                "gripper": {"qpos": raw["robot0_gripper_qpos"], "qvel": raw["robot0_gripper_qvel"]},
            },
        }
        processed = preprocess_observation(structured)
        processed["observation.robot_state"] = {
            "eef": {
                "pos": torch.as_tensor(raw["robot0_eef_pos"], dtype=torch.float32).unsqueeze(0),
                "quat": torch.as_tensor(raw["robot0_eef_quat"], dtype=torch.float32).unsqueeze(0),
            },
            "gripper": {
                "qpos": torch.as_tensor(raw["robot0_gripper_qpos"], dtype=torch.float32).unsqueeze(0),
                "qvel": torch.as_tensor(raw["robot0_gripper_qvel"], dtype=torch.float32).unsqueeze(0),
            },
        }
        obs = self._processor.observation(processed)
        obs["task"] = [self.task_description]
        return obs, {"is_success": False}

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32)
        if action.ndim != 1 or action.size != ACTION_DIM:
            raise ValueError(f"动作维度应为 {ACTION_DIM}，实际 {action.shape}")
        if not np.all(np.isfinite(action)) or np.max(np.abs(action)) > 1.0001:
            raise ValueError(f"动作必须有限且在 [-1,1]，实际 min={action.min()} max={action.max()}")
        raw, reward, done, info = self._env.step(action)
        success = bool(self._env.check_success())
        terminated = bool(done) or success
        self._episode_step += 1
        truncated = self._episode_step >= self.max_steps
        self.last_rgb = np.asarray(raw["agentview_image"])[::-1, ::-1].copy()
        structured = {
            "pixels": {"image": raw["agentview_image"], "image2": raw["robot0_eye_in_hand_image"]},
            "robot_state": {
                "eef": {"pos": raw["robot0_eef_pos"], "quat": raw["robot0_eef_quat"]},
                "gripper": {"qpos": raw["robot0_gripper_qpos"], "qvel": raw["robot0_gripper_qvel"]},
            },
        }
        processed = preprocess_observation(structured)
        processed["observation.robot_state"] = {
            "eef": {
                "pos": torch.as_tensor(raw["robot0_eef_pos"], dtype=torch.float32).unsqueeze(0),
                "quat": torch.as_tensor(raw["robot0_eef_quat"], dtype=torch.float32).unsqueeze(0),
            },
            "gripper": {
                "qpos": torch.as_tensor(raw["robot0_gripper_qpos"], dtype=torch.float32).unsqueeze(0),
                "qvel": torch.as_tensor(raw["robot0_gripper_qvel"], dtype=torch.float32).unsqueeze(0),
            },
        }
        obs = self._processor.observation(processed)
        obs["task"] = [self.task_description]
        info.update({
            "task": self.task_name,
            "task_id": self.task_id,
            "is_success": success,
            "done": bool(done),
            "episode_step": self._episode_step,
        })
        return obs, float(reward), terminated, truncated, info

    def render_image(self) -> np.ndarray:
        if self.last_rgb is None:
            raw = self._env.env._get_observations()
            self.last_rgb = np.asarray(raw["agentview_image"])[::-1, ::-1].copy()
        return self.last_rgb

    def close(self) -> None:
        self._env.close()
