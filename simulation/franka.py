"""Franka Panda 机械臂高层封装。

基于 MuJoCo Menagerie 官方模型：9 个自由度关节（7 臂关节 + 2 夹爪关节），
8 个执行器（actuator1..7 对应臂关节，actuator8 控制夹爪，ctrlrange 0..255）。
"""
from __future__ import annotations

from .mujoco_sim import MujocoSimulation

import mujoco
import numpy as np

ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
ARM_ACTUATORS = [f"actuator{i}" for i in range(1, 8)]
GRIPPER_ACTUATOR = "actuator8"
EE_BODY = "hand"


class FrankaPanda:
    """提供关节读取、位置控制、末端位姿与夹爪控制。"""

    def __init__(self, sim: MujocoSimulation):
        self.sim = sim
        m = sim.model
        self.joint_names = [
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) or f"joint_{i}"
            for i in range(m.njnt)
        ]
        self.arm_joint_ids = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name) for name in ARM_JOINTS
        ]
        self.arm_qpos_ids = [m.jnt_qposadr[jid] for jid in self.arm_joint_ids]
        self.arm_qvel_ids = [m.jnt_dofadr[jid] for jid in self.arm_joint_ids]
        self.arm_actuator_ids = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in ARM_ACTUATORS
        ]
        self.gripper_actuator_id = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIPPER_ACTUATOR
        )
        self.ee_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, EE_BODY)
        if any(i < 0 for i in [*self.arm_joint_ids, *self.arm_actuator_ids,
                               self.gripper_actuator_id, self.ee_body_id]):
            raise ValueError("Franka Panda 模型缺少预期关节/执行器/末端 body")
        self.arm_ctrl_ranges = np.array(
            [m.actuator_ctrlrange[i] for i in self.arm_actuator_ids], dtype=np.float64
        )
        self.gripper_ctrl_range = tuple(
            float(v) for v in m.actuator_ctrlrange[self.gripper_actuator_id]
        )

    @property
    def joint_count(self) -> int:
        return len(self.joint_names)

    @property
    def arm_joint_count(self) -> int:
        return len(ARM_JOINTS)

    def home_qpos(self) -> np.ndarray:
        kid = mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if kid < 0:
            return np.zeros(self.arm_joint_count)
        key = self.sim.model.key_qpos[kid]
        return np.asarray(key[self.arm_qpos_ids], dtype=np.float64)

    def joint_angles(self) -> np.ndarray:
        return np.asarray(self.sim.data.qpos[self.arm_qpos_ids], dtype=np.float64)

    def joint_velocities(self) -> np.ndarray:
        return np.asarray(self.sim.data.qvel[self.arm_qvel_ids], dtype=np.float64)

    def clamp_arm_command(self, targets: np.ndarray) -> np.ndarray:
        """按官方 actuator ctrlrange 裁剪指令，避免越界。"""
        t = np.asarray(targets, dtype=np.float64).reshape(-1)
        if t.size != self.arm_joint_count:
            raise ValueError(f"期望 {self.arm_joint_count} 个臂关节指令，实际 {t.size}")
        return np.clip(t, self.arm_ctrl_ranges[:, 0], self.arm_ctrl_ranges[:, 1])

    def set_arm_position(self, targets: np.ndarray) -> np.ndarray:
        cmd = self.clamp_arm_command(targets)
        self.sim.data.ctrl[self.arm_actuator_ids] = cmd
        return cmd

    def set_gripper(self, amount: float) -> float:
        """amount: 0=闭合, 1=张开；映射到 actuator8 的 0..255 控制范围。"""
        lo, hi = self.gripper_ctrl_range
        value = float(np.clip(amount, 0.0, 1.0)) * (hi - lo) + lo
        self.sim.data.ctrl[self.gripper_actuator_id] = value
        return value

    def gripper_joint_positions(self) -> np.ndarray:
        names = ["finger_joint1", "finger_joint2"]
        ids = [
            mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names
        ]
        return np.asarray(
            [self.sim.data.qpos[self.sim.model.jnt_qposadr[i]] for i in ids], dtype=np.float64
        )

    def ee_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """返回末端 body 的位置 (3,) 与四元数 (4,), 顺序 w x y z。"""
        return (
            np.asarray(self.sim.data.xpos[self.ee_body_id], dtype=np.float64).copy(),
            np.asarray(self.sim.data.xquat[self.ee_body_id], dtype=np.float64).copy(),
        )
