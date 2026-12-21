"""Franka Panda 状态读取与动作输入测试。"""
import numpy as np
import pytest

from simulation.franka import FrankaPanda
from simulation.mujoco_sim import MujocoSimulation, SimulationConfig
from simulation.rendering import RenderConfig

from pathlib import Path

SCENE = Path(__file__).resolve().parents[1] / "configs" / "franka_scene.xml"


@pytest.fixture
def robot():
    sim = MujocoSimulation(SimulationConfig(SCENE, RenderConfig(width=64, height=48, camera="external_camera")))
    yield FrankaPanda(sim)
    sim.close()


def test_joints_and_home(robot):
    assert robot.joint_count == 9
    assert robot.arm_joint_count == 7
    assert robot.joint_names[0] == "joint1"
    assert robot.home_qpos().shape == (7,)


def test_state_reading(robot):
    q = robot.joint_angles()
    v = robot.joint_velocities()
    pos, quat = robot.ee_pose()
    assert q.shape == (7,)
    assert v.shape == (7,)
    assert pos.shape == (3,)
    assert quat.shape == (4,)
    assert np.isclose(np.linalg.norm(quat), 1.0, atol=1e-3)


def test_action_clipping(robot):
    out_of_range = np.full(7, 99.0)
    clipped = robot.clamp_arm_command(out_of_range)
    assert np.all(clipped <= robot.arm_ctrl_ranges[:, 1] + 1e-9)
    assert np.all(clipped >= robot.arm_ctrl_ranges[:, 0] - 1e-9)
    applied = robot.set_arm_position(-out_of_range)
    assert np.all(applied >= robot.arm_ctrl_ranges[:, 0] - 1e-9)


def test_gripper_control(robot):
    assert robot.set_gripper(1.0) == pytest.approx(robot.gripper_ctrl_range[1])
    assert robot.set_gripper(0.0) == pytest.approx(robot.gripper_ctrl_range[0])
    assert robot.set_gripper(2.0) == pytest.approx(robot.gripper_ctrl_range[1])


def test_franka_render(robot):
    img = robot.sim.render()
    assert img.shape == (48, 64, 3)
