# 第一阶段开发报告

## 1. 阶段目标与范围

完成具身智能推理平台的**机器人仿真基础环境**：独立项目结构、隔离虚拟环境、MuJoCo 无窗口渲染、
Franka Panda 关节控制与状态读取、仿真数据记录、pytest 测试与技术预研。
未开发推理优化、TensorRT、异步调度与 VLA 部署模块。

## 2. 实际运行结果（均来自本机运行）

### 2.1 渲染后端探测

`python scripts/probe_rendering.py` → `results/phase1/rendering_probe.json`

- EGL + surfaceless：**可用**
- OSMesa：不可用（缺系统库）
- GLFW：不可用（无 X11 DISPLAY）

### 2.2 MuJoCo 基础验证

`python scripts/verify_mujoco.py`

| 指标 | 实测值 |
|---|---|
| MuJoCo | 3.3.2 |
| 渲染后端 | EGL surfaceless（Mesa 软件） |
| 图像 | 320×240×3，uint8 |
| 物理步进 | 300 步，仿真时间 0.6 s |
| 步进均值 | 0.004 ms（约 249924 Hz）|
| 单帧渲染 | 229.43 ms（冷启动，约 4.36 Hz）|

输出：`results/phase1/mujoco_basic.png`、`mujoco_basic_stats.json`、`basic_scene.xml`。

### 2.3 Franka Panda 机械臂演示

`python scripts/run_franka_demo.py`

| 指标 | 实测值 |
|---|---|
| 模型 | MuJoCo Menagerie `franka_emika_panda` |
| 关节 | 9 个（joint1–7 + finger_joint1/2），臂关节 7 个 |
| 控制周期 | 0.002 s（模型 timestep）|
| 总步数 | 3000 步，仿真时长 6.0 s |
| 步进耗时 | 均值 0.0541 ms，p95 0.1278 ms |
| 渲染耗时 | 300 帧，均值 233.81 ms，p95 250.92 ms，约 4.28 Hz |
| 末端位置 | 由 `[0.088, 0, 0.926]` 运动到 `[0.57874, 0.09902, 0.61653]` |
| 视频 | 300 帧，50 fps，MP4（H.264）|
| 数值记录 | CSV，3000 行，含时间/关节角/角速度/末端位姿/控制指令/耗时 |

所有控制指令经 `FrankaPanda.clamp_arm_command()` 按官方 `actuator_ctrlrange` 裁剪，
夹爪指令映射到 `actuator8` 的 0–255 范围，未越界。

### 2.4 pytest

`python -m pytest -q tests` → **7 passed**（模型加载、步进、RGB 渲染、关节读取、控制裁剪、夹爪、Franka 渲染）。

## 3. 交付文件

- 代码：`simulation/`、`policies/`、`benchmark/`、`evaluation/`
- 配置：`configs/phase1.yaml`、`configs/franka_scene.xml`
- 脚本：`scripts/probe_rendering.py`、`verify_mujoco.py`、`run_franka_demo.py`
- 测试：`tests/`
- 结果：`results/phase1/`（图像、CSV、MP4、JSON）
- 文档：`docs/environment.md`、`docs/model_selection.md`、本报告、`README.md`

## 4. 核心模块实现原理与知识点

### 4.1 `simulation/rendering.py` — 无窗口渲染配置

- **原理**：MuJoCo Linux 版在导入时依据 `MUJOCO_GL` 选择平台库（EGL / OSMesa / GLFW）；
  `EGL_PLATFORM=surfaceless` 使 Mesa 在无显示设备时创建离屏上下文。
- **流程**：`configure_headless()` 设置环境变量并返回实际生效值供记录。
- **知识点**：EGL surfaceless、Mesa llvmpipe 软件光栅化、离屏 OpenGL 上下文、GLFW/X11 依赖。

### 4.2 `simulation/mujoco_sim.py` — 通用仿真封装

- **原理**：`MjModel` 描述模型，`MjData` 保存状态；`mj_step` 推进物理；
  `mujoco.Renderer` 复用同一个 GL 上下文采集 RGB。
- **流程**：加载 XML → `mj_forward` → 循环 `mj_step` → `update_scene` → `render` → 计时。
- **知识点**：刚体动力学步进、模型/数据分离、渲染上下文复用、性能计时（`perf_counter`）。

### 4.3 `simulation/franka.py` — 机械臂控制封装

- **原理**：通过 `mj_name2id` 建立关节名 → qpos/qvel 地址、执行器名的映射；
  直接写 `data.ctrl` 实现位置控制；从 `xpos/xquat` 读取末端位姿。
- **流程**：读取 home 关键帧 → 生成目标关节角 → 按 `actuator_ctrlrange` 裁剪 → 写入 ctrl → 步进 → 读取状态。
- **知识点**：关节空间控制、执行器控制范围、四元数姿态、腱驱动夹爪（0–255 映射）。

### 4.4 `policies/sine_policy.py` — 演示策略

- **原理**：以 home 位姿为中心叠加多相位正弦轨迹，夹爪按周期开合。
- **流程**：`act(t) → Action(arm_qpos, gripper)`。
- **知识点**：策略接口解耦、轨迹生成、开环控制。

### 4.5 `benchmark/timing.py` / `evaluation/metrics.py` — 性能与数据

- **原理**：记录每个控制步与渲染帧的毫秒耗时，汇总 mean/p50/p95/max。
- **知识点**：延迟分布比单一均值更能反映实时系统抖动。

### 4.6 `scripts/run_franka_demo.py` — 数据闭环

- **原理**：将策略输出、仿真状态、视觉观测与耗时对齐到同一时间轴并落盘。
- **流程**：读取 YAML → 建仿真器/机器人/策略 → 循环控制与渲染 → CSV/JSON/MP4 → 汇总。
- **知识点**：仿真数据记录、imageio + ffmpeg 视频编码、结构化实验产物。

## 5. 问题与偏离记录

1. **GPU 不可用**：任务描述称 GPU 已恢复，但实测 `nvidia-smi` 无输出、CUDA 设备数为 0、
   无 `/dev/nvidia*`。所有结果均为 CPU 软件渲染；未虚构 GPU 性能数据。
2. **EGL 清理噪声**：软件 EGL 上下文析构时打印 `EGLError`，不影响结果。
3. **XML include 路径**：官方 `scene.xml` 的 include 在外部目录会导致 mesh 路径解析失败，
   因此生成自包含 `configs/franka_scene.xml`（绝对路径 meshdir）。
4. **渲染慢**：软件渲染约 4.3 Hz，远高于物理步进成本；后续 GPU 环境需重测。

## 6. 下一阶段建议

1. 先解决 GPU 透传，确认 `nvidia-smi`、`torch.cuda.is_available()` 正常。
2. 为 LIBERO 原仓库建立 Python 3.8 独立环境，避免污染本环境。
3. 用 LeRobot `lerobot-eval` 跑通 `pi0_libero_finetuned` 或 SmolVLA 评测链路。
4. 再开展 ONNX 导出与 TensorRT 引擎可行性验证；`inference/`、`cpp/`、`cuda/`、
   `scheduler/`、`evaluation/` 目录已预留。
