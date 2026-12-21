# 环境配置与版本记录（第一阶段）

## 1. 基础环境（实测）

| 项目 | 实际值 |
|---|---|
| 操作系统 | Ubuntu 24.04.3 LTS（内核 6.6.117-45.14.1.tl4.x86_64）|
| CPU | AMD EPYC 7K83，14 核 / 28 线程 |
| 内存 | 111 GiB |
| 宿主机 GPU | NVIDIA A10（由 `/proc/driver/nvidia/gpus/0000:00:09.0/information` 可见）|
| 驱动 | 580.178.04 |
| CUDA Toolkit | 12.2（nvcc 12.2.140）|
| PyTorch（全局） | 2.7.0+cu126 |
| GCC / G++ / CMake | 13.3.0 / 13.3.0 / 4.0.2 |

> **重要偏差**：任务说明中称 GPU 已恢复，但本阶段实测 `nvidia-smi` 无输出、
> `torch.cuda.is_available() == False`、`torch.cuda.device_count() == 0`、
> 容器内无 `/dev/nvidia*`。因此所有实验均运行在 **CPU 软件渲染** 路径上，
> 未使用 GPU 加速。后续需在 GPU 可用的工作空间重新验证。

## 2. Python 版本选择与虚拟环境

- 解释器：`/root/.pyenv/shims/python3` → `/root/.pyenv/versions/3.11.1/bin/python3`，Python 3.11.1。
- 选择理由：MuJoCo 3.3.2 / LeRobot 支持 Python 3.10–3.11；LIBERO 官方历史环境是 Python 3.8.13，
  需在未来阶段使用独立环境隔离，不与本环境混装。
- 本阶段虚拟环境：`/workspace/embodied_infer/.venv`，仅装仿真基础依赖，未安装 torch、TensorRT 或 VLA 依赖。
- 未修改全局 Python、ECG、Qwen 及其虚拟环境；未发现 `/workspace` 下存在 ECG/Qwen 项目目录。

已安装依赖（来自 `requirements.txt`）：

- `mujoco==3.3.2`
- `numpy==2.2.6`（约束 `<2.3`）
- `pyyaml`
- `imageio`、`imageio-ffmpeg`（内置 ffmpeg 可执行文件，避免安装系统 ffmpeg）
- `pytest`

## 3. 图形与无窗口渲染

探测结果（`results/phase1/rendering_probe.json`）：

| 后端 | 结果 | 说明 |
|---|---|---|
| EGL + surfaceless | **可用** | Mesa 软件渲染，实际采用 |
| OSMesa | 不可用 | 系统缺 `libOSMesa`，PyOpenGL 初始化失败 |
| GLFW | 不可用 | 无 X11 DISPLAY |

实际生效环境变量（所有脚本/测试中统一设置）：

```bash
MUJOCO_GL=egl
EGL_PLATFORM=surfaceless
unset DISPLAY
```

注意：EGL 上下文销毁时 MuJoCo/PyOpenGL 偶发打印 `EGLError` 到 stderr，
不影响渲染结果与进程退出码；这是软件 EGL 后端清理阶段的已知噪声。

## 4. 模型资源

- 官方模型：`google-deepmind/mujoco_menagerie` 的 `franka_emika_panda`。
- 以 sparse clone 拉取到 `third_party/mujoco_menagerie/franka_emika_panda`。
- `configs/franka_scene.xml` 由官方 `panda.xml` 生成：将 `meshdir` 改为绝对路径并追加
  `external_camera`、地面与灯光；这样避免 include 导致的相对路径解析失败。
- 未下载任何 VLA 模型权重或 LIBERO 数据集。

## 5. GPU 与后续阶段环境差距

- 当前阻塞：GPU 设备未透传，无法运行 VLA 推理、TensorRT、GPU 渲染或 Nsight 剖析。
- 本阶段未安装 TensorRT、未升级 CUDA、未重装驱动。
- 下一阶段需先获得可用 GPU，再建立独立环境安装 LIBERO/LeRobot 与模型依赖。
