# LIBERO 与 VLA 模型选型报告（第一阶段预研）

> 本阶段仅做官方文档/仓库调研与技术选型，未下载大权重、未训练模型、未安装 VLA 依赖。
> 资料来源：LIBERO 官方 README / requirements.txt、LeRobot 官方 README 与 SmolVLA 文档、
> OpenVLA-OFT 官方 README。

## 1. 候选模型与 LIBERO 匹配度

| 模型 | 与 LIBERO 的匹配证据 | 输入 / 输出 | 显存需求 | 结论 |
|---|---|---|---|---|
| **SmolVLA**（LeRobot, ~450M） | LeRobot 官方支持 SmolVLA；社区模型卡显示基于 `lerobot/smolvla_base`、数据集 `lerobot/libero` 的权重（如 `Pipe1213/smolvla_obj_t3_n20`）；二手资料报告 LIBERO 87.3% | 多视角图像 + 本体状态 + 语言指令；Flow Matching 连续动作 | 官方未给出明确数字；消费级单卡即可（需实测） | **优先候选**：显存友好、LeRobot 原生评测链路 |
| **OpenVLA-OFT**（7B） | 官方提供 `moojink/openvla-7b-oft-finetuned-libero-spatial` 等 LIBERO checkpoint；README 给出 LIBERO 样例观测 | `full_image` + `wrist_image` + `state` + `task_description`；输出 action chunk（L1 回归） | LIBERO 推理约 **16 GB**，ALOHA 约 **18 GB**（官方 README） | 备选：效果强但显存/依赖重，依赖 `prismatic` 栈 |
| `lerobot/pi0_libero_finetuned` | LeRobot README 中 `lerobot-eval --env.type=libero` 官方示例 | VLA 策略 | 未核实 | 作为评测链路验证参照 |

## 2. 官方评测流程可复现性

- **LIBERO 原仓库**：`python libero/lifelong/evaluate.py --benchmark ... --task_id ... --algo ... --policy ... --seed ... --ep ... --load_task ... --device_id ...`；使用 `OffScreenRenderEnv`，相机 128×128，动作维度 7，稀疏奖励（完成 +1）。官方训练/评测示例设置 `CUDA_VISIBLE_DEVICES` 与 `MUJOCO_EGL_DEVICE_ID`。
- **LeRobot**：`lerobot-eval --policy.path=<path> --env.type=libero --env.task=libero_object --eval.n_episodes=10`。若 SmolVLA 权重采用 LeRobot 格式，可直接复用这条链路。
- **OpenVLA-OFT**：README 给出加载 checkpoint + `get_vla_action(...)` 的单样本推理示例；完整 LIBERO 流程见其 `LIBERO.md`。需要在独立环境安装其 `SETUP.md` 指定的依赖。

结论：三条链路均可复现，但 **LIBERO 原仓库版本最旧、LeRobot 链路最统一**。

## 3. 版本要求与兼容风险

| 组件 | LIBERO 官方 | LeRobot / SmolVLA | OpenVLA-OFT | 本阶段环境 |
|---|---|---|---|---|
| Python | 3.8.13 | PyPI badge，未明确；建议 3.10–3.11 | 未明确（SETUP.md 指定） | 3.11.1 |
| PyTorch | 1.11.0+cu113 | 现代 PyTorch 2.x | 未明确 | 全局 2.7.0+cu126（venv 未装）|
| robosuite | 1.4.0 | 由 LeRobot 管理 |  depends | 未安装 |
| MuJoCo | requirements.txt 未固定；robosuite 1.4 通常配 MuJoCo 2.x | 现代版本 | depends | 3.3.2 |
| gym | 0.25.2 | gymnasium 为主 | - | 未安装 |
| numpy | 1.22.4 | 现代版本 | - | 2.2.6 |

风险：LIBERO 官方栈（Python 3.8 / numpy 1.22 / gym 0.25）与 MuJoCo 3.x、Python 3.11 不兼容，
**未来必须为 LIBERO 单独建环境**，不要混入本阶段仿真环境。

## 4. 模型输入输出格式摘要

- **SmolVLA**：图像（多视角）+ 机器人状态 + 可选自然语言 → 连续动作块；Flow Matching 目标；适合异步推理。
- **OpenVLA-OFT**：观测字典含 `full_image`、`wrist_image`、`state`、`task_description`；输出未来若干步动作 chunk，`num_open_loop_steps` 控制开环执行长度。

## 5. 无窗口运行可行性

- 本阶段已实测 **MuJoCo EGL surfaceless 软件渲染可用**，可作为 LIBERO `OffScreenRenderEnv` 的基础。
- LIBERO 官方脚本依赖 `MUJOCO_EGL_DEVICE_ID` 指向 GPU；当前 GPU 不可用，只能退化为软件渲染，帧率会显著低于 GPU EGL。
- 因此：无窗口仿真本身可行；**高帧率、批量并行评测不可行**，需 GPU 工作空间。

## 6. ONNX / TensorRT 转换潜在限制

官方 README 均未声明 ONNX/TensorRT 支持。需要下一阶段重点验证：

1. VLA 主干含 LLM/VLM 自定义注意力与分词器，导出 ONNX 可能遇到不支持算子或需要手写插件。
2. 动态分辨率图像输入、动态 action chunk 长度、bfloat16 权重会增加 TensorRT 转换难度。
3. SmolVLA 的 Flow Matching 迭代去噪循环可能需拆图或保留 Python 侧调度。
4. OpenVLA-OFT 的 7B 参数在 22 GiB A10 上需量化（INT8/FP8）才便于部署；量化误差需评测。
5. 若走 TensorRT，建议先固定输入 shape、FP16、batch=1，再逐步放开动态 shape。

## 7. 推荐路线

1. 短期：用 LeRobot 的 `lerobot-eval` + SmolVLA（或 `pi0_libero_finetuned`）验证评测链路。
2. 中期：独立环境安装 LIBERO 原仓库，用官方 `evaluate.py` 对齐成功率指标。
3. 长期：在 GPU 可用后，优先对 450M 级 SmolVLA 做 ONNX/TensorRT 导出验证；7B OpenVLA-OFT 作为对照基线。
