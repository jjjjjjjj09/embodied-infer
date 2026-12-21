# Embodied-Infer

具身智能模型高性能推理与自动化评测平台。

- 第一阶段：MuJoCo / Franka Panda 仿真基础环境
- 第二阶段：LIBERO 仿真、SmolVLA 部署、闭环控制、性能评测与可视化
- 第三阶段 Day 1：PyTorch autocast FP16 与去噪步数优化对比

## 目录结构

```text
configs/        第一阶段/第二阶段配置
simulation/     MuJoCo、LIBERO 无窗口仿真封装
policies/       策略接口、Observation/Action Adapter
inference/      统一推理接口与 PyTorch 后端
benchmark/      计时统计
evaluation/     闭环 rollout 与多任务评测
scripts/        可运行脚本
tests/          第一、二、三阶段 pytest
results/phase1/ 第一阶段实测结果
results/phase2/ 第二阶段实测结果
results/phase3/ 第三阶段优化实测结果
docs/           环境、阶段、架构、部署、性能与优化报告
models/         预训练模型权重
third_party/    LIBERO 与 MuJoCo Menagerie
```

## 环境

第一阶段环境：

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

第二阶段环境：

```bash
python3 -m venv --system-site-packages .venv-vla
.venv-vla/bin/pip install -r requirements-vla.txt
.venv-vla/bin/pip install -e third_party/LIBERO --no-deps
```

无窗口渲染：

```bash
export MUJOCO_GL=egl
export EGL_PLATFORM=surfaceless
unset DISPLAY
export PYTHONPATH=$PWD/third_party/LIBERO
export LIBERO_CONFIG_PATH=$PWD/configs/libero
```

实际 GPU 每次评测都会记录到 `environment_snapshot.json`。
当前正式结果是在 Tesla T4 上取得，不假定工作空间页面显示的 GPU 型号等于实际型号。

## 第一阶段运行

```bash
.venv/bin/python scripts/probe_rendering.py
.venv/bin/python scripts/verify_mujoco.py
.venv/bin/python scripts/run_franka_demo.py
.venv/bin/python -m pytest -q tests/test_simulation.py tests/test_franka.py
```

## 第二阶段：单任务验证

原模型失败复现：

```bash
PYTHONPATH=$PWD/third_party/LIBERO \
LIBERO_CONFIG_PATH=$PWD/configs/libero \
MUJOCO_GL=egl EGL_PLATFORM=surfaceless \
.venv-vla/bin/python scripts/run_single_task.py \
  --config configs/phase2.yaml --task-id 8 --seed 1000
```

候选模型成功验证：

```bash
PYTHONPATH=$PWD/third_party/LIBERO \
LIBERO_CONFIG_PATH=$PWD/configs/libero \
MUJOCO_GL=egl EGL_PLATFORM=surfaceless \
.venv-vla/bin/python scripts/run_single_task.py \
  --config configs/phase2_candidate.yaml --task-id 8 --seed 1000
```

输出：

```text
results/phase2/candidate/single_task_n10_seeded/episode.mp4
results/phase2/candidate/single_task_n10_seeded/steps.csv
results/phase2/candidate/single_task_n10_seeded/single_task_report.json
```

## 第二阶段：官方评测链路

```bash
PYTHONPATH=$PWD/third_party/LIBERO \
LIBERO_CONFIG_PATH=$PWD/configs/libero \
MUJOCO_GL=egl EGL_PLATFORM=surfaceless \
.venv-vla/bin/lerobot-eval \
  --policy.path=models/yutongzhu_smolvla_libero_spatial_only_10k_eval \
  --policy.n_action_steps=10 \
  --env.type=libero --env.task=libero_spatial \
  '--env.task_ids=[8]' \
  --env.observation_height=256 --env.observation_width=256 \
  --eval.n_episodes=1 --eval.batch_size=1 --seed=1000 \
  --output_dir=results/phase2/official_eval_candidate_patched \
  '--rename_map={"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'
```

## 第二阶段：多任务评测

```bash
PYTHONPATH=$PWD/third_party/LIBERO \
LIBERO_CONFIG_PATH=$PWD/configs/libero \
MUJOCO_GL=egl EGL_PLATFORM=surfaceless \
.venv-vla/bin/python scripts/run_benchmark.py \
  --config configs/phase2_candidate.yaml
```

结果目录：

```text
results/phase2/candidate/yutongzhu_smolvla_libero_spatial_only_10k_eval_Tesla_T4/
├── episodes.csv
├── benchmark_summary.json
├── inference_stats.json
├── environment_snapshot.json
├── failures.json
├── task_*/
│   └── episode_*/
│       ├── episode.mp4
│       └── steps.csv
└── plots/
```

生成图表：

```bash
.venv-vla/bin/python scripts/plot_results.py
```

## 第三阶段：PyTorch 推理优化

四组实验：

```text
B0: FP32 + 10 步去噪
B1: autocast FP16 + 10 步去噪
B2: FP32 + 5 步去噪
B3: autocast FP16 + 5 步去噪
```

独立推理性能与数值验证：

```bash
PYTHONPATH=$PWD/third_party/LIBERO \
LIBERO_CONFIG_PATH=$PWD/configs/libero \
MUJOCO_GL=egl EGL_PLATFORM=surfaceless \
.venv-vla/bin/python scripts/benchmark_inference.py
```

闭环单任务/完整 3×3 对照：

```bash
PYTHONPATH=$PWD/third_party/LIBERO \
LIBERO_CONFIG_PATH=$PWD/configs/libero \
MUJOCO_GL=egl EGL_PLATFORM=surfaceless \
.venv-vla/bin/python scripts/run_optimization.py --mode single

PYTHONPATH=$PWD/third_party/LIBERO \
LIBERO_CONFIG_PATH=$PWD/configs/libero \
MUJOCO_GL=egl EGL_PLATFORM=surfaceless \
.venv-vla/bin/python scripts/run_optimization.py --mode full
```

生成优化对比图：

```bash
.venv-vla/bin/python scripts/plot_optimization.py
```

## 测试

```bash
# 第一阶段（7 passed）
.venv/bin/python -m pytest -q tests/test_simulation.py tests/test_franka.py

# 全部测试（22 passed）
PYTHONPATH=$PWD/third_party/LIBERO \
LIBERO_CONFIG_PATH=$PWD/configs/libero \
MUJOCO_GL=egl EGL_PLATFORM=surfaceless \
.venv-vla/bin/python -m pytest -q tests
```

## 文档

- `docs/environment.md`：第一阶段环境
- `docs/phase1_report.md`：第一阶段报告
- `docs/model_selection.md`：LIBERO/VLA 选型预研
- `docs/vla_architecture.md`：VLA 架构与闭环控制
- `docs/model_deployment.md`：模型部署与排障
- `docs/benchmark_baseline.md`：第二阶段性能基线
- `docs/phase2_report.md`：第二阶段总报告
- `docs/phase3_pytorch_optimization.md`：第三阶段 PyTorch 优化报告

## 第三阶段 Day 7：T4 上的 ONNX Runtime GPU 性能对比

已完成 Tesla T4 上的四组正式实验：

```text
B0: PyTorch GPU FP32
B1: ONNX Runtime GPU FP32
B2A: ONNX Runtime GPU FP32 + CPU I/O Binding
B2B: ONNX Runtime GPU FP32 + GPU 常驻 I/O Binding
```

每组 10 次预热、50 次正式推理。B0 复用 Day 3 同一 FP32 wrapper 权重转换路径；ONNX Runtime 位于独立 `.venv-ort-gpu`。

结果目录：

```text
results/phase3/onnx/gpu_benchmark/Tesla_T4_Day7/
```

基准脚本与后端：

```bash
PYTHONPATH=$PWD/.venv-vla/lib/python3.11/site-packages:$PWD/third_party/LIBERO \
LIBERO_CONFIG_PATH=$PWD/configs/libero \
MUJOCO_GL=egl EGL_PLATFORM=surfaceless \
.venv-ort-gpu/bin/python inference/onnx/gpu_benchmark.py --warmup 10 --runs 50
```

ONNX GPU 后端自动化测试：

```bash
.venv-ort-gpu/bin/python -m pytest -q tests/test_phase3_onnx_gpu.py
```

详细报告见 `docs/phase3_onnx_gpu_benchmark_t4.md`。

## 第三阶段 Day 8：ONNX Runtime FP16 推理优化

已完成基于 Day7 FP32 ONNX 模型的独立 FP16 转换与 Tesla T4 验证。

最终结果：

- FP16 ONNX 模型：`results/phase3/onnx/fp16/vision_connector_fp16_v5.onnx`
- 模型大小：374.88 MiB → 187.58 MiB
- B3 ORT GPU FP16 相对 B1 ORT GPU FP32：平均延迟 75.86 ms → 25.97 ms，加速 2.9217×
- B4 ORT GPU FP16 + GPU I/O Binding 相对 Day7 B2B：75.96 ms → 25.47 ms，加速 2.9829×
- FP16 ONNX 输出与 PyTorch FP32 参考 cosine similarity：0.9999976
- Profiling：471 个节点全部由 CUDAExecutionProvider 执行，无 CPU fallback

转换与基准命令：

```bash
.venv-vla/bin/python inference/onnx/fp16_converter.py

PYTHONPATH=$PWD/.venv-vla/lib/python3.11/site-packages:$PWD/third_party/LIBERO \
LIBERO_CONFIG_PATH=$PWD/configs/libero \
MUJOCO_GL=egl EGL_PLATFORM=surfaceless \
.venv-ort-gpu/bin/python inference/onnx/fp16_benchmark.py --warmup 10 --runs 50
```

Day8 测试：

```bash
.venv-ort-gpu/bin/python -m pytest -q tests/test_phase3_onnx_fp16.py
```

详细结果见：

- `docs/phase3_onnx_fp16_benchmark.md`
- `results/phase3/onnx/fp16_benchmark/Tesla_T4_Day8/`

结论：ONNX Runtime FP16 路径值得继续，下一步建议先做 LIBERO 闭环成功率验证；暂不进入 TensorRT。

## 第三阶段 Day 9：FP16 ONNX 视觉前端 LIBERO 闭环验证

已完成三种视觉前端的真实 LIBERO 闭环对照：

```text
A: 原始 PyTorch BF16 视觉前端
B: ONNX Runtime GPU FP32 视觉前端
C: ONNX Runtime GPU FP16 视觉前端
```

每组 3 任务 × 3 seed，共 9 个 episode：

| 方案 | 成功率 | 平均步数 | 模型调用平均耗时 |
|---|---:|---:|---:|
| A PyTorch | 6/9 | 172.67 | 446.016 ms |
| B ONNX FP32 | 6/9 | 154.22 | 583.678 ms |
| C ONNX FP16 | 5/9 | 172.89 | 385.595 ms |

FP16 ONNX 视觉后端平均 17.15 ms，FP32 ONNX 为 110.56 ms，视觉加速约 6.45×。

结果目录：

```text
results/phase3/onnx/closed_loop/Tesla_T4_Day9/
```

运行与汇总：

```bash
PYTHONPATH=$PWD/.venv-vla/lib/python3.11/site-packages:$PWD/third_party/LIBERO \
LIBERO_CONFIG_PATH=$PWD/configs/libero \
MUJOCO_GL=egl EGL_PLATFORM=surfaceless \
.venv-ort-gpu/bin/python scripts/run_day9_closed_loop.py \
  --config configs/phase3_day9.yaml --mode onnx_fp16 --scope full

.venv-ort-gpu/bin/python scripts/summarize_day9.py
```

测试：

```bash
PYTHONPATH=$PWD/.venv-vla/lib/python3.11/site-packages:$PWD/third_party/LIBERO \
.venv-ort-gpu/bin/python -m pytest -q tests/test_phase3_onnx_closed_loop.py
```

详细报告见 `docs/phase3_onnx_fp16_closed_loop.md`。

## 第四阶段 Day 1：TensorRT 部署、Engine 构建与真实推理

已完成独立 `.venv-trt`、TensorRT 10.4.0、ONNX Parser、Engine 构建、Runtime 加载、真实 GPU 推理、数值验证与小规模性能测试。

当前实际 GPU 为 Tesla V100-SXM2-32GB（SM 7.0）。由于 TensorRT 10.5 起移除 Volta 支持，本阶段选择 TensorRT 10.4.0 CUDA 12。

最终 Engine：

```text
results/phase4/tensorrt_initial/Tesla_V100_SXM2_32GB_run01/engines/vision_connector.engine
```

最终 Engine 来自 FP16 ONNX 源模型，但为保持与 ONNX Runtime FP16 数值一致，未启用 Builder FP16 flag；其实际精度为 FP32-equivalent，不能称为 FP16 TensorRT 加速。

真实推理结果：

- 输出形状：`(1,64,960)`
- 无 NaN/Inf
- 与 ORT FP16 最大绝对误差：`0.099472`
- Cosine Similarity：`0.9999973`

当前 V100 初步性能：

| 方案 | E2E 平均 | GPU 常驻平均 |
|---|---:|---:|
| ONNX Runtime FP16 | 11.0400 ms | 10.1720 ms |
| TensorRT | 22.5294 ms | 22.0819 ms |

TensorRT 当前未获得性能优势，但部署链路、数值验证和工程测试已完成。

构建与测试：

```bash
PYTHONPATH=$PWD .venv-trt/bin/python -c \
  "from inference.tensorrt.builder import build_engine"

PYTHONPATH=$PWD .venv-trt/bin/python scripts/benchmark_tensorrt.py --warmup 5 --runs 20

PYTHONPATH=$PWD .venv-trt/bin/python -m pytest -q tests/test_phase4_tensorrt.py
```

详细报告见 `docs/phase4_tensorrt_deployment.md`。

## 第四阶段 Day 2：TensorRT 混合精度优化与正式评测

已完成 Day1 Engine 精度检查、两条有限混合精度尝试、同 GPU 正式性能评测和 Runtime 封装完善。

结果目录：

```text
results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/
```

主要结论：

- Day1 Engine 的 profiling verbosity 为 `LAYER_NAMES_ONLY`，不能准确统计实际计算层精度；
- Strongly Typed 候选数值不通过：max abs 0.453125；
- OBEY 精度约束候选数值不通过：max abs 18.208984；
- 从原始 FP32 ONNX 新建的 R2 TensorRT FP32 Engine 严格数值通过；
- 同精度 FP32、同口径下 TensorRT 比 ORT FP32 快约 1.25×；
- Day1 FP32-equivalent TensorRT 对 ORT FP16 没有速度优势；
- 当前仍推荐 ONNX Runtime GPU FP16 作为视觉前端部署方案。

正式评测命令：

```bash
PYTHONPATH=$PWD .venv-ort-gpu/bin/python scripts/benchmark_phase4_formal.py \
  --group R0_ort_fp32 --warmup 10 --runs 50

PYTHONPATH=$PWD .venv-trt/bin/python scripts/benchmark_phase4_formal.py \
  --group R2_trt_fp32 --warmup 10 --runs 50
```

测试：

```bash
PYTHONPATH=$PWD .venv-trt/bin/python -m pytest -q \
  tests/test_phase4_tensorrt.py tests/test_phase4_tensorrt_optimization.py
```

详细报告见 `docs/phase4_tensorrt_optimization.md`。

## 第四阶段 Day 3：C++ TensorRT 推理部署

已完成独立 C++ TensorRT FP32 推理程序，使用 Day2 已验证的 FP32 Engine 和真实输入完成任务级部署验证。

结果目录：

```text
results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01/
```

主要结论：

- C++ 头文件来自 NVIDIA 官方 GitHub `release/10.4` 分支；
- 动态库复用 `.venv-trt` 中已验证的 `libnvinfer.so.10`；
- CMake + C++17 编译成功；
- C++ Runtime 实现 Engine 加载、IO 检查、RAII GPU Buffer、CUDA Stream、`setTensorAddress()` 和 `enqueueV3()`；
- C++ 与 Python TensorRT 输出完全一致：max/mean abs error 均为 0，cosine 为 1.0；
- E2E 平均延迟：Python 22.1311 ms，C++ 22.0974 ms；
- GPU 常驻平均延迟：Python 21.6066 ms，C++ 21.5204 ms；
- CTest 3/3 通过，相关 Python 测试 21/21 通过。

编译与运行：

```bash
cmake -S cpp -B cpp/build -DPROJECT_ROOT=/workspace/embodied_infer
cmake --build cpp/build -j2

LD_LIBRARY_PATH="$PWD/.venv-trt/lib/python3.11/site-packages/tensorrt_libs:/usr/local/cuda/lib64:$LD_LIBRARY_PATH" \
cpp/build/trt_infer \
  --engine results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/engines/trt_fp32_from_fp32_onnx.engine \
  --input results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01/input_pixel_values.bin \
  --output results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01/cpp_output.bin \
  --mode both --warmup 10 --iterations 50
```

详细报告见 `docs/phase4_cpp_deployment.md` 和 `cpp/README.md`。

## 当前限制

- 渲染使用 Mesa llvmpipe 软件 EGL，环境步进约 280 ms；
- GPU 型号可能在 Cloud Studio 中变化，结果按 GPU 分目录；
- 多任务基线为 3 任务 × 3 次，样本量有限；
- 当前 TensorRT 混合精度方案未通过数值验证；
- C++ 仅部署视觉编码器 + Connector，不是完整 SmolVLA；
- 不训练或微调模型。
