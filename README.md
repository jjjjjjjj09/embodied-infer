# Embodied Infer

**基于 ONNX Runtime 与 TensorRT 的具身智能 VLA 模型部署与推理优化平台**

English: A practical VLA deployment and inference-optimization project for robotics, covering PyTorch, ONNX Runtime, TensorRT, C++17, real LIBERO closed-loop evaluation and reproducible performance reports.

本项目面向求职展示与技术面试，重点展示模型部署、GPU 推理优化、数值一致性验证、机器人闭环评测和工程化交付能力。项目不训练新模型，所有结果来自真实运行并保留原始 CSV/JSON/日志/图表。

## 1. 项目亮点

- 部署 SmolVLA，完成 LIBERO-Spatial 机器人闭环控制；
- 实现 Observation Adapter、Action Adapter 和动作队列；
- PyTorch AMP 与去噪步数优化：完整 VLA 推理最高 `2.2099×`；
- ONNX 视觉编码器 + Connector 导出，完成 CPU/GPU FP32/FP16 与 I/O Binding 基准；
- ONNX Runtime GPU FP16 视觉前端：相对 ORT FP32 端到端加速 `2.9217×`；闭环中视觉前端 `17.1487 ms`，但成功率 `5/9`；
- TensorRT FP32 Engine：V100 上比 ORT FP32 端到端快 `1.2538×`；
- C++17 TensorRT 独立部署：与 Python 输出完全一致，max/mean abs error 均为 `0`；
- 完整 pytest、CTest、架构图、技术文档和最终汇总数据。

## 2. 展示素材

| 类型 | 路径 | 说明 |
|---|---|---|
| MuJoCo 基础控制 | `demo/media/01_mujoco_franka_basic_control.mp4` | Franka Panda 位置控制演示 |
| PyTorch LIBERO 成功案例 | `demo/media/02_pytorch_libero_task8_success.mp4` | task 8，1/1 成功 |
| ONNX FP16 闭环成功案例 | `demo/media/03_onnx_fp16_libero_task8_success.mp4` | task 8 seed 1000 成功；C 组总体 5/9 |
| 核心图表 | `demo/figures/` | 6 张代表性真实结果图 |
| 展示说明 | `demo/README.md` | 视频、图表与真实记录对应关系 |

注意：TensorRT Python/C++ 只完成视觉编码器 + Connector 独立推理，没有完整机器人闭环视频。

## 3. 系统架构

```mermaid
flowchart LR
    CAM[相机图像] --> OBS[Observation Adapter]
    LANG[语言指令] --> OBS
    STATE[本体状态] --> OBS
    OBS --> VLA[SmolVLA]
    VLA --> VISION[视觉编码器 + Connector]
    VLA --> ACTION_EXPERT[Action Expert]
    VISION --> ACTION_EXPERT
    ACTION_EXPERT --> ACTION_ADAPTER[Action Adapter + Action Chunk]
    ACTION_ADAPTER --> ENV[LIBERO / MuJoCo]
    ENV --> CAM
    ENV --> STATE
```

完整架构、闭环路径和仅视觉子模块路径的区别见 `docs/architecture.md`。

## 4. 已实现功能

### 机器人仿真与闭环

- MuJoCo Franka Panda 基础控制；
- LIBERO-Spatial 环境部署；
- 多模态 Observation Adapter；
- Action Adapter、动作队列与 Action Chunk；
- 3 任务 × 3 种子闭环成功率评测。

### PyTorch 优化

- FP32 基线；
- AMP FP16；
- 5 步去噪；
- FP16 + 5 步组合；
- 推理延迟、P95、显存和闭环成功率联合评测。

### ONNX / ONNX Runtime

- 视觉编码器 + Connector ONNX 导出；
- PyTorch/ONNX 数值一致性验证；
- CPU FP32 基准；
- GPU FP32、FP16；
- 普通 I/O、CPU I/O Binding、GPU Resident I/O Binding；
- ONNX FP16 视觉前端集成进真实闭环。

### TensorRT 与 C++

- TensorRT Engine 构建、反序列化与 Runtime；
- FP32 严格数值验证；
- TensorRT FP32 vs ORT FP32 公平对比；
- C++17、CMake、CUDA Buffer、CUDA Stream、`enqueueV3`；
- C++ 与 Python TensorRT 数值一致性和性能对比。

## 5. 核心性能结果

所有最终数值从 `results/**/*.json` 和 `results/**/*.csv` 自动汇总到 `results/final_summary/`。

### 完整 VLA 模型（Tesla T4）

| 方案 | 推理均值 | P95 | 峰值显存 | 相对 B0 | 闭环成功率 |
|---|---:|---:|---:|---:|---:|
| B0 FP32 10步 | 521.205 ms | 544.865 ms | 1033 MiB | 1.000× | 6/9 |
| B1 AMP FP16 10步 | 373.314 ms | — | 933 MiB | 1.396× | 6/9 |
| B2 FP32 5步 | 391.471 ms | — | 1035 MiB | 1.331× | 7/9 |
| B3 FP16 5步 | 235.849 ms | — | 933 MiB | 2.210× | 6/9 |

### 视觉前端（Tesla T4）

| 方案 | 均值 | 说明 |
|---|---:|---|
| PyTorch CPU FP32 | 1509.27 ms | CPU 输入/输出 |
| ORT CPU FP32 | 886.84 ms | CPU 输入/输出，`1.7018×` |
| ORT GPU FP32 | 75.864 ms | CPU→GPU→CPU |
| ORT GPU FP32 I/O Binding | 75.964 ms | GPU 常驻均值和口径不同 |
| ORT GPU FP16 | 25.966 ms | CPU→GPU→CPU |
| ORT GPU FP16 I/O Binding | 25.467 ms | GPU 常驻 |

FP16 视觉前端在闭环中：

| 视觉前端 | 完整模型调用均值 | 视觉前端均值 | 成功率 |
|---|---:|---:|---:|
| 原始 PyTorch | 446.016 ms | 原生路径 | 6/9 |
| ONNX FP32 | 583.678 ms | 110.559 ms | 6/9 |
| ONNX FP16 | 385.595 ms | 17.1487 ms | 5/9 |

### TensorRT 与 C++（Tesla V100）

| 方案 | CPU→GPU→CPU 均值 | GPU 常驻均值 |
|---|---:|---:|
| ORT GPU FP32 | 27.7135 ms | 26.8170 ms |
| ORT GPU FP16 | 10.8216 ms | 9.9220 ms |
| TensorRT FP32 | 22.1029 ms | 21.4286 ms |
| C++ TensorRT FP32 | 22.0974 ms | 21.5204 ms |

- TensorRT FP32 vs ORT FP32：端到端 `1.2538×`，GPU 常驻 `1.2515×`；
- TensorRT FP16 候选未通过数值验证，不作为部署方案；
- C++ 与 Python 输出误差为 0，性能接近，核心价值是独立 C++ 部署能力。

**不要跨 GPU、跨精度或跨 I/O 口径叠乘加速比。**

## 6. 支持的推理后端

| 后端 | 环境 | 部署范围 | 推荐用途 |
|---|---|---|---|
| PyTorch | `.venv-vla` / `.venv-trt` | 完整 VLA / 视觉子模块 | 基线、研究对照 |
| ONNX Runtime GPU FP32 | `.venv-ort-gpu` | 视觉子模块 | 严格数值路径 |
| ONNX Runtime GPU FP16 | `.venv-ort-gpu` | 视觉子模块 | 推荐视觉前端，但需接受成功率变化 |
| TensorRT Python FP32 | `.venv-trt` | 视觉子模块 | 同精度性能对照 |
| TensorRT C++ FP32 | `cpp/build` | 视觉子模块 | C++ 独立部署展示 |

## 7. 目录结构

```text
embodied_infer/
├── simulation/       MuJoCo / LIBERO 仿真
├── policies/         Observation / Action Adapter 与 VLA 策略
├── inference/        PyTorch / ONNX Runtime / TensorRT 后端
├── benchmark/        性能计时工具
├── evaluation/       闭环评测与指标
├── cpp/              C++17 TensorRT 推理程序
├── scripts/          运行、导出、评测和汇总脚本
├── configs/          实验配置
├── tests/            pytest 测试
├── docs/             技术文档与架构图
├── demo/             展示视频、图表和说明
├── models/           本地模型权重（不提交）
├── results/          全部真实实验结果
└── third_party/      LIBERO / MuJoCo 资源 / TensorRT 头文件
```

## 8. 环境配置

项目使用多个独立虚拟环境，不假定所有依赖在同一个 Python 环境中：

```text
.venv           MuJoCo 基础仿真
.venv-vla       SmolVLA / LeRobot / LIBERO
.venv-ort-gpu   ONNX Runtime GPU
.venv-trt       TensorRT Python 与 C++ 动态库来源
```

检查当前环境：

```bash
.venv/bin/python scripts/run_demo.py check
```

历史 GPU：

- Phase 2 / Phase 3 闭环：Tesla T4；
- Phase 4 TensorRT / C++：Tesla V100-SXM2-32GB；
- TensorRT Engine 不能跨 GPU 架构加载。

## 9. 模型、ONNX 与 Engine

原始模型来自 Hugging Face：

```text
yutongzhu/smolvla-libero-spatial-only-10k
```

本地目录：

```text
models/yutongzhu_smolvla_libero_spatial_only_10k/
models/yutongzhu_smolvla_libero_spatial_only_10k_eval/
```

ONNX 与 Engine：

```text
results/phase3/onnx/exported_models/vision_connector.onnx
results/phase3/onnx/fp16/vision_connector_fp16_v5.onnx
results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/engines/trt_fp32_from_fp32_onnx.engine
```

发布到 GitHub 时不提交大型权重、ONNX 和 Engine；重新生成方法见 `docs/github_release_preparation.md`。

## 10. 快速启动

```bash
# 环境与文件检查
.venv/bin/python scripts/run_demo.py check

# MuJoCo 基础演示
.venv/bin/python scripts/run_demo.py pytorch

# PyTorch VLA 单任务
.venv/bin/python scripts/run_demo.py pytorch-vla --task-id 8 --seed 1000

# ONNX Runtime GPU 视觉前端基准
.venv/bin/python scripts/run_demo.py onnx-vision

# ONNX FP32 闭环 smoke
.venv/bin/python scripts/run_demo.py onnx-closed-loop

# TensorRT Python 正式基准
.venv/bin/python scripts/run_demo.py trt-python

# TensorRT C++ 正式基准
.venv/bin/python scripts/run_demo.py trt-cpp

# 查看最终汇总
.venv/bin/python scripts/run_demo.py results
```

## 11. C++ 编译与运行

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

## 12. 测试

```bash
.venv/bin/python -m pytest -q tests/test_simulation.py tests/test_franka.py

.venv-vla/bin/python -m pytest -q tests/test_phase2.py tests/test_phase3.py

.venv-ort-gpu/bin/python -m pytest -q \
  tests/test_phase3_onnx_gpu.py tests/test_phase3_onnx_fp16.py \
  tests/test_phase3_onnx_closed_loop.py

.venv-trt/bin/python -m pytest -q \
  tests/test_phase4_tensorrt.py tests/test_phase4_tensorrt_optimization.py \
  tests/test_phase4_cpp_deployment.py

cd cpp && ctest --test-dir build --output-on-failure
```

最终实际测试结果见 `results/final_summary/test_results.json`：

- 基础仿真：`7 passed`；
- VLA / Phase 2–3：`15 passed`；
- ONNX Runtime：`20 passed`；
- TensorRT + C++ 辅助：`21 passed`；
- CTest：`3/3`；
- 当前 V100 上的 ONNX GPU、TensorRT Python、C++ 轻量推理均输出 `(1,64,960)` 且无 NaN/Inf。

不同环境分别运行，不把通过数量相加后描述为同一套测试。

## 13. 最终结果目录

```text
results/final_summary/
├── performance_summary.csv
├── performance_summary.json
├── hardware_summary.json
├── task_success_summary.csv
└── numerical_validation_summary.json
```

重新生成：

```bash
.venv/bin/python scripts/generate_final_summary.py
```

## 14. 当前限制

- TensorRT 只部署视觉编码器 + Connector，不是完整 VLA；
- TensorRT FP16 候选未通过数值验证；
- ONNX FP16 视觉前端使成功率从 6/9 变为 5/9；
- 闭环样本只有 3 任务 × 3 种子，不作统计显著性声明；
- 不同 GPU、精度、模型范围和 I/O 口径不能混算加速比；
- 大型模型权重、ONNX、Engine 和虚拟环境不提交到 GitHub；
- 当前项目以工程展示为目标，不训练或微调模型。

## 15. 技术文档导航

```text
docs/final_delivery_checklist.md       最终交付清单
docs/architecture.md                   项目架构图
docs/github_release_preparation.md     GitHub 发布准备
docs/development_history_readme.md     历史 README 备份
docs/phase1_report.md                  仿真环境
docs/phase2_report.md                  VLA 部署与闭环
docs/phase3_pytorch_optimization.md    PyTorch 优化
docs/phase3_onnx_export.md             ONNX 导出
docs/phase3_onnx_benchmark.md          ONNX CPU 基准
docs/phase3_onnx_gpu_benchmark_t4.md   ORT GPU 基准
docs/phase3_onnx_fp16_benchmark.md     FP16 基准
docs/phase3_onnx_fp16_closed_loop.md   FP16 闭环
docs/phase4_tensorrt_deployment.md     TensorRT Day 1
docs/phase4_tensorrt_optimization.md   TensorRT Day 2
docs/phase4_cpp_deployment.md          C++ 部署
```

本项目的交付标准是：真实、完整、可展示、可复现、易于面试解释。
