# 第三阶段 Day 4：ONNX Runtime CPU 性能基准

## 1. 本轮结论

对已导出的 `vision_model + connector` ONNX 模型完成了 CPU 性能基准。

结论：

1. 在相同真实输入、相同 FP32 精度、相同 8 线程配置下，ONNX Runtime CPU 明显快于 FP32 PyTorch wrapper；
2. ONNX Runtime CPU 平均延迟约为 PyTorch CPU 的 `58.8%`，加速约 `1.7018×`；
3. ONNX Runtime CPU 平均延迟降低 `41.24%`；
4. ONNX Runtime 会话加载时间约 `0.7847 s`；
5. PyTorch 侧模型准备包含 policy 加载，总时间约 `21.9069 s`，与 ONNX Runtime 的加载过程口径不同；
6. 当前 ORT CPU 结果只能证明 CPU 推理收益，不能代表 GPU 加速；
7. 本轮没有运行 LIBERO 闭环，不能据此断言端到端任务性能提升。

## 2. 环境

| 项目 | 实测值 |
|---|---|
| Python | 3.11.1 |
| PyTorch | 2.7.0+cu126 |
| ONNX Runtime | 1.24.1 |
| Provider | `CPUExecutionProvider` |
| 可用 Providers | `AzureExecutionProvider`, `CPUExecutionProvider` |
| CUDAExecutionProvider | 不可用 |
| CPU affinity | 8 核 |
| PyTorch intra-op threads | 8 |
| PyTorch inter-op threads | 1 |
| ORT intra-op threads | 8 |
| ORT inter-op threads | 1 |
| 精度 | FP32 |

没有安装新依赖，没有安装 TensorRT。

## 3. 测试对象

模型：

```text
results/phase3/onnx/exported_models/vision_connector.onnx
```

输入：

```text
pixel_values (1,3,512,512), float32
```

输出：

```text
visual_tokens (1,64,960), float32
```

输入来自：

```text
results/phase3/pytorch_optimization/Tesla_T4_inference/reference_observation.pt
```

经过 LeRobot preprocessor 与 `SmolVLAPolicy.prepare_images()` 处理。输入副本保存为：

```text
results/phase3/onnx/benchmark/input_pixel_values.npy
```

两种后端使用的都是这份 NumPy 输入转换出的相同张量。

新增基准脚本：

```text
inference/onnx/benchmark.py
```

## 4. 一致性检查

正式测试前使用同一输入各执行一次并比较输出。

| 项目 | 结果 |
|---|---:|
| PyTorch 输出形状 | `(1,64,960)` |
| ONNX Runtime 输出形状 | `(1,64,960)` |
| 形状一致 | 是 |
| 最大绝对误差 | `9.155e-05` |
| 平均绝对误差 | `7.650e-06` |
| NaN | 无 |
| Inf | 无 |
| 阈值 | `1e-3` |
| 结论 | 通过 |

## 5. 测试设置

每种后端：

- 预热 3 次；
- 正式测试 20 次；
- 逐次记录延迟；
- 统计平均、P50、P95、最小、最大、吞吐量和加载时间。

CPU 没有过慢，因此没有减少正式测试次数。

## 6. 延迟结果

| 后端 | 平均延迟 | P50 | P95 | 最小 | 最大 | 吞吐量 | 正式次数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 PyTorch wrapper + CPU | 1509.2717 ms | 1507.2035 ms | 1721.1867 ms | 1257.3150 ms | 1730.8594 ms | 0.6626 sample/s | 20 |
| ONNX Runtime CPU | 886.8421 ms | 851.5555 ms | 1026.4190 ms | 756.5472 ms | 1186.0114 ms | 1.1276 sample/s | 20 |

比较：

| 指标 | 结果 |
|---|---:|
| PyTorch / ORT 平均延迟比 | `1.7018×` |
| ORT 相对 PyTorch 平均延迟变化 | `-41.24%` |
| ORT 吞吐量提升 | 约 `1.70×` |

ONNX Runtime CPU 在本测试中有明确延迟收益。

## 7. 模型加载时间

| 后端 | 加载时间 | 说明 |
|---|---:|---|
| PyTorch wrapper | `21.9069 s` | policy 从预训练权重加载 `21.7751 s` + wrapper 构造 `0.1318 s` |
| ONNX Runtime | `0.7847 s` | `InferenceSession` 从 ONNX 文件创建 |

两者口径不同：

- PyTorch 没有单独的视觉前端权重文件，wrap 前必须先加载完整 policy；
- ONNX Runtime 直接加载已导出的视觉前端文件；
- 因此不能将 PyTorch 的 `21.9 s` 简单解释为“视觉模块加载”；
- 能确认的是 ONNX Runtime 会话创建本身约 `0.78 s`，明显快于完整 policy 加载流程。

## 8. 内存占用

进程 RSS：

| 后端 | 加载前 RSS | 加载后 RSS | RSS 增量 |
|---|---:|---:|---:|
| PyTorch wrapper | 1787.12 MB | 1787.28 MB | 0.16 MB |
| ONNX Runtime | 1787.12 MB | 2037.74 MB | 250.62 MB |

进程峰值 RSS：

```text
3751.57 MB
```

PyTorch RSS 增量只有 0.16 MB，是因为 policy 权重在设置 RSS 基线前已经加载完成。因此这个增量不包含视觉模块权重，不能理解为 PyTorch 视觉模型只占 0.16 MB。

按模型权重字节数估算：

| 项目 | 字节数 | MiB |
|---|---:|---:|
| ONNX initializer 总量 | 392,918,016 | 374.72 MiB |
| PyTorch FP32 参数量估算（98,229,504 参数 × 4） | 392,918,016 | 374.72 MiB |

两者权重规模一致，符合“同一 FP32 模型”的预期。

## 9. 分析

### 9.1 ONNX Runtime 是否更快

是。在当前 8 线程 CPU、固定 `(1,3,512,512)` 输入、FP32 条件下：

- 平均延迟从 `1509.27 ms` 降至 `886.84 ms`；
- 降低 `41.24%`；
- 加速约 `1.70×`；
- P50 和 P95 也同步改善。

### 9.2 加载时间差异

ONNX Runtime 会话加载约 `0.78 s`。PyTorch 的数值包含完整 policy 加载，和 ORT 只加载视觉前端不等价，不能直接做严格对比。

### 9.3 内存差异

两种后端的模型权重规模一致，约 `374.72 MiB`。ORT 加载后进程 RSS 增量约 `250.62 MB`，属于当前 Python 进程层面观测。PyTorch 的 RSS 增量口径不完整，已在 JSON 中记录说明。

### 9.4 推理延迟差异

ORT CPU 各分位数均优于 PyTorch CPU：

- P50：`851.56 ms` vs `1507.20 ms`
- P95：`1026.42 ms` vs `1721.19 ms`

说明改善不是单次异常导致的。

### 9.5 是否适合作为当前部署方案

仅就“CPU 上的视觉前端推理”而言，ONNX Runtime CPU 是更合适的方案，因为它更快且输出与 PyTorch FP32 高度一致。

但它还不是完整的具身智能部署方案：

1. 当前没有 CUDAExecutionProvider；
2. 只测了视觉前端，没有测语言模型、KV cache 和去噪循环；
3. 导出的 FP32 模型与原始 BF16 视觉模块并非严格数值等价；
4. 没有运行 LIBERO 闭环成功率评测；
5. 没有做 TensorRT。

因此建议：

- CPU 视觉前端可作为后续部署候选；
- 接入 `PyTorchBackend` 前仍需重新评测闭环成功率；
- 在获得 ONNX GPU Provider 后，再单独做 GPU 延迟基准；
- 本轮 CPU 结果不得描述为 GPU 加速。

## 10. 结果文件

```text
results/phase3/onnx/benchmark/
├── cpu_benchmark.csv
├── cpu_benchmark_summary.json
├── environment_snapshot.json
├── comparison.png
└── input_pixel_values.npy
```

日志：

```text
results/onnx_cpu_benchmark.log
```

本轮按要求停止，不继续扩展任务。
