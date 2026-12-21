# 第四阶段 Day 2：TensorRT 混合精度优化与正式性能评测

## 1. 结论

本轮完成了 Day1 Engine 精度检查、两条有限的混合精度优化尝试、严格数值验证、同 GPU 正式性能评测、Runtime 封装完善、测试和文档。

核心结论：

1. Day1 Engine 的 profiling verbosity 为 `LAYER_NAMES_ONLY`，Inspector 只能看到层名，不能可靠统计实际 FP16/FP32 层数；
2. TensorRT 10.4 支持 `STRONGLY_TYPED`，且强类型候选成功解析和构建，但数值不通过预筛查；
3. 使用 `OBEY_PRECISION_CONSTRAINTS` 强制 28 层 FP32 的候选仍数值不通过；
4. 按时间限制停止混合精度排障，不采用任何数值不通过 Engine；
5. 从原始 FP32 ONNX 单独构建 R2 TensorRT FP32 Engine，数值严格通过；
6. 同精度 FP32 对比中，TensorRT FP32 比 ORT FP32 快约 `1.25×`；
7. Day1 FP32-equivalent Engine 对比 ORT FP16 没有速度优势；
8. 当前推荐：
   - 若需要 FP16 视觉前端，继续用 ONNX Runtime FP16；
   - 若必须同精度 FP32 且需要 TensorRT，可用 R2 FP32 Engine；
   - 暂不推荐任何当前 TensorRT 混合精度方案。

## 2. 实际环境

| 项目 | 结果 |
|---|---|
| GPU | Tesla V100-SXM2-32GB |
| GPU UUID | `GPU-8ae1c385-583b-fb4c-ea69-0594d79ba3b4` |
| Compute Capability | `7.0` |
| 驱动 | 580.178.04 |
| Python | 3.11.1 |
| PyTorch | `2.7.0+cu126` |
| CUDA | `12.6` |
| cuDNN | `90501` |
| TensorRT | `10.4.0` |
| ONNX Runtime | `1.24.1` |
| 环境 | `.venv-trt`、`.venv-ort-gpu` |

所有正式性能数据均来自同一张 V100，没有混用历史 T4 数据。

## 3. Day1 Engine 实际精度检查

Day1 最终 Engine：

```text
results/phase4/tensorrt_initial/Tesla_V100_SXM2_32GB_run01/engines/vision_connector.engine
```

Inspector 结果：

| 项目 | 结果 |
|---|---:|
| 层数 | 149 |
| Profiling verbosity | `ProfilingVerbosity.LAYER_NAMES_ONLY` |
| 输入输出 | `pixel_values`, `visual_tokens` |
| 外部 dtype | FP32 |
| 可统计精度 | 否 |

由于构建时未启用 `DETAILED` profiling，Inspector 只能给出层名，无法获取融合后每条边的 tensor dtype。因此报告明确标注：

```text
Day1 Engine 的实际 FP16/FP32 层比例不确定。
```

没有根据 FP16 flag 是否开启来推断整个 Engine 精度。

## 4. 混合精度尝试

预声明阈值写入 `experiment_configs.json`：

FP16 视觉特征筛查：

```text
max_abs_error <= 0.12
mean_abs_error <= 0.01
cosine_similarity >= 0.9999
```

FP32 同精度路径：

```text
max_abs_error <= 0.001
mean_abs_error <= 0.0001
cosine_similarity >= 0.999999
```

### 路径A：Strongly Typed Network

API 检查结果：

- `trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED` 存在；
- `trt.ProfilingVerbosity.DETAILED` 存在；
- ONNX Parser 可成功解析 FP16 ONNX v5。

构建结果：

| 项目 | 结果 |
|---|---:|
| Engine | `trt_strongly_typed_fp16onnx.engine` |
| 解析 | 成功 |
| 构建 | 成功 |
| 大小 | 197,464,076 bytes，约 188 MiB |
| 构建耗时 | 6.1589 s |
| profiling | DETAILED |
| FP16 flag | 否 |

数值结果：

| 项目 | 结果 |
|---|---:|
| max_abs_error | 0.453125 |
| mean_abs_error | 0.030753 |
| cosine | 0.999948 |
| 结论 | 不通过 |

详细 Inspector 可以看到张量 dtype，例如输入 Cast 输出为 `Half`，卷积权重为 `Half`，但数值仍超出预筛查阈值。

### 路径B：关键层 FP32 精度保护

Day1 的逐层保护没有设置显式 precision-constraint flag。本轮针对性修复：

- 启用 `FP16`；
- 启用 `OBEY_PRECISION_CONSTRAINTS`；
- 将 28 个 embeddings 相关浮点层约束为 FP32；
- 启用 DETAILED profiling。

构建结果：

| 项目 | 结果 |
|---|---:|
| Engine | `trt_obey_control_fp32.engine` |
| 强制 FP32 层 | 28 |
| 大小 | 200,214,252 bytes，约 190 MiB |
| 构建耗时 | 5.2016 s |
| profiling | DETAILED |

数值结果：

| 项目 | 结果 |
|---|---:|
| max_abs_error | 18.208984 |
| mean_abs_error | 1.549921 |
| cosine | 0.887119 |
| 结论 | 不通过 |

结论：两条路径均无法在有限尝试内保持数值一致，停止混合精度优化。

## 5. 精度分析

Day1 Engine：

- 只有层名；
- 精度统计不可用；
- 不编造 FP16 层比例。

Strongly typed 候选 DETAILED Inspector 统计：

```text
输出张量 dtype:
Half 150
Float 6
Int64 8
Int32 3
Bool 1
```

OBEY 候选：

```text
输出张量 dtype:
Half 149
Float 9
Int64 8
Int32 3
Bool 1
```

这些数字是融合后张量 dtype 统计，不等同 kernel 内部累加精度。

## 6. 数值一致性

正式结果：

| 对比 | max abs | mean abs | cosine | 结果 |
|---|---:|---:|---:|---|
| R0 vs ORT FP32 自参考 | 0 | 0 | 1.0 | 通过 |
| R1 vs ORT FP16 自参考 | 0 | 0 | 1.0 | 通过 |
| R2 TRT FP32 vs R0 ORT FP32 | 8.392e-05 | 6.474e-06 | 1.0 | 通过严格阈值 |
| S1 Day1 TRT vs R1 ORT FP16 | 0.099472 | 0.006688 | 0.9999973 | 通过筛查阈值 |
| Strongly typed vs ORT FP16 | 0.453125 | 0.030753 | 0.999948 | 不通过 |
| OBEY control FP32 vs ORT FP16 | 18.208984 | 1.549921 | 0.887119 | 不通过 |

## 7. 正式性能评测设置

- GPU：同一 V100；
- 预热：10 次；
- 正式：50 次；
- batch size：1；
- 输入：Day3 保存的真实 `input_pixel_values.npy`；
- 输出：`(1,64,960)`；
- 同步：每次推理后 `torch.cuda.synchronize()`；
- 显存来源：nvidia-smi compute-apps 当前进程显存；
- 每组独立进程加载后端；
- 不跨精度、不跨口径计算加速比。

实验组：

| 组 | 后端 | 源模型/Engine |
|---|---|---|
| R0 | ORT GPU FP32 | Day3 FP32 ONNX |
| R1 | ORT GPU FP16 | Day8 FP16 ONNX v5 |
| R2 | TensorRT FP32 | 原始 FP32 ONNX 新建 Engine |
| S1 | TensorRT Day1 supplement | Day1 FP16-ONNX-derived FP32-equivalent Engine |
| R3 | 无有效结果 | 两个候选均数值不通过 |

## 8. 正式性能结果

### CPU→GPU→CPU

| 组 | 平均 | P50 | P95 | P99 | 吞吐量 |
|---|---:|---:|---:|---:|---:|
| R0 ORT FP32 | 27.7135 ms | 27.6603 ms | 27.8472 ms | 28.8112 ms | 36.0835 sample/s |
| R1 ORT FP16 | 10.8216 ms | 10.8181 ms | 10.8501 ms | 10.9443 ms | 92.4077 sample/s |
| R2 TRT FP32 | 22.1029 ms | 22.0462 ms | 22.3427 ms | 22.9974 ms | 45.2429 sample/s |
| S1 TRT Day1 | 22.0613 ms | 22.0437 ms | 22.1838 ms | 22.3472 ms | 45.3283 sample/s |

### GPU 常驻

| 组 | 平均 | P50 | P95 | P99 | 吞吐量 |
|---|---:|---:|---:|---:|---:|
| R0 ORT FP32 | 26.8170 ms | 26.8216 ms | 26.9390 ms | 27.0003 ms | 37.2897 sample/s |
| R1 ORT FP16 | 9.9220 ms | 9.9151 ms | 9.9730 ms | 9.9847 ms | 100.7862 sample/s |
| R2 TRT FP32 | 21.4286 ms | 21.4368 ms | 21.5314 ms | 21.6031 ms | 46.6666 sample/s |
| S1 TRT Day1 | 21.6778 ms | 21.5236 ms | 21.6307 ms | 25.7207 ms | 46.1301 sample/s |

## 9. 同精度同口径加速比

| 比较 | E2E | GPU 常驻 |
|---|---:|---:|
| R2 TRT FP32 vs R0 ORT FP32 | `1.2538×` | `1.2515×` |
| S1 TRT Day1 vs R1 ORT FP16 | `0.4905×` | `0.4577×` |

说明：

- TensorRT FP32 对 ORT FP32 有约 1.25× 优势；
- Day1 FP32-equivalent Engine 与 ORT FP16 精度和路径不同，没有优势；
- 不把 R2 的 FP32 TensorRT 加速归因于 FP16；
- 不把 ORT FP16 的速度优势归因于 TensorRT。

## 10. 文件大小与显存

| 组 | Artifact 大小 | 加载后进程显存 E2E | 加载后进程显存常驻 |
|---|---:|---:|---:|
| R0 ORT FP32 | 393,087,713 bytes | 854 MiB | 870 MiB |
| R1 ORT FP16 | 196,689,629 bytes | 598 MiB | 610 MiB |
| R2 TRT FP32 | 393,965,756 bytes | 900 MiB | 922 MiB |
| S1 TRT Day1 | 393,970,924 bytes | 900 MiB | 922 MiB |

显存数据来自 nvidia-smi，不采用 PyTorch allocator 代替全部后端显存。

## 11. TensorRT 后端封装

在 Day1 Runtime 基础上小幅完善：

- `load()`；
- `infer()`；
- `infer_gpu()`；
- `get_device()`；
- `get_stats()`；
- `close()`；
- 输入 shape/dtype 检查；
- CUDA Tensor 连续性检查；
- `set_tensor_address()`；
- 非默认 CUDA Stream；
- `execute_async_v3()`；
- Stream 同步；
- 延迟统计；
- 硬件兼容性提示。

没有修改 PyTorchBackend 或 ONNX Runtime 后端默认行为。

## 12. 自动化测试

测试文件：

```text
tests/test_phase4_tensorrt.py
tests/test_phase4_tensorrt_optimization.py
```

覆盖：

- Engine 元数据读取；
- 输入输出校验；
- GPU 常驻接口；
- 精度配置；
- Inspector 信息不足判断；
- 误差计算；
- 性能统计；
- 异常输入；
- 缺失 Engine；
- TensorRT 不可用时明确错误。

实际结果：

```text
14 passed in 5.14s
```

## 13. 图表与结果路径

结果目录：

```text
results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/
```

主要文件：

```text
environment_snapshot.json
engine_inspection.json
precision_analysis.json
experiment_configs.json
engine_build_report.json
numerical_validation.json
inference_latency.csv
benchmark_summary.json
comparison.csv
cpp_environment_check.json
engines/
outputs/
plots/
logs/
```

图表：

```text
plots/01_mean_latency.png
plots/02_percentiles.png
plots/03_size_memory.png
plots/04_numerical_error.png
```

## 14. C++ 环境只读检查

| 项目 | 结果 |
|---|---|
| g++ | `/usr/bin/g++` |
| cmake | `/root/.pyenv/shims/cmake` |
| CUDA Runtime header | `/usr/local/cuda/include/cuda_runtime.h` |
| NvInfer.h | 未找到 |
| NvOnnxParser.h | 未找到 |
| TensorRT C++ .so | 找到 `libnvinfer.so.10`, `libnvonnxparser.so.10` |
| 可直接 C++ 开发 | 否 |

原因：缺少 TensorRT C++ 开发头文件。下一阶段若开展 C++，需要隔离安装方案。本轮未安装 SDK、未编写 C++ 程序。

## 15. 新增和修改文件

新增：

```text
scripts/inspect_tensorrt_engine.py
scripts/benchmark_phase4_formal.py
tests/test_phase4_tensorrt_optimization.py
docs/phase4_tensorrt_optimization.md
results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/*
```

修改：

```text
inference/tensorrt/runtime.py
README.md（仅追加本轮内容）
```

未修改：

- Day1～Day9 结果；
- 原始模型权重；
- FP32/FP16 ONNX；
- PyTorchBackend；
- ONNX Runtime 后端默认行为；
- 虚拟环境和 CUDA 驱动；
- 未提交 Git。

## 16. 当前限制

1. 没有数值正确的 TensorRT 混合精度 Engine；
2. Day1 Engine 精度统计不足；
3. R3 为空，不填充虚假结果；
4. TensorRT FP32 只比 ORT FP32 快约 1.25×；
5. ORT FP16 仍明显快于所有当前 TensorRT 方案；
6. 未做 C++；
7. 未做 LIBERO 闭环；
8. 未做 INT8/INT4；
9. Engine 不保证跨 GPU/版本可移植。

## 17. 最终推荐

当前视觉前端部署推荐：

- 需要速度和 FP16：继续用 **ONNX Runtime GPU FP16**；
- 需要严格 FP32 且想用 TensorRT：用本轮 R2 FP32 Engine；
- 不推荐当前任何 TensorRT 混合精度候选；
- 不建议基于当前结果进入 C++ 或闭环替换。

## 18. 面试知识点

1. FP16 flag 不等于所有层实际 FP16；
2. Profiling verbosity 决定 Inspector 能否看到精度信息；
3. Strongly typed network 可保留显式 ONNX dtype，但不保证数值一致；
4. `PREFER/OBEY_PRECISION_CONSTRAINTS` 与逐层 `precision` 需要配套；
5. 融合后层名与原始 ONNX 层名不再一一对应；
6. Tensor 边界 dtype 不等于 kernel 内部累加精度；
7. 同精度、同口径才有公平加速比；
8. CUDA Stream 与 `execute_async_v3()` 必须正确同步；
9. nvidia-smi 进程显存比 allocator 统计更适合跨后端展示；
10. 数值不通过的 Engine 不能靠放宽阈值包装为成功；
11. TensorRT Engine 不具备跨 GPU 架构普遍可移植性；
12. C++ 部署需要开发头文件，不只是运行时 .so。

本轮完成核心目标后停止，不进入 C++ 开发阶段。
