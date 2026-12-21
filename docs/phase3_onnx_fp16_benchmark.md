# 第三阶段 Day 8：ONNX Runtime FP16 推理优化与性能验证

## 1. 结论

已完成 Day 7 FP32 ONNX 模型到 FP16 的独立转换，并在 Tesla T4 上完成正式性能、数值和 profiling 验证。

核心结论：

1. FP16 ONNX 模型大小从 `374.88 MiB` 降至 `187.58 MiB`，约为原来的 `50.04%`；
2. 相同 CPU→GPU→CPU 口径下，ORT FP16（B3）相比 Day7 ORT FP32（B1）平均延迟从 `75.8640 ms` 降至 `25.9655 ms`，加速 `2.9217×`，延迟降低 `65.77%`；
3. GPU 常驻 I/O Binding 口径下，FP16（B4）相比 Day7 FP32（B2B）从 `75.9644 ms` 降至 `25.4667 ms`，加速 `2.9829×`；
4. FP16 ONNX 输出相对 PyTorch FP32 参考的最大绝对误差约 `0.0995`，平均绝对误差约 `0.00687`，cosine similarity 为 `0.9999976`，无 NaN/Inf；
5. profiling 显示 B3/B4 的 471 个 Node 全部由 `CUDAExecutionProvider` 执行，无 CPU fallback；
6. 朴素 PyTorch `.half()` 对照 B5 虽然速度为 `31.9781 ms`，但数值明显失真，不能作为可靠 FP16 对照；
7. 建议继续采用 ONNX Runtime FP16 路径，并优先进入闭环验证；不建议此时进入 TensorRT。

## 2. 前置检查结果

开始前实际检查了：

- `README.md`；
- `docs/phase3_onnx_gpu_benchmark_t4.md`；
- `inference/onnx/backend.py`；
- `inference/onnx/gpu_benchmark.py`；
- Day7 模型、测试文件、结果目录和汇总 JSON。

确认的信息：

- Day7 FP32 模型固定输入 `(1,3,512,512)`，输出 `(1,64,960)`；
- 外部输入/输出均为 `tensor(float)`；
- Day7 B0 使用 Day3 同一 wrapper 的 FP32 权重转换路径；
- `OnnxCudaBackend` 已支持普通 CUDA 推理与 CPU/GPU 两种 I/O Binding；
- Day7 B1 平均延迟为 `75.8640 ms`；
- Day7 B2B 设备驻留平均延迟为 `75.9644 ms`。

## 3. FP16 转换

### 3.1 转换方式

新增：

```text
inference/onnx/fp16_converter.py
```

转换原则：

- 保留外部 FP32 输入/输出接口；
- 输入后插入 `Cast: FLOAT → FLOAT16`；
- 输出前插入 `Cast: FLOAT16 → FLOAT`；
- 198 个 FP32 initializer 转为 FP16；
- 主干中的 FP32 Constant / Cast-to-FLOAT 转为 FP16；
- 位置编号控制链中的 `Range`、`Div`、`Mul`、`ScatterND` 等保持 FP32；
- 不重新训练，不随机初始化，不修改 FP32 原模型；
- 转换脚本拒绝覆盖已有文件。

实际生成多个候选版本用于兼容性验证：

```text
results/phase3/onnx/fp16/vision_connector_fp16.onnx       # 初次尝试，Range 不支持 FP16
results/phase3/onnx/fp16/vision_connector_fp16_v2.onnx     # Div 混合 dtype
results/phase3/onnx/fp16/vision_connector_fp16_v3.onnx     # ScatterND 混合 dtype
results/phase3/onnx/fp16/vision_connector_fp16_v4.onnx     # 下游 Div 仍混合 dtype
results/phase3/onnx/fp16/vision_connector_fp16_v5.onnx     # 最终可用版本
```

最终采用：

```text
results/phase3/onnx/fp16/vision_connector_fp16_v5.onnx
```

### 3.2 兼容性处理

关键问题与处理：

1. `Range` 不接受 FP16 输入；
2. `Range` 下游 `Div/Mul` 和 `ScatterND` 更新链必须与 `Range` 保持同 dtype；
3. 位置编号控制链若被整体降为 FP16，会造成类型错误或位置编号偏差；
4. 最终转换器通过反向图遍历识别控制链，并将其保留 FP32；
5. encoder 主干和权重仍转为 FP16。

ORT 加载最终模型时有一条 constant folding 警告：

```text
Could not find a CPU kernel and hence can't constant fold Sub node '/vision_model/Sub'
```

这是一条图优化阶段警告。实际推理成功，profiling 未发现 CPU fallback。

### 3.3 转换结果

| 项目 | FP32 | FP16 |
|---|---:|---:|
| 文件大小 | 374.88 MiB | 187.58 MiB |
| 比例 | 1.0000 | 0.5004 |
| 外部输入类型 | FLOAT | FLOAT |
| 外部输出类型 | FLOAT | FLOAT |
| Opset | 17 | 17 |
| ONNX checker | 通过 | 通过 |

转换后 Cast 节点从 37 个增加到 39 个：

```text
FP32 模型: INT64 5, FLOAT 30, BOOL 2
FP16 模型: FLOAT16 31, INT64 5, BOOL 2, FLOAT 1
```

唯一的 FLOAT Cast 是输出边界 Cast；位置编号控制链的少量 FLOAT Cast 被保留。

## 4. 实验设置

| 项目 | 结果 |
|---|---|
| GPU | Tesla T4 |
| 驱动 | 580.178.04 |
| PyTorch | `2.7.0+cu126` |
| CUDA | `12.6` |
| cuDNN | `90501` |
| ONNX Runtime | `1.24.1` |
| Provider | `CUDAExecutionProvider` |
| 环境 | `.venv-ort-gpu` |
| Batch size | 1 |
| 预热 | 10 次 |
| 正式推理 | 50 次 |
| 输入 | `results/phase3/onnx/benchmark/input_pixel_values.npy` |

计时口径：

| 口径 | 后端 | 说明 |
|---|---|---|
| CPU→GPU→CPU E2E | B1、B3、B5 | 可横向比较 |
| GPU device-resident | B2B、B4 | 可横向比较 |
| CUDA Event compute | B5 | 仅纯 GPU 计算，不与 E2E 混用 |

B1 和 B2B 直接复用 Day7 结果，没有重跑 Day7 实验。

## 5. 性能结果

### 5.1 CPU→GPU→CPU E2E

| 后端 | 加载时间 | 平均延迟 | P50 | P95 | P99 | 最小 | 最大 | 吞吐量 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 Day7 ORT GPU FP32 | 0.5408 s | 75.8640 ms | 75.8893 ms | 76.3692 ms | 76.7263 ms | 74.7901 ms | 76.8268 ms | 13.1815 sample/s |
| B3 ORT GPU FP16 | 0.2917 s | 25.9655 ms | 25.9821 ms | 26.2121 ms | 26.2319 ms | 25.4847 ms | 26.2471 ms | 38.5127 sample/s |
| B5 PyTorch GPU FP16 | 23.2743 s | 31.9781 ms | 31.9905 ms | 32.2441 ms | 32.4030 ms | 31.6291 ms | 32.5229 ms | 31.2714 sample/s |

B5 的加载时间包含完整 policy 加载和 wrapper 构造，与 ORT 只加载视觉前端不等价。

### 5.2 GPU 常驻 I/O Binding

| 后端 | 平均延迟 | P50 | P95 | P99 | 吞吐量 |
|---|---:|---:|---:|---:|---:|
| Day7 B2B ORT FP32 + GPU I/O Binding | 75.9644 ms | 75.7376 ms | 77.2016 ms | 78.2625 ms | 13.1641 sample/s |
| B4 ORT FP16 + GPU I/O Binding | 25.4667 ms | 25.4615 ms | 25.6635 ms | 25.6830 ms | 39.2669 sample/s |

## 6. 加速比

相同 CPU→GPU→CPU 口径：

```text
B3 / B1 = 2.9217×
延迟降低 = 65.77%
```

GPU 常驻口径：

```text
B4 / Day7 B2B = 2.9829×
延迟降低 = 66.48%
```

说明：

- FP16 带来了明显且稳定的加速；
- 加速来自模型计算本身，不是计时口径变化；
- B5 虽然比 B1 快 `2.3724×`，但数值无效，不作为可用方案。

## 7. 数值一致性

参考：

```text
B0 PyTorch GPU FP32
```

Day7 没有保存 B0 输出数组，因此 Day8 使用 Day3 同一 wrapper 路径实时复现 B0 输出，保存为：

```text
results/phase3/onnx/fp16_benchmark/Tesla_T4_Day8/b0_reference_output.npy
```

| 对比 | 最大绝对误差 | 平均绝对误差 | P95 绝对误差 | P99 绝对误差 | 最大相对误差 | 平均相对误差 | Cosine | NaN | Inf |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| B3 vs B0 | 0.099495 | 0.006866 | 0.019038 | 0.028369 | 150.409 | 0.018110 | 0.9999976 | 0 | 0 |
| B4 vs B0 | 0.099495 | 0.006866 | 0.019038 | 0.028369 | 150.409 | 0.018110 | 0.9999976 | 0 | 0 |
| B5 vs B0 | 18.138894 | 1.551340 | 4.345671 | 6.944806 | 25843.157 | 4.442099 | 0.8871474 | 0 | 0 |

最大相对误差很大，是因为参考值中存在接近 0 的元素，分母采用 `max(abs(ref), 1e-6)`。因此本阶段不把相对误差作为主要判据。

### 容差判断

没有直接套用 FP32 的 `1e-3` 阈值。

基于实测误差分布，对 ONNX FP16 采用临时筛查标准：

```text
max_abs_error <= 0.12
mean_abs_error <= 0.01
cosine_similarity >= 0.9999
```

B3/B4 满足；B5 不满足。

该标准只是 token 级筛查，不是最终任务容差。最终容差必须通过后续 LIBERO 闭环成功率和策略输入敏感度验证确定。

### PyTorch FP16 异常原因

B5 对 wrapper 直接执行 `.half()`，同时把输入也转为 FP16。这使视觉位置编号构造链中的 `Range`、边界计算等也使用 FP16。该链路对 dtype 敏感，直接降精度会改变位置编号，导致输出分布明显偏离参考。

因此：

- B5 的速度数据有效；
- B5 的数值结果不可接受；
- B5 不能作为“PyTorch FP16 可替代实现”；
- ONNX FP16 保留了位置编号控制链的 FP32，数值表现明显更好。

## 8. Profiling

| Profile | Node 数 | Provider 分布 | 全部 CUDA | Cast 节点 | Copy-like 事件 | Node time |
|---|---:|---|---|---:|---:|---:|
| B3 FP16 standard | 471 | `CUDAExecutionProvider: 471` | 是 | 3 | 0 | 9.396 ms |
| B4 FP16 GPU I/O Binding | 471 | `CUDAExecutionProvider: 471` | 是 | 3 | 0 | 9.791 ms |

Cast 转换：

```text
float_to_float16: 1
float16_to_bool: 1
float16_to_float: 1
```

结论：

- 没有 CPU fallback；
- 没有频繁 FP32/FP16 来回转换；
- 没有 profiling 可见的额外 copy 事件；
- 输出 Cast 只有一个，符合边界 FP32 接口设计；
- profiling node time 与 wall-clock 口径不同，只用于算子分配和转换检查。

## 9. GPU 显存

| 后端 | Session/模型加载后 | 基准结束后 |
|---|---:|---:|
| B1 ORT FP32 | 672 MiB | 1194 MiB |
| B3 ORT FP16 | 418 MiB | 686 MiB |
| B4 ORT FP16 I/O Binding | 434 MiB | 690 MiB |
| B5 PyTorch FP16 | 1488 MiB | 1490 MiB |

ORT FP16 相比 ORT FP32：

- 加载后进程显存减少约 `254 MiB`；
- 基准后减少约 `508 MiB`；
- 与模型文件大小减半一致。

## 10. 图表

```text
results/phase3/onnx/fp16_benchmark/Tesla_T4_Day8/plots/
├── 01_latency_e2e.png
├── 02_latency_percentiles.png
├── 03_throughput.png
├── 04_gpu_memory.png
├── 05_numerical_error.png
└── 06_model_size.png
```

所有图表均来自本轮 JSON 实测数据。

## 11. 自动化测试

新增：

```text
tests/test_phase3_onnx_fp16.py
```

覆盖：

1. 轻量级计时工具测试；
2. 转换报告检查；
3. 实际 FP16 模型 CUDA 加载和 FP32 接口检查；
4. 实际真实输入推理形状与 NaN/Inf 检查；
5. 实际输出与 B0 参考的筛查；
6. 异常输入处理。

实际结果：

```text
6 passed in 4.75s
```

## 12. 新增文件

```text
inference/onnx/fp16_converter.py
inference/onnx/fp16_benchmark.py
tests/test_phase3_onnx_fp16.py
docs/phase3_onnx_fp16_benchmark.md
results/phase3/onnx/fp16/*
results/phase3/onnx/fp16_benchmark/Tesla_T4_Day8/*
```

修改：

```text
README.md（仅追加 Day 8 内容）
```

未修改：

- Day1～Day7 结果；
- 原始模型和权重；
- `PyTorchBackend`；
- `.venv-vla`、`.venv-ort-gpu`；
- PyTorch、CUDA、cuDNN、ONNX Runtime；
- 系统 CUDA/驱动；
- 没有安装 TensorRT。

## 13. 尚未解决的问题

1. 尚未验证 FP16 对 LIBERO 闭环成功率的影响；
2. token 级误差不能直接代表下游 VLA 策略行为；
3. 相对误差在近零参考值处很大，需要结合策略输入敏感度判断；
4. PyTorch FP16 直接 `.half()` 路径数值不可靠；
5. 没有测试 FP16 + CPU I/O Binding；
6. 没有进行 TensorRT 开发。

## 14. 是否值得继续采用 FP16

值得。

理由：

1. E2E 加速 `2.9217×`，收益显著；
2. 设备驻留加速 `2.9829×`，收益显著；
3. 模型大小减半；
4. 显存明显下降；
5. 输出形状、有限性和 cosine similarity 表现良好；
6. 所有执行节点均由 CUDA EP 执行，无 CPU fallback；
7. 没有频繁精度转换或额外复制。

但“值得采用”仅指 ONNX Runtime FP16 视觉前端路径，不包括朴素 PyTorch `.half()` 路径。

## 15. 是否建议下一阶段闭环验证

建议。

下一阶段应优先：

1. 将 ONNX FP16 视觉前端接入受控评测路径；
2. 使用 LIBERO 单任务短闭环验证成功率；
3. 对比 FP32 与 FP16 的成功率差异；
4. 只有成功率无明显下降，才把 FP16 作为默认部署候选；
5. 暂不建议进入 TensorRT。

本轮完成实验、图表、测试和报告后停止。
