# 第三阶段 Day 7：T4 上的 ONNX Runtime GPU 性能对比

## 1. 结论

在 Tesla T4 上完成了四组正式实验：

- B0：PyTorch GPU FP32；
- B1：ONNX Runtime GPU FP32；
- B2A：ONNX Runtime GPU FP32 + CPU 输入/输出 I/O Binding；
- B2B：ONNX Runtime GPU FP32 + GPU 常驻 I/O Binding。

每组 10 次预热、50 次正式推理。

核心结论：

1. 相同 CPU→GPU→CPU 数据传输口径下，B1 比 B0 平均延迟低 `1.40%`，加速约 `1.0142×`，收益很小；
2. B2A CPU I/O Binding 比普通 B1 慢 `0.75%`，没有实际收益；
3. B2B GPU 常驻 I/O Binding 平均 `75.9644 ms`，但这是设备驻留口径，不能与 CPU→GPU→CPU 结果直接计算加速比；
4. ONNX Runtime 与普通 PyTorch 的显存占用不同：PyTorch 进程约 `1476–1488 MiB`，ORT 约 `672–1198 MiB`；
5. 三组相同口径的数值一致性均通过 `1e-3` 阈值；
6. 当前不建议仅为了该视觉前端推理速度而进入 TensorRT 阶段。

## 2. 环境与一致性检查

| 项目 | 实测值 |
|---|---|
| GPU | Tesla T4 |
| 驱动 | 580.178.04 |
| PyTorch | `2.7.0+cu126` |
| CUDA | `12.6` |
| cuDNN | `90501` |
| ONNX Runtime | `1.24.1` |
| Provider | `CUDAExecutionProvider` 可用 |
| Python | 3.11.1 |
| 虚拟环境 | `.venv-ort-gpu` |
| 精度 | FP32 |
| 输入 | `(1,3,512,512)` |
| 输出 | `(1,64,960)` |

GPU 实际型号确认为 Tesla T4，CUDA Provider 可用，实验未中止。

### FP32 权重一致性

B0 没有使用原始 BF16 模型，也没有随机初始化。

实际复用路径：

```python
policy, _, model_path = load_policy_for_input(CONFIG)
wrapper = VisionConnectorOnnxWrapper.from_policy(
    policy, device="cuda", dtype=torch.float32
)
```

与 Day 3 `inference/onnx/export.py` 的权重转换路径相同：

- 从同一 checkpoint 加载；
- 深拷贝 `vision_model` 与 `connector`；
- 转为 FP32；
- 固定 eager attention；
- 包装 `position_embedding` 的 long 索引；
- 不修改原始模型权重。

`.venv-ort-gpu` 没有 LeRobot/Transformers，因此通过进程级 `PYTHONPATH` 只复用 `.venv-vla` 的现成依赖；ORT GPU 仍从 `.venv-ort-gpu` 加载。没有安装、卸载或升级任何包。

## 3. 实验方法

### 3.1 计时口径

严格区分三种口径：

| 口径 | 含义 | 适用对象 |
|---|---|---|
| `e2e_cpu_to_cpu` | CPU numpy 输入 → GPU → CPU numpy 输出 | B0、B1、B2A，可公平比较 |
| `gpu_compute` | CUDA Event 或 ORT profiling node time | B0 用 CUDA Event；ORT 用 profiling，不能与 E2E 混用 |
| `device_resident` | 输入/输出均在 GPU，绑定 GPU 指针 | B2B，单独统计 |

B0 和 B1 均包含相同的数据传输范围：CPU 输入传到 GPU，GPU 计算，结果取回 CPU。不能把 B2B 的设备驻留时间包装成 CPU→GPU→CPU 加速。

### 3.2 后端实现

新增 `inference/onnx/backend.py`，提供：

- `load()`；
- `infer()`；
- `get_device()`；
- `get_stats()`；
- 普通 CUDA 推理；
- CPU I/O Binding；
- GPU 常驻 I/O Binding；
- 输入形状与 dtype 检查；
- 输出形状检查；
- 异常输入处理；
- 推理耗时统计。

没有替换或修改 `PyTorchBackend`。

CPU I/O Binding 实现中发现：ORT 的 CPU `bind_input` 会在绑定时复制缓冲区内容，因此必须在输入写入后重新创建绑定。修复后小模型三种路径输出完全一致。

GPU I/O Binding 直接绑定 CUDA Tensor 的 `data_ptr`，输出也绑定到 CUDA Tensor。

## 4. 正式性能结果

### 4.1 相同 E2E 口径

| 后端 | 加载时间 | 平均延迟 | P50 | P95 | P99 | 最小 | 最大 | 吞吐量 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 PyTorch GPU FP32 | 22.6639 s | 76.9402 ms | 77.0135 ms | 77.5870 ms | 78.0607 ms | 75.7855 ms | 78.1070 ms | 12.9971 sample/s |
| B1 ORT GPU FP32 | 0.5408 s | 75.8640 ms | 75.8893 ms | 76.3692 ms | 76.7263 ms | 74.7901 ms | 76.8268 ms | 13.1815 sample/s |
| B2A ORT CPU I/O Binding | 0.6820 s | 76.4367 ms | 76.3614 ms | 77.4634 ms | 78.3115 ms | 75.0889 ms | 78.5531 ms | 13.0827 sample/s |

B0 的加载时间包含完整 policy/preprocessor 加载和 FP32 wrapper 转换；ORT 只加载视觉前端 ONNX，两者加载时间不完全等价。

### 4.2 CUDA 事件计算耗时

B0 使用 CUDA Event 测量纯 GPU 计算：

| 项目 | 结果 |
|---|---:|
| 平均 | 75.6312 ms |
| P50 | 75.9 ms 量级 |
| E2E 平均 | 76.9402 ms |
| E2E − GPU 计算 | 约 1.31 ms |

该差值包含输入 H2D、输出 D2H 和同步开销，但不能拆成单次精确传输耗时。

### 4.3 GPU 常驻 I/O Binding

B2B：

| 项目 | 结果 |
|---|---:|
| 平均 | 75.9644 ms |
| P50 | 75.7376 ms |
| P95 | 77.2016 ms |
| P99 | 78.2625 ms |
| 最小 | 75.1013 ms |
| 最大 | 78.9535 ms |
| 吞吐量 | 13.1641 sample/s |

说明：

- 输入 Tensor 常驻 GPU；
- 输出绑定到 GPU Tensor；
- 运行 `run_with_iobinding()`；
- 每次仍包含一次 GPU→GPU 拷贝，将源输入写入已绑定输入缓冲；
- 不包含 H2D/D2H；
- 不能与 B0/B1/B2A 直接计算加速比。

## 5. 加速比分析

### 5.1 ONNX Runtime GPU vs PyTorch GPU

相同 E2E 口径：

```text
B0 平均延迟 = 76.9402 ms
B1 平均延迟 = 75.8640 ms
```

结果：

- 加速比：`1.0142×`
- 延迟降低：`1.40%`

结论：ONNX Runtime GPU 略快，但收益非常有限，接近测量波动范围。不能称为显著加速。

### 5.2 I/O Binding 效果

相同 E2E 口径：

```text
B1 平均延迟   = 75.8640 ms
B2A 平均延迟  = 76.4367 ms
```

结果：

- B2A/B1 加速比：`0.9925×`
- B2A 延迟增加：`0.75%`

结论：CPU 输入/输出 I/O Binding 没有减少端到端开销，反而略慢。原因是：

1. 每次推理需要重建 CPU binding；
2. 输入仍必须 H2D，输出仍必须 D2H；
3. 3 MiB 输入和约 0.24 MiB 输出拷贝相对 76 ms 计算量很小；
4. 计算本身占主导。

GPU 常驻 I/O Binding 的平均为 `75.9644 ms`，与普通 ORT 的 `75.8640 ms` 接近，没有观察到明显设备驻留收益。

## 6. 数值一致性

以 B0 为参考，阈值 `1e-3`：

| 对比 | 最大绝对误差 | 平均绝对误差 | NaN | Inf | 结果 |
|---|---:|---:|---|---|---|
| B1 vs B0 | `4.5776e-05` | `4.9318e-06` | 0 | 0 | 通过 |
| B2A vs B0 | `4.5776e-05` | `4.9318e-06` | 0 | 0 | 通过 |
| B2B vs B0 | `4.5776e-05` | `4.9318e-06` | 0 | 0 | 通过 |

三种 ONNX 路径的输出形状均为 `(1,64,960)`。

## 7. GPU 显存

### 7.1 进程级 GPU 显存（nvidia-smi）

| 后端 | Session/模型加载后 | 基准结束后 |
|---|---:|---:|
| B0 PyTorch GPU FP32 | 1476 MiB | 1488 MiB |
| B1 ORT GPU FP32 | 672 MiB | 1194 MiB |
| B2A ORT CPU I/O Binding | 678 MiB | 1198 MiB |
| B2B ORT GPU I/O Binding | 684 MiB | 1196 MiB |

### 7.2 PyTorch allocator 统计

| 后端 | allocated | reserved | 峰值 allocated | 峰值 reserved |
|---|---:|---:|---:|---:|
| B0 加载后 | 375.72 MiB | 1358 MiB | 1281.55 MiB | 1358 MiB |
| B0 基准后 | 387.58 MiB | 1358 MiB | 505.58 MiB | 1358 MiB |
| B1 基准后 | 8.12 MiB | 20 MiB | 8.12 MiB | 20 MiB |
| B2A 基准后 | 8.12 MiB | 20 MiB | 8.12 MiB | 20 MiB |
| B2B 基准后 | 14.36 MiB | 22 MiB | 14.36 MiB | 22 MiB |

说明：

- ORT 的显存分配不经过 PyTorch caching allocator；
- PyTorch allocator 统计对 ORT 只反映测试上下文，不代表 ORT 模型显存；
- 进程级 nvidia-smi 数据更适合比较总体占用；
- B0 峰值包含加载完整 policy 时的临时显存；重置统计后，推理阶段峰值约 505.58 MiB。

## 8. Profiling 验证

三种 ORT 路径均使用独立 profiling session 运行一次。

| Profile | Node 事件数 | Provider 分布 | 全部 CUDA |
|---|---:|---|---|
| B1 standard | 466 | `CUDAExecutionProvider: 466` | 是 |
| B2A CPU I/O Binding | 466 | `CUDAExecutionProvider: 466` | 是 |
| B2B GPU I/O Binding | 466 | `CUDAExecutionProvider: 466` | 是 |

主要算子：

```text
Reshape 148
Gemm 72
Mul 72
Transpose 51
Add 48
LayerNormalization 24
MatMul 13
FusedMatMul 12
BiasSoftmax 12
Tanh 12
Conv 1
SkipLayerNormalization 1
```

没有发现 CPU fallback。

ORT profiling 的 node time 与 wall-clock 口径不同，不作为 E2E 加速依据。

## 9. 自动化测试

测试文件：

```text
tests/test_phase3_onnx_gpu.py
```

使用 ORT 自带 `sigmoid.onnx`，不加载 374 MB 真实模型。

覆盖：

1. CUDA Provider 检查；
2. ONNX GPU 模型加载；
3. 输入形状检查；
4. 输出形状检查；
5. I/O Binding 输出一致性；
6. 异常输入处理。

实际结果：

```text
6 passed in 2.64s
```

## 10. 新增和修改文件

新增：

```text
inference/onnx/backend.py
inference/onnx/gpu_benchmark.py
tests/test_phase3_onnx_gpu.py
docs/phase3_onnx_gpu_benchmark_t4.md
results/phase3/onnx/gpu_benchmark/Tesla_T4_Day7/*
```

修改：

```text
README.md（仅追加 Day 7 章节并更新过时的 ONNX 状态描述）
```

未修改：

- 原始模型权重；
- 原有 `PyTorchBackend`；
- 第一、二阶段代码；
- Day 1～Day 6 结果；
- `.venv-vla`；
- CUDA/cuDNN/驱动；
- PyTorch/ORT 版本；
- 系统动态库。

## 11. 结果文件

```text
results/phase3/onnx/gpu_benchmark/Tesla_T4_Day7/
├── gpu_benchmark.csv
├── gpu_benchmark_summary.json
├── numerical_validation.json
├── environment_snapshot.json
├── provider_profile.json
├── profile_b1_standard.json
├── profile_b2a_cpu_binding.json
├── profile_b2b_gpu_binding.json
└── plots/
    ├── 01_mean_latency.png
    ├── 02_latency_percentiles.png
    ├── 03_throughput.png
    ├── 04_gpu_memory.png
    └── 05_iobinding_effect.png
```

日志：

```text
results/gpu_benchmark_day7.log
```

## 12. 尚未解决的问题

1. 不知道 CUDA→GPU 与 GPU→CPU 拷贝的独立耗时；当前只测量了相同范围的 E2E 差值；
2. B2B 每次仍有一次 GPU→GPU 输入拷贝，不是理论最小 binding 路径；
3. ORT profiling node time 与 wall-clock 口径不同，不适合作为 GPU kernel 纯耗时；
4. ONNX Runtime GPU 相比 PyTorch GPU 只有约 1.4% E2E 收益；
5. I/O Binding 没有带来可测收益；
6. 没有运行 LIBERO 闭环；
7. 没有做 TensorRT。

## 13. 是否进入 TensorRT 阶段

当前不建议。

原因：

1. ORT GPU 相对 PyTorch GPU 的 E2E 收益仅 `1.0142×`；
2. I/O Binding 没有收益；
3. 当前瓶颈主要是模型计算本身，而非输入/输出拷贝；
4. 没有闭环成功率数据；
5. TensorRT 引入 FP16/INT8、calibration 和引擎构建成本，收益尚不明确。

建议下一阶段优先：

- 先明确是否需要端到端闭环加速；
- 再测完整视觉前端在 FP16 下的精度/速度；
- 只有在 FP16/FP8 或 TensorRT 显示显著收益且数值风险可控时，才进入 TensorRT。

本轮完成实验、图表、测试和报告后停止。
