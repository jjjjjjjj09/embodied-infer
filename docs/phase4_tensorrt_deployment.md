# 第四阶段 Day 1：TensorRT 环境部署、Engine 构建与真实推理验证

## 1. 本轮结论

已完成独立 TensorRT 环境、ONNX Parser、Engine 构建、Runtime 加载、真实 GPU 推理、数值验证、小规模性能测试和自动化测试。

关键结论：

1. 当前实际 GPU 是 **Tesla V100-SXM2-32GB**，Compute Capability `7.0`，不是历史 T4；
2. V100/SM 7.0 从 TensorRT 10.5 起被移除支持，因此选择 **TensorRT 10.4.0 CUDA 12**；
3. 独立 `.venv-trt` 创建成功，`import tensorrt`、Builder、ONNX Parser 和 CUDA 均正常；
4. FP16 ONNX 可被 Parser 成功解析，无 parser error；
5. 启用 TensorRT FP16 flag 的 Engine 虽然能推理，但输出与 ONNX Runtime FP16 明显不一致；
6. 有限尝试保留位置编号控制链 FP32 后，数值仍未恢复；
7. 最终采用同一 FP16 ONNX 源模型、但**不启用 Builder FP16 flag** 的 Engine，数值与 ORT FP16 高度一致；
8. 最终 Engine 实际为 **FP32-equivalent 权重/计算路径**，不能称为 FP16 TensorRT 加速；
9. 真实推理输出 `(1,64,960)`，无 NaN/Inf；
10. 当前 V100 上 TensorRT 比 ORT FP16 慢，本阶段核心验收是部署链路成功，不是性能超越。

## 2. 实际硬件与软件环境

| 项目 | 实测值 |
|---|---|
| GPU | Tesla V100-SXM2-32GB |
| GPU UUID | `GPU-8ae1c385-583b-fb4c-ea69-0594d79ba3b4` |
| 显存 | 32768 MiB |
| Compute Capability | `7.0` |
| 驱动 | 580.178.04 |
| Python | 3.11.1 |
| PyTorch | `2.7.0+cu126` |
| CUDA | `12.6` |
| cuDNN | `90501` |
| TensorRT | `10.4.0` |
| `.venv-trt` | `/workspace/embodied_infer/.venv-trt` |
| ONNX Parser | `libnvonnxparser.so.10` 可加载 |
| TensorRT Core | `libnvinfer.so.10` 可加载 |
| `trtexec` | 未提供，未视为失败 |
| 磁盘可用 | 约 220 GiB |

所有性能结果均来自当前 V100，没有混用历史 T4 数据。

## 3. TensorRT 版本选择

NVIDIA 官方 10.5 Release Notes 明确：

```text
NVIDIA Volta support (GPUs with compute capability 7.0) has been removed starting with TensorRT 10.5.
```

因此：

- 不使用 10.5、10.13、11.x；
- 选择 `tensorrt==10.4.0`；
- 元包依赖 `tensorrt-cu12==10.4.0`；
- 实际安装：
  - `tensorrt`
  - `tensorrt-cu12`
  - `tensorrt-cu12-libs`
  - `tensorrt-cu12_bindings`

安装命令：

```bash
pip install --extra-index-url https://pypi.nvidia.com 'tensorrt==10.4.0'
```

安装只在 `.venv-trt` 中完成。`.venv-vla` 和 `.venv-ort-gpu` 未安装 TensorRT，未修改其 PyTorch/ORT 版本。

## 4. 独立环境验证

验证结果：

```text
import tensorrt: OK
tensorrt.__version__: 10.4.0
Builder: OK
INetworkDefinition: OK
OnnxParser: OK
CUDA available: True
libnvinfer.so.10: OK
libnvonnxparser.so.10: OK
```

既有环境复核：

```text
.venv-vla:     torch 2.7.0+cu126, CUDA True, tensorrt False
.venv-ort-gpu: torch 2.7.0+cu126, ORT 1.24.1, CUDAExecutionProvider True, tensorrt False
```

## 5. ONNX 到 Engine 构建

新增：

```text
inference/tensorrt/__init__.py
inference/tensorrt/builder.py
inference/tensorrt/runtime.py
```

构建入口：

```text
inference/tensorrt/builder.py::build_engine()
```

流程：

1. 创建 Logger；
2. 创建 Builder；
3. 创建 `EXPLICIT_BATCH` Network；
4. 创建 OnnxParser；
5. 解析已有 FP16 ONNX；
6. 输出 parser error；
7. 创建 BuilderConfig；
8. 设置 workspace 为 4096 MiB；
9. 根据配置选择是否启用 FP16 flag；
10. 使用 `build_serialized_network()` 构建；
11. 序列化 Engine；
12. 重新反序列化 Engine 读取输入输出元数据。

TensorRT 10.4 使用 `build_serialized_network()`，旧 `build_engine()` API 已移除。首次失败日志已保留。

### Engine 构建尝试

| Engine | FP16 flag | 结果 | 数值 |
|---|---|---|---|
| `vision_connector_fp16flag_mismatch.engine` | 是 | 构建成功 | 与 ORT FP16 明显不一致 |
| `vision_connector_constrained_fp16.engine` | 是 + 26 层 FP32 约束 | 构建成功 | 仍与 ORT FP16 明显不一致 |
| `vision_connector_no_fp16_flag.engine` | 否 | 构建成功 | 与 ORT FP16 高度一致 |
| `vision_connector.engine` | 否 | 最终交付 | 与 v2 完全相同 |

最终 Engine 是 `vision_connector_no_fp16_flag.engine` 的副本，SHA256 相同。

### 最终 Engine 信息

| 项目 | 结果 |
|---|---|
| 源 ONNX | `results/phase3/onnx/fp16/vision_connector_fp16_v5.onnx` |
| 源 ONNX SHA256 | `796e5df4...1a88` |
| Engine | `engines/vision_connector.engine` |
| Engine SHA256 | `7c5c2710...6855` |
| Engine 大小 | 393,970,924 bytes，约 376 MiB |
| Parse 耗时 | 0.3844 s |
| 构建耗时 | 6.2002 s |
| Workspace | 4096 MiB |
| FP16 flag | false |
| Strict FP16 | false |
| INT8 | false |
| 实际精度 | FP32-equivalent |
| 输入 | `pixel_values`, `tensor(float)`, `(1,3,512,512)` |
| 输出 | `visual_tokens`, `tensor(float)`, `(1,64,960)` |

Parser errors 为空。

构建过程中的非致命警告：

```text
IShuffleLayer zeroIsPlaceHolder=true ...
Was not able to infer a kOPT value ... Using one(s).
BuilderFlag::kTF32 is set but hardware does not support TF32. Disabling TF32.
```

这些警告不影响构建和真实推理。

## 6. 为什么最终 Engine 不是 FP16 优化

FP16 ONNX 的外部输入/输出为 FP32，内部大部分为 FP16，但位置编号相关控制链保留 FP32/整数类型。

启用 TensorRT FP16 flag 后，输出与 ONNX Runtime FP16 出现明显偏差：

```text
max_abs_error ≈ 18.18
mean_abs_error ≈ 1.55
cosine ≈ 0.887
```

有限尝试把 26 个位置编号控制链相关层强制为 FP32 后，偏差仍未消除。按照“不无限排障、不掩盖误差”的要求，停止 FP16 flag 尝试，选择数值一致的 no-FP16-flag Engine。

因此：

- 本轮完成了 TensorRT Engine 部署；
- 源模型是 FP16 ONNX；
- 最终 Engine 实际不是 FP16 加速；
- 不能把本 Engine 描述为 FP16 TensorRT 优化成果。

## 7. TensorRT Runtime 实现

新增：

```text
inference/tensorrt/runtime.py::TensorRTEngineRunner
```

实现内容：

1. 读取 serialized engine；
2. `trt.Runtime.deserialize_cuda_engine()`；
3. 创建 `IExecutionContext`；
4. 自动发现输入输出名；
5. 检查输入输出 shape/dtype；
6. 使用 PyTorch CUDA Tensor 分配缓冲区；
7. `context.set_tensor_address(name, ptr)`；
8. 使用非默认 `torch.cuda.Stream`；
9. `execute_async_v3(stream.cuda_stream)`；
10. `stream.synchronize()`；
11. 返回 CPU numpy 或 GPU Tensor。

没有编写 CUDA Kernel 或 Plugin。

## 8. 真实输入推理结果

输入：

```text
results/phase3/onnx/benchmark/input_pixel_values.npy
shape = (1,3,512,512)
dtype = float32
```

输出：

| 项目 | 结果 |
|---|---:|
| shape | `(1,64,960)` |
| dtype | `float32` |
| min | -73.7111 |
| max | 29.2749 |
| mean | -0.2262 |
| std | 4.2190 |
| NaN | 无 |
| Inf | 无 |

已保存：

```text
outputs/tensorrt_final_output.npy
```

## 9. 数值一致性

参考：

```text
outputs/onnxruntime_fp16_reference.npy
```

阈值在比较前确定：

```text
max_abs_error <= 0.12
mean_abs_error <= 0.01
cosine_similarity >= 0.9999
```

依据：Day8 中 FP16 ONNX 与 FP32 参考的实测误差量级。该阈值仅用于视觉前端输出筛查，不代表完整 VLA 任务容差。

结果：

| 项目 | 结果 |
|---|---:|
| 形状一致 | 是 |
| 最大绝对误差 | 0.099472 |
| 平均绝对误差 | 0.006688 |
| Cosine Similarity | 0.9999973 |
| NaN | 无 |
| Inf | 无 |
| 结论 | 通过 |

该结果只说明视觉前端具备初步部署可行性，不能宣称完整 SmolVLA 闭环成功率不变。

## 10. 小规模性能测试

设置：

- 5 次预热；
- 20 次正式推理；
- batch size 1；
- 同一真实输入；
- 当前 V100。

### TensorRT

| 口径 | 平均 | P50 | P95 | 吞吐量 |
|---|---:|---:|---:|---:|
| CPU→GPU→CPU | 22.5294 ms | 22.1314 ms | 23.0604 ms | 44.3865 sample/s |
| GPU 常驻 | 22.0819 ms | 21.5305 ms | 22.1971 ms | 45.2860 sample/s |

其他：

| 项目 | 结果 |
|---|---:|
| Engine 加载 | 0.6078 s |
| 首次推理 | 0.0762 s |
| 进程显存加载后 | 880 MiB |
| 进程显存基准后 | 922 MiB |

### 同 GPU ONNX Runtime FP16 基线

| 口径 | 平均 | P95 | 吞吐量 |
|---|---:|---:|---:|
| CPU→GPU→CPU | 11.0400 ms | 11.2625 ms | 90.5795 sample/s |
| GPU 常驻 | 10.1720 ms | 10.3916 ms | 98.3092 sample/s |

### 对比

| 比较 | 加速比 |
|---|---:|
| TensorRT vs ORT FP16 E2E | `0.4900×` |
| TensorRT vs ORT FP16 GPU 常驻 | `0.4606×` |

TensorRT 当前更慢。重要原因：

1. 最终 Engine 是 FP32-equivalent；
2. 对比对象是 FP16 ONNX Runtime；
3. V100 不支持 TF32；
4. 本轮没有做 C++/CUDA graph/多 stream 等深度优化。

本阶段目标不是追求 TensorRT 比 ORT 更快，而是完成真实可解释部署链路。

## 11. 自动化测试

新增：

```text
tests/test_phase4_tensorrt.py
```

覆盖：

1. Engine 文件存在和加载；
2. 缺失 Engine 的明确异常；
3. 输入 shape 检查；
4. 输入 dtype 检查；
5. 输出 shape 检查；
6. NaN/Inf 检查；
7. 性能统计工具；
8. TensorRT 不可用时的明确错误提示。

实际结果：

```text
7 passed in 4.45s
```

## 12. 结果文件

```text
results/phase4/tensorrt_initial/Tesla_V100_SXM2_32GB_run01/
├── environment_snapshot.json
├── installation_report.json
├── engine_build_report.json
├── engine_build_report_v3.json
├── engine_metadata.json
├── numerical_validation.json
├── inference_latency.csv
├── inference_summary.json
├── ort_fp16_v100_baseline.json
├── engines/
│   ├── vision_connector.engine
│   ├── vision_connector_no_fp16_flag.engine
│   ├── vision_connector_fp16flag_mismatch.engine
│   └── vision_connector_constrained_fp16.engine
├── outputs/
│   ├── onnxruntime_fp16_reference.npy
│   ├── onnxruntime_fp16_v100_output.npy
│   ├── tensorrt_final_output.npy
│   ├── tensorrt_smoke_output.npy
│   ├── tensorrt_v2_output.npy
│   └── tensorrt_v3_output.npy
├── logs/
└── plots/
    └── 01_latency_comparison.png
```

失败日志和失败 Engine 均保留，未删除。

## 13. 新增和修改文件

新增：

```text
.venv-trt/
inference/tensorrt/__init__.py
inference/tensorrt/builder.py
inference/tensorrt/runtime.py
scripts/benchmark_tensorrt.py
scripts/benchmark_ort_fp16_v100.py
tests/test_phase4_tensorrt.py
docs/phase4_tensorrt_deployment.md
results/phase4/tensorrt_initial/*
```

修改：

```text
README.md（仅追加 Phase4 内容）
```

未修改：

- Day1～Day9 结果；
- 原始模型权重；
- FP32/FP16 ONNX 模型；
- `PyTorchBackend`；
- ONNX Runtime 后端默认行为；
- `.venv-vla`、`.venv-ort-gpu`；
- CUDA/cuDNN/驱动；
- 动作裁剪或闭环逻辑。

未安装 TensorRT C++ SDK，未提交 Git。

## 14. 当前限制

1. 最终 Engine 不是 FP16；
2. 当前 GPU 是 V100，不是历史 T4；
3. TensorRT 比当前 ORT FP16 慢；
4. 没有 trtexec；
5. 没有动态 shape；
6. 没有 C++/CUDA graph/多 stream 深度优化；
7. 没有接入完整 SmolVLA 闭环；
8. 没有 INT8/INT4；
9. Engine 不保证跨 GPU/跨 TensorRT 版本可移植。

## 15. 是否完成本阶段验收

完成核心工程验收：

- 独立环境；
- 版本兼容；
- ONNX Parser；
- Engine 构建；
- 序列化保存；
- Runtime 加载；
- 真实输入 GPU 推理；
- 数值一致性；
- 小规模性能测试；
- pytest；
- 文档。

但未完成性能意义上的 FP16 TensorRT 优化：最终 Engine 实际为 FP32-equivalent，且比 ORT FP16 慢。这点如实记录。

## 16. 下一阶段正式 Benchmark 建议

1. 优先解决 TensorRT FP16 与位置编号控制链的精度冲突；
2. 可在 ONNX 中进一步隔离控制链，或把视觉主干与控制链拆成两个子图；
3. 在同一 V100、同一输入、同一精度口径下做正式 benchmark；
4. 比较 ORT FP16、TensorRT FP32-equivalent、TensorRT 真 FP16（若可行）；
5. 只有 TensorRT 真 FP16 数值通过且明显更快，才值得接入闭环；
6. 不建议基于当前 FP32-equivalent Engine 替换默认视觉后端。

## 17. 核心代码与面试知识点

需要掌握：

1. `tensorrt.Builder` / `NetworkDefinition` / `OnnxParser`；
2. `build_serialized_network()` 与旧 API 的区别；
3. `IBuilderConfig`、`MemoryPoolType.WORKSPACE`、FP16 flag；
4. `deserialize_cuda_engine()` 和 `IExecutionContext`；
5. `set_tensor_address()` 与显式 GPU buffer；
6. `execute_async_v3()` 与 CUDA Stream；
7. 序列化 Engine 的平台/版本绑定；
8. ONNX 混合精度与 TensorRT 精度策略的关系；
9. 为什么“能构建”不等于“数值正确”；
10. 为什么同 GPU、同输入、同精度口径才有可比性；
11. 为什么 Engine 构建警告需要保留；
12. 为什么 FP16 flag 不能无条件全局启用。

本轮完成核心目标后停止，不自动进入下一阶段。
