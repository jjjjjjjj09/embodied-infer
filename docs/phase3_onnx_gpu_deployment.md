# 第三阶段 Day 6：ONNX Runtime GPU 部署

## 1. 本轮结论

已完成独立 ONNX Runtime GPU 环境部署，并完成一次真实 GPU 推理冒烟测试。

关键结果：

- 新建 `.venv-ort-gpu`，未修改 `.venv-vla`；
- 仅在独立环境中安装 `onnxruntime-gpu==1.24.1`，使用 `--no-deps`；
- 先导入 `torch` 再导入 `onnxruntime`，实际出现 `CUDAExecutionProvider`；
- 使用真实输入 `(1,3,512,512)` 和已有 ONNX 模型完成一次 CUDA 推理；
- 输出形状为 `(1,64,960)`，无 NaN/Inf；
- ORT profiling 显示 466 个 Node 事件全部由 `CUDAExecutionProvider` 执行，CPU Node 数为 0；
- 单次推理耗时 247.17 ms，会话加载耗时 0.954 s；
- 推理后 GPU 占用相对基线增加约 1056 MiB。

这是单次冒烟验证，不是性能基准，也不能与 Day 4 的 20 次 CPU 基准直接做稳定性结论比较。

## 2. 创建独立环境

创建命令：

```bash
cd /workspace/embodied_infer

/root/.pyenv/versions/3.11.1/bin/python3.11 \
  -m venv --system-site-packages .venv-ort-gpu

.venv-ort-gpu/bin/pip install --no-deps onnxruntime-gpu==1.24.1
```

使用 `--system-site-packages` 是为了复用系统中 PyTorch 自带的 CUDA 12.8/cuDNN 9.x 动态库，不安装或升级 PyTorch、CUDA、cuDNN。

安装前实际检查：

| 项目 | 结果 |
|---|---|
| `.venv-vla` 中 torch | `2.7.0+cu126`，来自系统 site-packages |
| `.venv-vla` 中 ORT | `1.24.1`，来自系统 site-packages |
| 原 ORT Provider | `AzureExecutionProvider`, `CPUExecutionProvider` |
| `.venv-ort-gpu` 是否存在 | 否 |

安装后实际导入路径：

| 项目 | 结果 |
|---|---|
| `ort.__file__` | `/workspace/embodied_infer/.venv-ort-gpu/lib/python3.11/site-packages/onnxruntime/__init__.py` |
| `torch.__file__` | `/root/.pyenv/versions/3.11.1/lib/python3.11/site-packages/torch/__init__.py` |
| `onnxruntime-gpu` 元数据版本 | `1.24.1` |
| ORT CUDA 构建版本 | `12.8` |
| ORT package name | `onnxruntime-gpu` |

说明独立环境中的 GPU ORT 成功覆盖了 Python 导入路径，且 PyTorch 仍来自原系统环境。

安装后再次检查 `.venv-vla`：

```text
torch 2.7.0+cu126
onnxruntime 1.24.1
providers ['AzureExecutionProvider', 'CPUExecutionProvider']
```

原 CPU 环境未受影响。

## 3. Provider 验证

严格按“先导入 torch，再导入 onnxruntime”的顺序。

实测结果：

| 检查项 | 结果 |
|---|---|
| `torch.cuda.is_available()` | `True` |
| `torch.__version__` | `2.7.0+cu126` |
| `torch.version.cuda` | `12.6` |
| `torch.backends.cudnn.version()` | `90501` |
| `ort.__version__` | `1.24.1` |
| `ort.get_available_providers()` | `TensorrtExecutionProvider`, `CUDAExecutionProvider`, `CPUExecutionProvider` |

`CUDAExecutionProvider` 已实际出现。

说明：

- `TensorrtExecutionProvider` 是 `onnxruntime-gpu` wheel 中列出的 Provider；
- 本轮没有安装 TensorRT，也没有使用 TensorRT；
- 模型 Session 明确只请求 `CUDAExecutionProvider`；
- 没有运行 LIBERO 闭环。

## 4. 实际模型 GPU 推理

模型：

```text
results/phase3/onnx/exported_models/vision_connector.onnx
```

真实输入：

```text
results/phase3/onnx/benchmark/input_pixel_values.npy
```

输入实测：

```text
shape = (1, 3, 512, 512)
dtype = float32
```

过程：

1. `InferenceSession(..., providers=['CUDAExecutionProvider'])`；
2. 检查 `session.get_providers()`；
3. 执行一次 `session.run()`；
4. `torch.cuda.synchronize()` 后读取显存；
5. 开启 ORT profiling 检查节点实际 Provider。

结果：

| 项目 | 结果 |
|---|---|
| 请求的 Provider | `CUDAExecutionProvider` |
| `session.get_providers()` | `CUDAExecutionProvider`, `CPUExecutionProvider` |
| 会话加载耗时 | 0.954089 s |
| 单次推理耗时 | 247.17 ms |
| 输出形状 | `(1,64,960)` |
| 输出 dtype | `float32` |
| NaN 数量 | 0 |
| Inf 数量 | 0 |
| 输出均值 | -0.226228684 |
| 输出标准差 | 4.219042778 |

ORT 1.24.1 即使只请求 CUDA Provider，`get_providers()` 仍自动列出 CPU Provider。因此不能只看 Session Provider 判断实际执行位置。本轮进一步解析了 profiling 文件。

## 5. CUDA 执行节点确认

ORT profiling 文件记录了 466 个 Node 事件。

逐节点 Provider 分布：

```text
CUDAExecutionProvider: 466
CPUExecutionProvider: 0
```

结论：

- 所有 profiled Node 均分配给 `CUDAExecutionProvider`；
- 没有发现 CPU fallback；
- 首个 Conv、Reshape、Transpose、Add、LayerNormalization 等节点均在 CUDA Provider 上执行。

主要算子分布：

| 算子 | 次数 |
|---|---:|
| Reshape | 148 |
| Gemm | 72 |
| Mul | 72 |
| Transpose | 51 |
| Add | 48 |
| LayerNormalization | 24 |
| MatMul | 13 |
| FusedMatMul | 12 |
| BiasSoftmax | 12 |
| Tanh | 12 |
| Conv | 1 |
| SkipLayerNormalization | 1 |

profiling 记录的节点耗时合计约 239.357 ms，与单次 wall time 247.17 ms 接近。

## 6. GPU 显存变化

使用 `torch.cuda.mem_get_info()` 读取 NVIDIA 驱动报告的显存。ORT 分配不在 PyTorch caching allocator 内，因此使用空闲显存变化衡量。

| 阶段 | 空闲显存 | 总显存 |
|---|---:|---:|
| PyTorch CUDA 初始化后基线 | 15824.62 MiB | 15929.56 MiB |
| ORT Session 加载后 | 15290.62 MiB | 15929.56 MiB |
| GPU 推理并同步后 | 14768.62 MiB | 15929.56 MiB |

变化：

| 项目 | 结果 |
|---|---:|
| Session 加载导致空闲显存减少 | 534 MiB |
| Session + 单次推理后空闲显存减少 | 1056 MiB |

## 7. 与原 CPU 环境的关系

修改后的环境：

```text
.venv-ort-gpu
```

未修改：

- `.venv-vla`；
- 原 CPU 版 `onnxruntime`；
- PyTorch；
- CUDA Toolkit；
- cuDNN；
- GPU 驱动；
- 系统动态库路径；
- 原始模型；
- `PyTorchBackend`；
- 已有 ONNX 模型和基准结果。

安装后原 `.venv-vla` 实测仍为：

```text
onnxruntime 1.24.1
providers ['AzureExecutionProvider', 'CPUExecutionProvider']
```

## 8. 结果文件

```text
results/phase3/onnx/gpu_smoke_test/
├── environment_snapshot.json
├── provider_check.json
├── gpu_inference_result.json
├── execution_provider_report.json
├── profile_gpu_2026-12-14_20-05-23.json
└── profile_gpu_2026-12-14_20-07-05.json
```

最终结果对应 `profile_gpu_2026-12-14_20-07-05.json`。另一个 profile 是首次 CUDA 推理时产生的验证记录。

## 9. 当前结论与限制

本轮成功：

1. 独立 GPU 环境部署成功；
2. CUDA Provider 可用；
3. 真实输入下 GPU 推理成功；
4. 输出形状和数值有效；
5. profiling 确认所有节点实际运行在 CUDA Provider。

限制：

- 只做了 1 次 GPU 推理；
- 没有做 GPU 性能基准；
- 没有替换 `PyTorchBackend`；
- 没有运行 LIBERO 闭环；
- 没有安装 TensorRT；
- 没有训练或导出新模型；
- 没有提交 Git。

本轮达到“一次真实 GPU 推理成功”的停止条件，立即停止。
