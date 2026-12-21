# 第三阶段 Day 3：SmolVLA 视觉前端 ONNX 导出

## 1. 本轮结论

已成功完成：

1. `vision_model + connector` 组合模块导出为 ONNX；
2. `onnx.checker.check_model()` 通过；
3. ONNX Runtime `CPUExecutionProvider` 成功加载并推理；
4. 使用同一份真实仿真观测完成数值比较；
5. PyTorch FP32 wrapper 与 ONNX Runtime CPU 输出高度一致。

限制结论：

- 本轮只验证 CPU ONNX Runtime，**不代表 GPU 加速**；
- 原始视觉模块权重/计算为 BF16，导出的模型是 BF16 权重复制后转 FP32 的版本；
- BF16 原始输出与 FP32 副本输出存在明显差异，必须如实记录；
- 没有安装 TensorRT，没有修改 PyTorchBackend 或原始模型权重，没有运行 LIBERO 闭环。

## 2. 环境

| 项目 | 实测值 |
|---|---|
| Python | 3.11.1 |
| PyTorch | 2.7.0+cu126 |
| CUDA | 可用 |
| GPU | Tesla T4 |
| ONNX | 1.23.2（本轮安装） |
| ONNX Runtime | 1.24.1（未升级） |
| ONNX Runtime Providers | `AzureExecutionProvider`, `CPUExecutionProvider` |
| CUDAExecutionProvider | 不可用 |
| TensorRT | 未安装 |

安装命令只针对 `onnx`，并使用 `--no-deps`，避免升级 PyTorch、ONNX Runtime、NumPy 等依赖。

## 3. 导出对象

实际导出接口：

```text
输入:  pixel_values (1, 3, 512, 512), float32
输出:  visual_tokens (1, 64, 960), float32
```

组合模块：

```python
hidden = vision_model(pixel_values=pixel_values).last_hidden_state
visual_tokens = connector(hidden)
```

源码依据：

- `SmolVLMWithExpertModel.embed_image()`；
- `SmolVLMVisionTransformer.forward()`；
- `SmolVLMConnector.forward()`。

真实输入来源：

```text
results/phase3/pytorch_optimization/Tesla_T4_inference/reference_observation.pt
```

输入经过：

```text
LeRobot preprocessor
→ SmolVLAPolicy.prepare_images()
→ resize_with_pad 到 512×512
→ [-1, 1] 归一化
```

## 4. 实现方式

新增：

```text
inference/onnx/wrapper.py
inference/onnx/export.py
inference/onnx/__init__.py
```

`VisionConnectorOnnxWrapper`：

- 深拷贝 `vision_model` 与 `connector`；
- 将副本放到 CPU 并转成 FP32；
- 不修改原始 `policy.model`；
- 将 attention 实现固定为 eager，降低 SDPA symbolic 导出风险；
- 导出时只接受 `pixel_values`，返回单个 Tensor。

导出过程中遇到一次 ONNX Runtime 加载错误：

```text
Type 'tensor(float)' of input parameter (/vision_model/embeddings/ScatterND_output_0)
of operator (Gather) ... is invalid
```

原因：HuggingFace 视觉 patch embedding 把 `position_ids` 保留为 float，而 ONNX `Gather` 索引必须是整数。

处理方式：只在 wrapper 深拷贝中给 `position_embedding` 增加 `indices.long()` 转换，不修改模型源码或原始权重。修复后导出成功。

## 5. 导出结果

| 项目 | 结果 |
|---|---|
| ONNX 文件 | `results/phase3/onnx/exported_models/vision_connector.onnx` |
| Opset | 17 |
| 导出耗时 | 6.986 s |
| 文件大小 | 374.88 MB |
| ONNX checker | 通过 |
| ONNX Runtime 加载 | 成功 |
| Provider | CPUExecutionProvider |

当前导出为固定 batch 模型：

- batch = 1；
- 图像 = 512×512；
- 输出 token 数 = 64；
- 输出 hidden size = 960。

没有声明 dynamic axes，避免固定 shape 之外的不确定性。

## 6. 数值验证

### 6.1 PyTorch FP32 wrapper vs ONNX Runtime CPU

| 指标 | 结果 |
|---|---:|
| 形状一致 | 是，`(1,64,960)` |
| 最大绝对误差 | `9.155e-05` |
| 平均绝对误差 | `7.650e-06` |
| NaN | 无 |
| Inf | 无 |

结论：ONNX 导出与 ONNX Runtime CPU 执行在 FP32 路径上正确。

### 6.2 原始 BF16 视觉模块 vs FP32 wrapper / ONNX Runtime CPU

| 对比 | 最大绝对误差 | 平均绝对误差 |
|---|---:|---:|
| BF16 原始 vs FP32 副本 | 18.045 | 1.551 |
| BF16 原始 vs ONNX Runtime CPU | 18.045 | 1.551 |

这组误差明显偏大，不能忽略。

进一步对照：

| 对比 | 结论 |
|---|---|
| BF16 GPU vs BF16 GPU | 完全一致 |
| BF16 GPU vs FP32 GPU | 同样出现约 18.045 / 1.551 的误差 |
| FP32 CPU vs FP32 GPU | 基本一致 |
| 普通 FP32 副本 vs wrapper FP32 | 最大差 `5.34e-05` |

结论：大误差来自 **BF16→FP32 权重与计算路径转换**，不是 ONNX 导出、CPU/GPU 或 wrapper 的索引转换引入。

因此：

- 当前 ONNX 模型是一个可验证的 FP32 视觉前端；
- 它不是原始 BF16 视觉模块的严格数值等价替代；
- 后续若要把该 ONNX 模块接入闭环，必须重新评测任务成功率；
- 不能直接声称 ONNX 模块保持了原 SmolVLA 的任务效果。

## 7. 当前问题

1. ONNX Runtime 没有 CUDAExecutionProvider，本轮 CPU 结果不能说明 GPU 收益。
2. 固定 batch/shape：当前只验证 `(1,3,512,512)`。
3. BF16→FP32 导致视觉输出明显变化，后续需决定：
   - 接受 FP32 路径并重新评测闭环；
   - 或研究 FP16/BF16 ONNX 导出方案。
4. 没有测 ONNX Runtime 延迟；本轮只做导出与数值正确性验证。
5. 没有做 TensorRT。
6. 没有替换 `PyTorchBackend` 的视觉路径。

## 8. 结果文件

```text
results/phase3/onnx/
├── environment_snapshot.json
├── export_report.json
├── numerical_validation.json
└── exported_models/
    └── vision_connector.onnx
```

导出日志：

```text
results/onnx_export.log
```

## 9. 下一步建议

1. 先决定是否接受 FP32 视觉前端；
2. 若接受，替换 `PyTorchBackend` 中的视觉前端并重新跑闭环成功率；
3. 若不接受，尝试 FP16 导出或保持 BF16 专用路径；
4. 安装支持 CUDAExecutionProvider 的 ONNX Runtime 后再测 GPU 延迟；
5. 只有 ONNX GPU 延迟和任务成功率都达标，才考虑 TensorRT；
6. 下一阶段不要从 `denoise_step` 或整个策略开始导出，仍优先围绕视觉前端验证。

本轮停止，不自动开展下一阶段。
