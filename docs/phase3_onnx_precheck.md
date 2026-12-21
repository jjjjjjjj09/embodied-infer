# 第三阶段 Day 2：ONNX 导出前置检查

## 1. 本轮范围

本轮只做检查和分析：

- 没有安装 ONNX、TensorRT 或 ONNX Runtime GPU；
- 没有导出任何 ONNX 模型；
- 没有修改 `PyTorchBackend`；
- 没有修改模型代码；
- 没有重新运行 LIBERO 闭环；
- 没有修改第一、二、三阶段已有实验结果。

目标只有一个：确认下一阶段最值得尝试的 ONNX 导出对象。

## 2. 实际运行环境

| 项目 | 实测值 |
|---|---|
| Python | 3.11.1 |
| 虚拟环境 | `.venv-vla` |
| PyTorch | 2.7.0+cu126 |
| GPU | Tesla T4 |
| Compute Capability | 7.5 |
| CUDA | 可用 |
| 显存 | 约 15 GiB |
| 当前推荐推理配置 | FP16 autocast + 10 步去噪 |

## 3. ONNX 依赖检查结果

| 依赖 | 状态 | 说明 |
|---|---|---|
| `onnx` | **缺失** | import 失败 |
| `onnxruntime` | 已安装 | 版本 1.24.1 |
| `onnxruntime_gpu` | 缺失 | 未安装独立 GPU 包 |
| `tensorrt` | 缺失 | 本轮禁止安装 |
| CUDAExecutionProvider | **不可用** | 当前 Provider 只有 `AzureExecutionProvider`、`CPUExecutionProvider` |

结论：

- 当前环境不能做 ONNX 模型导出，因为 `onnx` 缺失；
- 即使未来完成导出，本机 ONNX Runtime 也不能用 CUDA 执行；
- 下一阶段若要验证 ONNX Runtime GPU 性能，必须先解决 ONNX 与 ONNX Runtime GPU Provider 依赖；
- 本轮按要求未安装这些依赖。

## 4. SmolVLA 模型结构与候选模块

模型入口：

```text
.venv-vla/lib/python3.11/site-packages/lerobot/policies/smolvla/modeling_smolvla.py
```

实际策略类：

```text
SmolVLAPolicy
  └─ model: VLAFlowMatching
      ├─ vlm_with_expert: SmolVLMWithExpertModel
      │   └─ vlm.model.vision_model
      │   └─ vlm.model.connector
      ├─ state_proj
      ├─ action_in_proj
      ├─ action_time_mlp_in/out
      └─ action_out_proj
```

相关源码：

| 模块 | 实际类 | 文件 |
|---|---|---|
| 视觉编码器 | `SmolVLMVisionTransformer` | `transformers/models/smolvlm/modeling_smolvlm.py:336` |
| Connector | `SmolVLMConnector` | `transformers/models/smolvlm/modeling_smolvlm.py:451` |
| state_proj | `torch.nn.Linear` | `torch/nn/modules/linear.py:50` |
| action_out_proj | `torch.nn.Linear` | `torch/nn/modules/linear.py:50` |
| denoise_step | `VLAFlowMatching.denoise_step` | `lerobot/policies/smolvla/modeling_smolvla.py:871` |
| 视觉调用封装 | `SmolVLMWithExpertModel.embed_image` | `lerobot/policies/smolvla/smolvlm_with_expert.py:179` |

## 5. 候选模块输入输出

以下形状和 dtype 来自一次真实前向探针，输入使用第三阶段保存的真实观测和固定噪声。

### 5.1 视觉编码器 `vision_model`

调用链：

```text
SmolVLAPolicy._get_action_chunk()
  → VLAFlowMatching.embed_prefix()
  → SmolVLMWithExpertModel.embed_image()
  → vlm.model.vision_model(pixel_values=...)
```

实际配置：

- `image_size=512`
- `patch_size=16`
- `vision hidden_size=768`
- 当前两路相机图像都会分别经过视觉编码器。

入口参数：

- `pixel_values`：通常为 `(B, 3, 512, 512)`，部署时 image 先标准化到 `[-1,1]`，再 cast 到视觉模型 dtype；
- `patch_attention_mask`：当前调用为 `None`，模块内部根据图像大小生成。

实测输出：

| 张量 | 形状 | dtype |
|---|---|---|
| `last_hidden_state` | `(1, 1024, 768)` | bfloat16 |

参数量：

```text
vision_model: 86,433,024
```

动态维度：

- batch 维 `B`；
- patch_attention_mask 理论上随图像大小变化；
- 当前部署固定 512×512，因此 `1024` token 数固定，可先按固定 shape 导出。

ONNX 风险：

- 视觉 Transformer 包含卷积 patch embedding、LayerNorm、GELU、矩阵乘法和 attention；
- attention 实现可选择 SDPA/eager/flash，导出时需固定为 eager 或确认 SDPA symbolic 支持；
- 模型权重当前为 bfloat16，ONNX/TensorRT 工具链对 BF16 支持需要额外验证；
- `patch_attention_mask` 内部生成逻辑可以保留在 Python 侧，导出时只传 `pixel_values`。

独立调用性：

- 可以，输入是 `pixel_values`；
- 建议导出时包裹成“输入图像，输出 `last_hidden_state`”的纯 Tensor 函数。

### 5.2 Connector

调用链：

```text
vision_model.last_hidden_state → connector → img_emb
```

实测：

| 项目 | 形状 | dtype |
|---|---|---|
| 输入 | `(1, 1024, 768)` | bfloat16 |
| 输出 | `(1, 64, 960)` | bfloat16 |

参数量：

```text
connector: 11,796,480
```

源码算子：

- `pixel_shuffle`：view/permute/reshape；
- `modality_projection`：MLP / Linear。

动态维度：

- batch 维 `B`；
- 当前部署图像 token 数固定为 1024，输出 token 数固定为 64。

ONNX 风险：

- 算子相对标准；
- BF16 仍需验证；
- reshape 依赖 `seq` 为完全平方数，固定 shape 下风险较低。

独立调用性：

- 可以，输入单个 Tensor。

部署价值：

- Connector 与视觉编码器通常一起导出，避免中间 bfloat16 大 Tensor 在 Python 与 ONNX Runtime 之间来回传输。

### 5.3 `state_proj`

源码：

```python
self.state_proj = nn.Linear(max_state_dim, text_hidden_size)
```

实测：

| 项目 | 形状 | dtype |
|---|---|---|
| 输入 | `(1, 32)` | float32 |
| 输出 | `(1, 960)` | float32 |

参数量：

```text
state_proj: 31,680
```

动态维度：

- batch 维 `B`；
- 输入 state 由 `pad_vector(state, max_state_dim)` 固定到 32 维。

ONNX 风险：

- 极低，本质是单个 Linear；
- 可作为 ONNX 工具链 smoke test。

独立调用性：

- 可以。

部署价值：

- 计算量很小，单独导出几乎没有端到端收益；
- 适合验证导出流程，不适合作为主要性能优化对象。

### 5.4 `action_out_proj`

源码：

```python
self.action_out_proj = nn.Linear(expert_hidden_size, max_action_dim)
```

实测：

| 项目 | 形状 | dtype |
|---|---|---|
| 输入 | `(1, 50, 720)` | float32 |
| 输出 | `(1, 50, 32)` | float32 |

参数量：

```text
action_out_proj: 23,072
```

动态维度：

- batch 维 `B`；
- 动作块长度固定 50；
- 输出 action dim 固定 32，之后截取前 7 维。

ONNX 风险：

- 极低，本质是单个 Linear。

独立调用性：

- 可以。

部署价值：

- 计算量很小；
- 与 `denoise_step` 一起来看有意义，但单独导出收益很低。

### 5.5 `denoise_step`

实测输入：

| 参数 | 形状 | dtype |
|---|---|---|
| `x_t` | `(1, 50, 32)` | float32 |
| `prefix_pad_masks` | `(1, 177)` | bool |
| `timestep` | `(1,)` | float32 |
| `past_key_values` | 动态 KV cache 对象 | 内部结构复杂 |

实测输出：

| 项目 | 形状 | dtype |
|---|---|---|
| `v_t` | `(1, 50, 32)` | float32 |

内部调用：

- `embed_suffix()`；
- `action_in_proj`；
- sinusoidal timestep embedding；
- `action_time_mlp_in/out`；
- `vlm_with_expert.forward()`；
- cross attention / self attention；
- `past_key_values` KV cache；
- `action_out_proj`。

动态维度与状态：

- KV cache 长度随 prefix 和去噪阶段变化；
- `past_key_values` 是运行时缓存对象，不是普通 Tensor 输入；
- expert forward 中存在自定义 attention 调度、mask 构造、cache 更新；
- 当前 prefix 长度为 177，但语言 token padding 与相机数量变化都可能改变它。

ONNX 风险：

- 最高；
- 直接导出完整 `denoise_step` 需要处理动态 KV cache、动态 mask、自定义 attention 与多输入状态；
- 不建议作为下一阶段第一个导出对象。

独立调用性：

- 理论上可以 Python 调用，但不适合无状态 ONNX 导出；
- 需要重构为“显式 KV Tensor 输入/输出”才能 TI 导出，这超出本轮范围。

## 6. 导出可行性与优先级

| 模块 | 导出难度 | 部署价值 | 预期计算量 | TensorRT 兼容性 | 结论 |
|---|---|---|---|---|---|
| `state_proj` | 很低 | 很低 | 极小 | 很好 | 只适合 smoke test |
| `action_out_proj` | 很低 | 低 | 极小 | 很好 | 单独优化收益低 |
| `vision_model + connector` | 中等偏高 | **高** | **大** | 有潜力 | 最值得尝试 |
| `denoise_step` 全量 | 很高 | 高 | 中高 | 风险高 | 不建议先做 |

视觉编码器是否适合独立导出：

- **适合，但要按固定 shape 导出**；
- 当前部署两路相机固定 256×256，进入视觉模型前 resize 到 512×512；
- 每次 VLA 推理视觉编码器会被调用两次；
- 其参数量约 86M，Connector 约 11.8M，远高于两个 Linear；
- 如果只优化 `state_proj` 或 `action_out_proj`，模型推理延迟几乎不会改善。

## 7. 推荐优先导出模块

推荐下一阶段优先尝试：

```text
vision_model + connector 组合模块
```

原因：

1. 计算量最大，具有实际加速价值；
2. 输入清晰：`pixel_values`；
3. 输出清晰：视觉 token embedding；
4. 与 tokenizer、KV cache、自定义 expert forward 解耦；
5. 固定部署 shape 下动态维度可控；
6. TensorRT 对 Conv、LayerNorm、Linear、reshape 类算子相对成熟。

实施时建议导出一个 wrapper：

```text
输入: pixel_values (B,3,512,512)
输出: connector(vision_model(pixel_values).last_hidden_state)
     -> (B,64,960)
```

这样比分别导出 `vision_model` 和 `connector` 更利于部署，减少中间大 Tensor 拷贝。

`state_proj` 可作为 ONNX 工具链的 5 分钟 smoke test，但不是最终优化对象。

## 8. 可能遇到的技术问题

1. `onnx` 当前缺失，无法导出和做 `onnx.checker`。
2. ONNX Runtime 无 CUDAExecutionProvider，无法验证 GPU 执行性能。
3. 视觉模块权重当前为 bfloat16，需验证 ONNX/TensorRT 对 BF16 的支持；必要时导出 FP32 或 FP16 wrapper。
4. SDPA/flash attention symbolic 兼容性不确定，导出前需固定为 eager attention 或验证 opset 支持。
5. `check_model_inputs` 装饰器和 HuggingFace 输出对象要包装成纯 Tensor 输出。
6. `pixel_shuffle` 中的 reshape 依赖固定 token 数，动态 shape 需谨慎。
7. 当前真实推理使用 autocast FP16，但视觉模型自身 dtype 是 bfloat16；导出精度路径必须与闭环评测一致。
8. 只导出视觉前端不能优化语言 token、KV cache 和去噪循环，端到端收益需要重新实测。

## 9. 下一次开发的具体步骤

建议下一次按以下顺序：

1. 在独立环境安装 `onnx`，不安装 TensorRT；
2. 先导出 `state_proj` 作为 ONNX 工具链 smoke test；
3. 编写视觉前端 wrapper，固定输入 `(1,3,512,512)`，输出 `(1,64,960)`；
4. 导出 `vision_model + connector`，先用 ONNX CPU 做数值一致性检查；
5. 用固定真实图像比较 PyTorch 与 ONNX Runtime 输出 MAE / max diff；
6. 若数值正确，再安装支持 CUDAExecutionProvider 的 ONNX Runtime，验证 GPU 执行；
7. 获得可靠延迟和显存数据后，再判断是否值得继续 TensorRT；
8. 不要从完整 `denoise_step` 或整个 `SmolVLAPolicy` 开始导出，风险过高。

本轮结论：下一阶段最优导出对象是 **视觉前端 `vision_model + connector`**；`state_proj` 只作为工具链 smoke test。
