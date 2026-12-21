# 第三阶段 Day 9：ONNX FP16 视觉前端 LIBERO 闭环验证

## 1. 结论

已把 ONNX Runtime GPU 视觉前端接入现有 SmolVLA 策略，并完成真实 LIBERO-Spatial 闭环验证。

三组完整实验：

- A：原始 PyTorch BF16 视觉前端；
- B：ONNX Runtime GPU FP32 视觉前端；
- C：ONNX Runtime GPU FP16 视觉前端。

每组 9 个 episode（task 0/2/8 × seed 1000/1001/1002）。

核心结果：

| 方案 | 成功率 | 成功次数 | 平均步数 | 超时 | 异常 | 模型调用平均耗时 |
|---|---:|---:|---:|---:|---:|---:|
| A PyTorch | 66.67% | 6/9 | 172.67 | 3 | 0 | 446.016 ms |
| B ONNX FP32 | 66.67% | 6/9 | 154.22 | 3 | 0 | 583.678 ms |
| C ONNX FP16 | 55.56% | 5/9 | 172.89 | 4 | 0 | 385.595 ms |

结论：

1. FP16 ONNX 能够驱动机器人完成真实任务，没有动作维度错误、NaN/Inf、越界或运行时异常；
2. 与 ONNX FP32 相比，FP16 成功率从 `6/9` 降到 `5/9`，但只有 9 个 episode，不能宣称统计显著下降；
3. 与原 PyTorch 相比，FP16 成功率从 `6/9` 降到 `5/9`，同样属于小样本差异；
4. FP16 保留了明显视觉推理加速：视觉后端平均 `17.15 ms`，FP32 ONNX 为 `110.56 ms`，加速约 `6.4471×`；
5. 完整模型调用平均耗时：FP16 比 PyTorch 快 `1.1567×`，比 ONNX FP32 快 `1.5137×`；
6. 但 episode 总耗时主要由 MuJoCo 环境步进主导，三组平均约 `53–57 s`，视觉前端加速对任务墙钟时间改善有限；
7. 建议继续采用 FP16 ONNX 作为候选方案，但暂不替换默认部署路径，应扩大 seed 和任务数量后再做最终决定。

## 2. 实际环境

| 项目 | 实测值 |
|---|---|
| GPU | Tesla T4 |
| 显存 | 15 GiB |
| 驱动 | 580.178.04 |
| PyTorch | `2.7.0+cu126` |
| CUDA | `12.6` |
| cuDNN | `90501` |
| ONNX Runtime | `1.24.1` |
| Provider | `CUDAExecutionProvider` |
| `.venv-vla` | LeRobot 0.4.4、LIBERO、MuJoCo 2.3.3、robosuite 1.4.0 可用 |
| `.venv-ort-gpu` | ORT GPU 可用 |
| 进程级桥接 | `.venv-ort-gpu` Python + `PYTHONPATH` 复用 `.venv-vla` 依赖 |

两个环境没有互相升级或替换依赖。统一进程实际同时满足：

- PyTorch CUDA 可用；
- LIBERO/SmolVLA 可加载；
- ORT GPU Provider 可用；
- 三组都能访问相同模型、输入和结果目录。

## 3. 三种后端集成方式

新增：

```text
inference/onnx/vision_policy_adapter.py
```

模式：

| 模式 | 视觉前端 | 主体网络 |
|---|---|---|
| A `pytorch` | 原始 `vision_model + connector` | 原始 SmolVLA |
| B `onnx_fp32` | `vision_connector.onnx` | 原始 SmolVLA |
| C `onnx_fp16` | `vision_connector_fp16_v5.onnx` | 原始 SmolVLA |

实际集成方式：

- 只替换 `vlm_with_expert.embed_image()`；
- 原始 `vision_model` 与 `connector` 权重不修改；
- 通过实例级方法补丁实现，不修改 LeRobot 类定义；
- 通过 `VisionPolicyBackendConfig.vision_backend` 选择模式；
- 原有 `PyTorchBackend` 默认行为未改变。

### 视觉特征接口检查

实际源码确认：

```python
image_hidden_states = vision_model(
    pixel_values=image.to(dtype=vision_model.dtype),
    patch_attention_mask=None,
).last_hidden_state
image_hidden_states = connector(image_hidden_states)
```

随后 `embed_prefix()` 会：

- 按 `img_emb.shape[1]` 扩展 `img_masks`；
- 对 image token 乘 `sqrt(960)`；
- 与 image special token、语言 token、state token 拼接。

实测：

| 项目 | 结果 |
|---|---|
| 原始视觉 dtype | `torch.bfloat16` |
| ONNX 外部输入 | FP32 |
| ONNX 外部输出 | FP32 |
| 输出形状 | `(1,64,960)` |
| 边界处理 | ONNX FP32 输出显式转回 `torch.bfloat16` |
| `patch_attention_mask` | 原始调用为 `None`，内部全可见 |
| mask 形状 | `(1,)`，全 True |
| token 顺序 | 与原始 connector 输出一致 |

因此形状、token 数、mask 组织方式和 dtype 边界均对齐。

### 重要数值差异

以同一真实观测的原生 PyTorch BF16 视觉输出为参考：

| 对比 | 最大绝对误差 | 平均绝对误差 | Cosine |
|---|---:|---:|---:|
| B ONNX FP32 vs A | 18.046875 | 1.551207 | 0.886992 |
| C ONNX FP16 vs A | 18.046875 | 1.551253 | 0.886981 |
| C ONNX FP16 vs B ONNX FP32 | 0.500000 | 0.006716 | 0.999996 |

原因：

- Day3/Day8 的 ONNX 来源是 BF16 权重复制后转 FP32 的 wrapper；
- 原始 PyTorch 视觉前端实际以 BF16 运行；
- BF16 原始路径与 FP32 wrapper 路径在 Day3 已发现明显数值差异；
- FP16 ONNX 与 FP32 ONNX 数值非常接近；
- 因此 FP16 与 FP32 ONNX 的对比适合分析精度变化，PyTorch 与 ONNX 的对比包含后端与精度路径的整体替换效果。

## 4. 单任务冒烟测试

配置：

- 任务：LIBERO-Spatial Task 8；
- seed：1000；
- n_action_steps：10；
- 去噪步数：10；
- 最大步数：280；
- 控制模式：relative。

| 方案 | 成功 | 完成步数 | Episode 墙钟 | 模型调用平均 | 动作异常 |
|---|---|---:|---:|---:|---|
| A PyTorch | 否 | 280 | 98.521 s | 447.731 ms | 无 |
| B ONNX FP32 | 是 | 113 | 40.042 s | 591.148 ms | 无 |
| C ONNX FP16 | 是 | 102 | 35.538 s | 446.998 ms | 无 |

三组均：

- 动作维度正确；
- 无 NaN/Inf；
- 无 adapter 拒绝；
- 无运行时异常。

注意：在完整多任务测试中，C 的 task 8 seed 1000 超时；但同一初始视觉输入在单任务中成功。该现象已保留，不做结果修正，说明当前策略对执行顺序或运行上下文存在敏感差异。

## 5. 完整多任务成功率

每组 9 次，任务 0/2/8，每个任务 seed 1000/1001/1002。

### 总体

| 方案 | 成功/总数 | 成功率 | 平均步数 | 超时 | 异常 |
|---|---:|---:|---:|---:|---:|
| A PyTorch | 6/9 | 66.67% | 172.67 | 3 | 0 |
| B ONNX FP32 | 6/9 | 66.67% | 154.22 | 3 | 0 |
| C ONNX FP16 | 5/9 | 55.56% | 172.89 | 4 | 0 |

### 分任务

| 任务 | A PyTorch | B ONNX FP32 | C ONNX FP16 |
|---|---:|---:|---:|
| 0 | 2/3 | 1/3 | 1/3 |
| 2 | 3/3 | 3/3 | 3/3 |
| 8 | 1/3 | 2/3 | 1/3 |

成功率差异：

- A → B：`0.0000`；
- A → C：`-0.1111`；
- B → C：`-0.1111`。

每组只有 9 个 episode，这些差异不能作为统计显著结论。

## 6. 推理延迟

### 闭环中的模型调用

| 方案 | 平均 | P95 | 吞吐量 |
|---|---:|---:|---:|
| A PyTorch | 446.016 ms | 474.585 ms | 2.26 Hz |
| B ONNX FP32 | 583.678 ms | 633.176 ms | 1.72 Hz |
| C ONNX FP16 | 385.595 ms | 408.166 ms | 2.60 Hz |

相对比较：

| 比较 | 加速比 |
|---|---:|
| C vs A | `1.1567×` |
| C vs B | `1.5137×` |
| B vs A | `0.7641×`（更慢） |

### 视觉后端本身

| 方案 | 平均视觉耗时 | 调用次数 |
|---|---:|---:|
| B ONNX FP32 | 110.559 ms | 287 |
| C ONNX FP16 | 17.149 ms | 317 |

视觉后端加速：

```text
C vs B = 6.4471×
```

说明：

- FP16 的视觉加速非常明显；
- 但完整模型调用还包含语言、expert、KV cache 和去噪循环；
- 因此整体加速被摊薄；
- ONNX FP32 在闭环中比 PyTorch 慢，主要与视觉后端额外数据拷贝和 dtype 边界有关。

## 7. 端到端任务耗时

| 方案 | Episode 平均墙钟 | Env step 平均 | 模型调用平均 |
|---|---:|---:|---:|
| A PyTorch | 56.660 s | 287.906 ms | 446.016 ms |
| B ONNX FP32 | 53.002 s | 285.883 ms | 583.678 ms |
| C ONNX FP16 | 53.780 s | 274.534 ms | 385.595 ms |

C 相对 B 的 episode 墙钟变化：

```text
+1.47%
```

原因：

- 当前仿真环境步进约 275–288 ms；
- 280 步 episode 中，环境耗时占主导；
- 视觉前端每秒调用一次左右，节省的计算时间不足以显著改变总墙钟；
- 若未来降低仿真步进成本，推理加速会更明显。

## 8. 动作异常与失败原因

三组完整实验：

- 动作维度错误：0；
- 动作 NaN/Inf：0；
- adapter 拒绝：0；
- 运行时异常：0。

失败全部为：

```text
max_steps_timeout
```

A：3 次；B：3 次；C：4 次。

FP16 没有产生动作级异常，失败表现为任务超时，而不是策略输出非法。

## 9. 视频和图表

结果目录：

```text
results/phase3/onnx/closed_loop/Tesla_T4_Day9/
├── episodes.csv
├── benchmark_summary.json
├── failures.json
├── inference_stats.json
├── numerical_validation.json
├── environment_snapshot.json
├── videos/
├── plots/
├── A_pytorch/
│   ├── single_task/
│   └── full_multitask/
├── B_onnx_fp32/
│   ├── single_task/
│   └── full_multitask/
└── C_onnx_fp16/
    ├── single_task/
    └── full_multitask/
```

图表：

```text
plots/01_success_rate.png
plots/02_inference_latency.png
plots/03_steps_by_task.png
plots/04_episode_wall_time.png
plots/05_success_rate_by_task.png
```

实际完整闭环视频：

- A：9 个；
- B：9 个；
- C：9 个；
- 共 27 个。

## 10. 自动化测试

新增：

```text
tests/test_phase3_onnx_closed_loop.py
```

覆盖：

1. 视觉特征输出形状；
2. FP32/FP16 ONNX 接口；
3. dtype 转换开关；
4. ONNX 后端异常处理；
5. 动作维度检查；
6. 输出 NaN/Inf 检查；
7. 错误输入形状；
8. 真实 ONNX 模型接口检查。

实际结果：

```text
8 passed in 4.06s
```

轻量测试使用 ORT 自带小模型；真实 ONNX 模型只做一次接口检查。

## 11. 新增和修改文件

新增：

```text
configs/phase3_day9.yaml
inference/onnx/vision_policy_adapter.py
scripts/run_day9_closed_loop.py
scripts/summarize_day9.py
tests/test_phase3_onnx_closed_loop.py
docs/phase3_onnx_fp16_closed_loop.md
results/phase3/onnx/closed_loop/Tesla_T4_Day9/*
```

修改：

```text
README.md（仅追加 Day9 内容）
```

未修改：

- Day1～Day8 结果和报告；
- 原始模型权重；
- 原始 `PyTorchBackend`；
- 第一、二阶段原始代码；
- `.venv-vla`、`.venv-ort-gpu`；
- PyTorch、CUDA、cuDNN、ONNX Runtime；
- 动作裁剪阈值；
- 没有安装 TensorRT；
- 没有提交 Git。

## 12. 是否推荐继续使用 FP16 ONNX

推荐作为候选继续验证，但不建议立即替换默认路径。

支持继续的理由：

1. 真实任务中未出现动作异常；
2. 视觉后端加速 `6.4471×`；
3. 完整模型调用比 PyTorch 快 `1.1567×`；
4. 与 FP32 ONNX 数值一致性很高；
5. 成功率只比 B 少 1 个 episode，当前样本不足以判定显著退化。

谨慎原因：

1. 成功率从 `6/9` 降到 `5/9`；
2. 单任务与完整任务中 task 8 seed 1000 的结果不一致；
3. 原始视觉 BF16 与 ONNX FP32/FP16 的视觉 token 差异较大；
4. 9 个 episode 的样本量过小；
5. 端到端墙钟收益有限。

建议下一步：

- 扩大到更多任务和 seed；
- 固定并审计全部随机源；
- 对比 success、steps、轨迹偏差；
- 再决定是否把 FP16 ONNX 设为默认视觉后端。

本轮按要求停止，不自动开展下一阶段。
