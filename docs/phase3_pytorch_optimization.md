# 第三阶段 Day 1：PyTorch 推理优化

## 1. 目标与范围

本阶段在不上训练、不改模型结构、不导出 ONNX、不安装 TensorRT 的前提下，验证：

- FP32 基线；
- autocast FP16 混合精度；
- 去噪步数 10 → 5；
- FP16 + 5 步去噪组合；
- 优化是否影响动作输出有效性；
- 优化是否保持 LIBERO 闭环任务效果。

## 2. 实际实现方式

### 2.1 FP16 / 混合精度

没有调用 `.half()` 把整个模型转为 FP16，而是：

```python
torch.autocast(device_type="cuda", dtype=torch.float16)
```

只包围 `policy.predict_action_chunk()`：

- tokenizer 输出仍为 `int64`；
- attention mask 仍为 `bool`；
- 归一化后的状态和图像仍为 `float32`；
- SmolVLA 内部部分模块由 autocast 自动选择 `float16`；
- 动作后处理仍在 autocast 外执行，使用原始 float32 统计量。

forward hook 记录到：

| 模块 | B0/B2 输出 | B1/B3 输出 |
|---|---|---|
| `state_proj` | float32 | float16 |
| `action_out_proj` | float32 | float16 |

因此实际采用的是 **PyTorch autocast 混合精度**，不是全模型 FP16。

### 2.2 去噪步数

SmolVLA 的去噪循环直接使用：

```python
num_steps = self.config.num_steps
for step in range(num_steps):
    ...
```

项目后端把 `num_denoising_steps` 写入 `cfg.num_steps`。实验脚本通过包装
`model.denoise_step` 计数，确认实际调用次数为：

- B0：10
- B1：10
- B2：5
- B3：5

`n_action_steps` 始终为 10，没有改变动作执行步数。

## 3. 实验分组

| 组 | 精度 | 去噪步数 | n_action_steps |
|---|---|---:|---:|
| B0 | FP32 | 10 | 10 |
| B1 | autocast FP16 | 10 | 10 |
| B2 | FP32 | 5 | 10 |
| B3 | autocast FP16 | 5 | 10 |

所有组使用：

- 同一模型权重；
- 同一 GPU：Tesla T4；
- 同一真实仿真观测；
- 同一固定噪声；
- seed=1000；
- 5 次预热、50 次正式推理；
- CUDA Event 与主机墙钟同时计时。

## 4. 独立推理性能

正式 50 次推理结果：

| 组 | GPU Event 均值 | P95 | P99 | 加速比 | 峰值 allocated |
|---|---:|---:|---:|---:|---:|
| B0 | 521.21 ms | 544.86 ms | 560.48 ms | 1.00x | 1.009 GiB |
| B1 | 373.31 ms | 385.74 ms | 389.29 ms | 1.40x | 0.911 GiB |
| B2 | 391.47 ms | 405.60 ms | 407.96 ms | 1.33x | 1.011 GiB |
| B3 | 235.85 ms | 252.35 ms | 258.28 ms | 2.21x | 0.911 GiB |

延迟降低：

- B1：28.37%
- B2：24.89%
- B3：54.75%

FP16 同时降低峰值 allocated 显存约 9.71%；单纯减少去噪步数不降低显存。

## 5. 数值验证

固定真实观测和固定噪声下，四组输出均为：

- 形状 `(10, 7)`；
- 无 NaN/Inf；
- 反归一化后动作在合理范围内。

相对 B0：

| 组 | MAE | 最大绝对差 |
|---|---:|---:|
| B0 | 0 | 0 |
| B1 | 0.000939 | 0.003567 |
| B2 | 0.009973 | 0.075071 |
| B3 | 0.010168 | 0.076699 |

FP16 数值差很小；5 步去噪会改变动作轨迹，必须通过闭环任务验证，而不能仅凭 MAE 判断可接受。

## 6. 单任务闭环（task 8, seed 1000）

| 组 | 结果 | 步数 | 闭环内推理均值 | 控制频率 |
|---|---|---:|---:|---:|
| B0 | 成功 | 101 | 660.98 ms | 2.85 Hz |
| B1 | 成功 | 97 | 459.34 ms | 3.08 Hz |
| B2 | 超时 | 280 | 493.15 ms | 3.02 Hz |
| B3 | 成功 | 98 | 277.83 ms | 3.25 Hz |

B2 在单任务上失败，说明仅减少去噪步数会改变动作轨迹；不能直接按推理速度选型。

## 7. 完整 3×3 闭环对照

| 组 | 成功率 | 成功/总数 | 平均步数 | 超时 | 异常 | 闭环内推理均值 | 闭环加速比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 66.7% | 6/9 | 156.11 | 3 | 0 | 653.98 ms | 1.00x |
| B1 | 66.7% | 6/9 | 155.11 | 3 | 0 | 479.33 ms | 1.36x |
| B2 | 77.8% | 7/9 | 156.89 | 1 | 1 | 492.57 ms | 1.33x |
| B3 | 66.7% | 6/9 | 163.56 | 3 | 0 | 292.83 ms | 2.23x |

B2 的一次异常为真实动作越界：`min=-1.2049`，超过项目允许范围下界 `-1.2`；
该 episode 按失败保留，没有通过放宽阈值人为修正。

样本量只有 9 次/组，成功率差异不应解释为统计显著。工程选型重点是：
B1/B3 在保持与 B0 相同成功率的同时显著降低推理延迟；B3 速度最快但平均步数略增；
B2 成功率最高但有一次异常且单任务验证失败，不作为默认推荐。

## 8. 端到端累计耗时口径

每个 episode 分别记录：

- 模型调用累计墙钟时间；
- 缓存动作取用累计时间；
- 环境步进累计时间；
- 视频帧采集累计时间；
- 视频编码累计时间；
- 控制循环总时间；
- 包含视频编码的总墙钟时间。

完整 3×3 对照中各阶段占总墙钟时间比例：

| 组 | 模型调用 | 缓存动作 | 环境步进 | 视频采集 | 视频编码 |
|---|---:|---:|---:|---:|---:|
| B0 | 17.51% | 0.002% | 81.79% | 0.014% | 0.68% |
| B1 | 13.11% | 0.002% | 86.12% | 0.015% | 0.75% |
| B2 | 14.26% | 0.002% | 84.85% | 0.017% | 0.77% |
| B3 | 8.73% | 0.002% | 90.47% | 0.019% | 0.78% |

B3 把模型调用累计占比从 17.51% 降到 8.73%，模型级加速明显；
但端到端总时间只从 735.7 s 降到 700.7 s，因为软件渲染仍占主要时间。
这说明当前系统优化应区分“模型级收益”与“系统级收益”。

## 9. 推荐配置

推荐默认是 **B1：autocast FP16 + 10 步去噪**：

- 独立推理加速 1.40x；
- 完整闭环成功率与 B0 相同；
- 闭环推理加速 1.36x；
- 没有动作越界或新增异常。

B3 可作为追求最低延迟的备选：独立推理 2.21x，完整闭环 2.23x，但平均步数略高。
B2 不作为默认推荐。

## 10. 运行命令

独立推理基准：

```bash
PYTHONPATH=$PWD/third_party/LIBERO \
LIBERO_CONFIG_PATH=$PWD/configs/libero \
MUJOCO_GL=egl EGL_PLATFORM=surfaceless \
.venv-vla/bin/python scripts/benchmark_inference.py
```

单任务闭环：

```bash
PYTHONPATH=$PWD/third_party/LIBERO \
LIBERO_CONFIG_PATH=$PWD/configs/libero \
MUJOCO_GL=egl EGL_PLATFORM=surfaceless \
.venv-vla/bin/python scripts/run_optimization.py --mode single
```

完整 3×3 闭环：

```bash
PYTHONPATH=$PWD/third_party/LIBERO \
LIBERO_CONFIG_PATH=$PWD/configs/libero \
MUJOCO_GL=egl EGL_PLATFORM=surfaceless \
.venv-vla/bin/python scripts/run_optimization.py --mode full
```

生成图表：

```bash
.venv-vla/bin/python scripts/plot_optimization.py
```

## 11. 结果与视频路径

独立推理基准：

```text
results/phase3/pytorch_optimization/Tesla_T4_inference/
├── environment_snapshot.json
├── experiment_configs.json
├── numerical_validation.json
├── inference_latency.csv
├── inference_summary.json
├── comparison.csv
└── plots/
```

完整闭环对照：

```text
results/phase3/pytorch_optimization/closed_loop_full/
├── closed_loop_comparison.json
├── episodes_all_groups.csv
├── failures_all_groups.json
├── environment_snapshot.json
└── <model>_<gpu>_<group>/
    ├── benchmark_summary.json
    ├── inference_stats.json
    ├── episodes.csv
    ├── failures.json
    └── task_*/episode_*/episode.mp4
```

展示用成功/失败视频索引：

```text
results/phase3/pytorch_optimization/videos/manifest.json
```

## 12. 自动化测试

全部测试实际结果：

- 第一阶段独立环境：7 passed；
- `.venv-vla` 全部测试：22 passed。

第三阶段新增测试覆盖：

- FP32/FP16 配置；
- 去噪步数配置与非法值；
- 动作输出形状和 NaN/Inf 检查；
- 四组实验定义；
- 加速比、延迟降低和显存降低计算；
- FP32 默认路径兼容性。

## 13. 当前问题

1. 软件 EGL 渲染仍占端到端 80% 以上，模型优化的系统级收益有限。
2. B2 有一次动作越界异常，保留为失败。
3. 每组只有 9 次 episode，成功率差异不具有统计显著性。
4. autocast 是混合精度，不是全模型 FP16；当前未测量 BF16。
5. 未做 ONNX/TensorRT，不能推断后续导出收益。

## 14. 后续 ONNX 导出建议

优先导出：

1. `state_proj`；
2. 视觉编码器主干；
3. `action_out_proj`；
4. 去噪单步 `denoise_step`。

不建议优先导出：

- tokenizer；
- 文本后处理；
- 动作反归一化 processor。

理由：这些部分包含字符串、分词器或 Python 侧数据流，保留在 Python 中更稳妥。
TensorRT 是否继续取决于上述模块能否稳定导出 ONNX 以及动态 shape 支持情况。
