# 第二阶段性能基线

## 1. 正式评测环境

正式多任务评测只使用同一种 GPU，避免混合统计：

- GPU：Tesla T4，15 GiB
- Driver：580.178.04
- PyTorch：2.7.0+cu126
- CUDA：可用
- Python：3.11.1
- LeRobot：0.4.4
- MuJoCo：2.3.3
- robosuite：1.4.0
- 渲染：EGL surfaceless + Mesa llvmpipe 软件渲染

早期单任务验证曾出现 V100 和 T4 两种 GPU；这些单任务数据只用于排障，不作为正式混合基线。

## 2. 模型与配置

- 模型：`yutongzhu/smolvla-libero-spatial-only-10k`
- 精度：FP32
- `n_action_steps=10`
- 去噪步数：10
- 图像：2×256×256
- 状态：8 维
- 动作：7 维
- 最大步数：280

## 3. 任务效果

| task_id | episodes | successes | success_rate | mean_steps | mean_wall_s |
|---:|---:|---:|---:|---:|---:|
| 0 | 3 | 1 | 33.3% | 212.00 | 71.03 |
| 2 | 3 | 3 | 100.0% | 96.33 | 33.66 |
| 8 | 3 | 2 | 66.7% | 160.00 | 56.00 |
| 总体 | 9 | 6 | 66.7% | 156.11 | — |

失败类型全部是 `max_steps_timeout`，没有运行时异常。

样本量说明：每个任务只有 3 次，不能作为稳定成功率结论，只作为展示用初步基线。

## 4. 模型推理性能

数据来源：9 个 episode，共 145 次真实模型推理调用。

| 指标 | 数值 |
|---|---:|
| 模型加载 | 16.351 s |
| 首次推理 | 921.944 ms |
| 稳态平均 | 620.655 ms |
| P50 | 617.946 ms |
| P95 | 648.485 ms |
| P99 | 720.610 ms |
| 最大 | 921.944 ms |
| 每次推理生成动作数 | 10 个已执行动作 |

GPU 显存：

| 指标 | 数值 |
|---|---:|
| allocated | 0.871 GiB |
| reserved | 1.037 GiB |
| peak allocated | 1.009 GiB |
| peak reserved | 1.037 GiB |

## 5. 端到端性能

| 阶段 | 平均耗时 | 说明 |
|---|---:|---|
| 观测预处理 | 1.714 ms | 图像/状态/语言 token 等 |
| 真实模型调用 | 620.086 ms | 每 10 步调用一次 |
| 动作后处理 | 0.409 ms | 反归一化与裁剪 |
| 缓存动作取用 | 0.008 ms | 不调用模型，单独统计 |
| LIBERO 环境步进 | 279.768 ms | 主要来自软件 EGL 渲染 |

每个 episode 平均墙钟时间约 53.56 秒；闭环控制频率约 2.90 Hz。

仿真时间不同于墙钟时间：LIBERO 每步 `timestep=0.002 s`，因此 280 步仿真时间只有 0.56 s。
视频播放速度另行编码为 20 fps，不能等同于真实控制频率。

## 6. 瓶颈分析

1. **GPU 模型推理是最大单一瓶颈**：约 620 ms/次。降低去噪步数、FP16/BF16、算子融合或 TensorRT 有潜在收益。
2. **软件渲染是第二大瓶颈**：环境步进约 280 ms，几乎全部来自 Mesa llvmpipe；真实 GPU EGL 可显著改善。
3. **Python 侧适配开销很小**：预处理 1.7 ms、后处理 0.4 ms，不是当前优化重点。
4. **缓存动作取用几乎免费**：0.008 ms，说明 `n_action_steps=10` 的开环执行设计有效分摊了推理成本。
5. `n_action_steps=50` 会减少推理次数，但模型卡和配套仓库指出成功率下降，因此本项目保持 10。

## 7. 图表

所有图表来自真实运行结果：

```text
results/phase2/candidate/yutongzhu_smolvla_libero_spatial_only_10k_eval_Tesla_T4/plots/
├── end_to_end_stage_times.png
├── gpu_memory.png
├── inference_latency_distribution.png
├── steps_and_wall_by_task.png
└── success_rate_by_task.png
```
