# 第二阶段开发报告：VLA 部署与机器人闭环评测

## 1. 阶段目标

在保留第一阶段成果的基础上，完成：

- LIBERO 仿真环境；
- VLA 模型部署；
- 统一推理接口；
- Observation / Action Adapter；
- 模型驱动的机器人闭环控制；
- 单任务与多任务评测；
- 自动化测试、可视化图表和文档。

本阶段没有训练模型，没有安装 TensorRT，没有修改全局 CUDA、驱动或其他项目环境。

## 2. 实际环境

正式评测环境：

| 项目 | 实际值 |
|---|---|
| GPU | Tesla T4 15 GiB |
| 驱动 | 580.178.04 |
| CUDA | PyTorch 2.7.0+cu126，CUDA 可用 |
| Python | 3.11.1 |
| LeRobot | 0.4.4 |
| MuJoCo | 2.3.3 |
| robosuite | 1.4.0 |
| 渲染 | EGL surfaceless + Mesa llvmpipe |

排障期间曾观察到 V100 和 T4 两种 GPU，因此正式多任务结果只使用 T4，不与 V100 数据混合。

## 3. 保留的已有成果

保留：

- 第一阶段全部代码与 `results/phase1/`；
- 已有 LIBERO 环境封装；
- Observation/Action Adapter；
- PyTorch 推理后端；
- 单任务与多任务评测框架；
- 原模型 `Beeface/smolvla-libero-spatial` 权重和失败案例；
- 原模型全部性能记录。

## 4. 原模型失败与排查

原模型在 task 8 seed 1000 的项目闭环中 280 步超时。

排查项：

- 相对与绝对控制模式；
- 官方环境与项目环境观测逐张量对比；
- 图像是否重复翻转；
- 8 维状态顺序；
- 动作块拆分；
- action postprocess；
- 官方环境与项目环境逐张量对照。

官方环境与项目环境的 `observation.state`、两路图像逐张量完全一致，最大差值为 0。
说明失败不是项目侧观测转换错误。本阶段没有对原模型执行完整官方 rollout，
因此不把模型卡指标或未执行的官方结果当作本项目实测。

原模型配置 `n_action_steps=50`；配套资料指出 50 步开环执行会显著掉点。
因此保留其失败记录，换用有明确推荐配置的候选模型。

## 5. 最终模型与链路验证

最终模型：

```text
yutongzhu/smolvla-libero-spatial-only-10k
```

关键配置：

- `n_action_steps=10`
- 去噪步数 10
- FP32
- 2 路相机，重命名到 camera1/camera2
- 8 维状态，不截断到 6 维
- 7 维动作

官方 `lerobot-eval` 链路：

- task 8 seed 1000
- 成功
- 106 步
- 视频：`results/phase2/official_eval_candidate_patched/videos/libero_spatial_8/eval_episode_0.mp4`

项目链路：

- task 8 seed 1000
- 成功
- 101 步
- 视频：`results/phase2/candidate/single_task_n10_seeded/episode.mp4`

## 6. 成功与失败案例

正式多任务评测位于：

```text
results/phase2/candidate/yutongzhu_smolvla_libero_spatial_only_10k_eval_Tesla_T4/
```

成功案例示例：

- `task_2/episode_00/episode.mp4`，102 步
- `task_2/episode_01/episode.mp4`，94 步
- `task_2/episode_02/episode.mp4`，93 步
- `task_8/episode_00/episode.mp4`，107 步
- `task_8/episode_02/episode.mp4`，93 步

失败案例：

- `task_0/episode_01/episode.mp4`
- `task_0/episode_02/episode.mp4`
- `task_8/episode_01/episode.mp4`

失败类型均为 `max_steps_timeout`。

## 7. 多任务结果

3 个任务 × 3 次，共 9 个 episode：

| task | 成功率 | 平均步数 |
|---:|---:|---:|
| 0 | 33.3% | 212.00 |
| 2 | 100.0% | 96.33 |
| 8 | 66.7% | 160.00 |
| 总体 | 66.7% | 156.11 |

样本量较小，只用于展示初步趋势，不作为论文级指标。

## 8. 性能结论

- 模型加载：16.35 s
- 首次推理：921.94 ms
- 稳态推理均值：620.66 ms
- P50 / P95 / P99：617.95 / 648.48 / 720.61 ms
- 峰值显存：1.009 GiB allocated
- 环境步进：279.77 ms
- 闭环控制频率：2.90 Hz

主要瓶颈：GPU 推理与软件渲染。Python 侧适配开销不到 3 ms。

## 9. 自动化测试

第一阶段：

```bash
.venv/bin/python -m pytest -q tests/test_simulation.py tests/test_franka.py
```

结果：7 passed。

全部测试：

```bash
.venv-vla/bin/python -m pytest -q tests
```

结果：16 passed。

覆盖：

- Observation Adapter 相机重命名与状态维度检查；
- Action Adapter 动作块拆分、裁剪、重置和异常输入；
- VLAPolicy 缓存动作调用；
- TimingStats/分位数；
- 评测汇总指标；
- GPU 不可用时的显存统计；
- 推理后端抽象接口。

## 10. 本阶段新增文件

主要新增：

- `configs/phase2.yaml`
- `configs/phase2_candidate.yaml`
- `simulation/libero_env.py`
- `policies/adapters.py`
- `policies/vla_policy.py`
- `inference/base.py`
- `inference/pytorch_backend.py`
- `evaluation/rollout.py`
- `evaluation/benchmark.py`
- `scripts/run_single_task.py`
- `scripts/run_benchmark.py`
- `scripts/plot_results.py`
- `tests/test_phase2.py`
- `docs/vla_architecture.md`
- `docs/model_deployment.md`
- `docs/benchmark_baseline.md`
- `requirements-vla.txt`

## 11. 第三阶段优化对象选择依据

1. 优先优化 GPU 模型推理，因为它占约 620 ms/次。
2. 尝试降低去噪步数 10→5，必须先验证成功率是否保持。
3. 尝试 FP16/BF16，但当前配置是 FP32，改变精度后必须重新评测成功率。
4. SmolVLA 的视觉编码器、状态投影和 action expert 更有 ONNX 导出潜力；tokenizer 与文本处理保留在 Python 侧更现实。
5. TensorRT 是否值得继续取决于 ONNX 导出能否覆盖主要算子；本阶段不安装 TensorRT。
6. 软件渲染不是 C++/TensorRT 优化对象；若要优化应优先获得 GPU EGL 支持。
7. Python 适配层仅约 2 ms，C++ 化收益有限，不建议优先做。

## 12. 面试重点知识

1. **VLA 闭环**：图像+语言+本体状态输入，输出动作块；执行部分动作后重新推理形成闭环。
2. **Action chunk**：减少推理频率，但开环过长会降低纠错能力；本项目用 `n_action_steps=10` 平衡。
3. **归一化**：状态/动作使用 checkpoint 自带均值方差，项目不自行拟合统计量。
4. **相机适配**：LIBERO 的 `image/image2` 映射到 SmolVLA 的 `camera1/camera2`。
5. **状态语义**：8 维状态为末端位置、轴角姿态和夹爪双侧位置；不能随意截断到 6 维。
6. **CUDA Event**：用于测量 GPU 实际执行时间，避免把异步 kernel 提交耗时当作推理耗时。
7. **缓存动作统计**：从队列取动作约 0.008 ms，必须和真实模型调用约 620 ms 分开。
8. **软件渲染瓶颈**：EGL + llvmpipe 下环境步进 280 ms，换 GPU EGL 比优化 Python 更有效。
9. **精度与稳定性**：模型卡推荐 FP32；改 FP16/BF16 前必须重新评测成功率。
10. **可复现性**：随机种子、GPU 型号、模型版本、控制模式、初始状态都要记录。
