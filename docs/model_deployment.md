# 预训练模型部署说明

## 1. 原模型失败排查

原模型：`Beeface/smolvla-libero-spatial`

已排查：

1. LIBERO 相对/绝对控制模式；
2. Observation 状态维度与图像翻转；
3. Action Adapter 动作块拆分；
4. CUDA Event 计时；
5. 官方环境与项目环境逐步观测逐张量对比；
6. 官方 `lerobot-eval` 链路。

原模型在 task 8 seed 1000 的项目闭环中 280 步超时；与 LeRobot 官方环境逐张量对照后，
状态和两路图像的差值为 0，说明失败不是项目侧观测转换错误。
本阶段没有对原模型执行完整官方 rollout，因此不据此声称原模型官方成功率。
保留其失败记录与性能数据，未删除。

进一步分析发现原模型配置 `n_action_steps=50`，配套资料表明过长开环执行会显著掉点，
这是其失败的可能原因之一。

## 2. 最终模型

最终选定：

```text
yutongzhu/smolvla-libero-spatial-only-10k
```

选择理由：

- 明确适配 LIBERO-Spatial；
- 官方模型卡给出 `n_action_steps=10` 的评测命令；
- 推荐 FP32；
- 配套仓库说明 50 步开环执行会明显掉点；
- 权重约 0.9 GB，适合当前 T4 GPU；
- 官方评测链路在本环境实际跑通并获得成功视频。

## 3. 模型文件与兼容处理

原始权重目录：

```text
models/yutongzhu_smolvla_libero_spatial_only_10k
```

评测兼容目录：

```text
models/yutongzhu_smolvla_libero_spatial_only_10k_eval
```

二者共享模型权重文件；兼容目录只改写了 `config.json`：
删除当前 LeRobot 0.4.4 不识别的 `pretrained_revision` 字段。

原始权重与配置保持不变。

## 4. 关键配置

- `policy.type`: `smolvla`
- `n_action_steps`: 10
- `num_steps`: 10（去噪步数）
- `use_amp`: false（FP32）
- `camera1`: `observation.images.image`
- `camera2`: `observation.images.image2`
- 状态：8 维，来自官方 `LiberoProcessorStep`
- 动作：7 维，`[-1, 1]`

## 5. 官方链路验证命令

```bash
PYTHONPATH=third_party/LIBERO \
LIBERO_CONFIG_PATH=configs/libero \
MUJOCO_GL=egl EGL_PLATFORM=surfaceless \
.venv-vla/bin/lerobot-eval \
  --policy.path=models/yutongzhu_smolvla_libero_spatial_only_10k_eval \
  --policy.n_action_steps=10 \
  --env.type=libero --env.task=libero_spatial \
  '--env.task_ids=[8]' \
  --env.observation_height=256 --env.observation_width=256 \
  --eval.n_episodes=1 --eval.batch_size=1 --seed=1000 \
  --output_dir=results/phase2/official_eval_candidate_patched \
  '--rename_map={"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'
```

实际结果：task 8 seed 1000 成功，106 步，成功率 100%（样本量 1）。

官方视频：

```text
results/phase2/official_eval_candidate_patched/videos/libero_spatial_8/eval_episode_0.mp4
```

## 6. 项目链路验证

项目链路使用相同模型与 `n_action_steps=10`，并设置相同随机种子。
单任务成功视频：

```text
results/phase2/candidate/single_task_n10_seeded/episode.mp4
```

多任务成功与失败视频位于：

```text
results/phase2/candidate/yutongzhu_smolvla_libero_spatial_only_10k_eval_Tesla_T4/task_*/
```

## 7. 随机种子问题

SmolVLA 去噪推理含随机噪声。官方评测脚本会固定 `seed=1000`；
项目链路早期未设种子时，同一观测的首步动作与官方不同。
在后端加载模型前设置相同随机种子后，项目链路获得稳定成功案例。

## 8. 不同时加载多个模型

旧模型和新模型均以文件形式保留，但每次评测只加载一个模型。
显存统计来自单次运行，不混合不同模型或不同 GPU 的数据。
