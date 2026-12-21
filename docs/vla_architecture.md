# VLA 架构与闭环控制说明

## 1. VLA 在系统中的作用

VLA（Vision-Language-Action）模型把三类输入映射到机器人动作：

- 视觉：外部相机与腕部相机的 RGB 图像；
- 语言：LIBERO 任务自然语言指令；
- 本体状态：末端位置、姿态轴角与夹爪开合量。

本项目不训练模型，只部署预训练 SmolVLA，并在 LIBERO 仿真中构建闭环控制。

## 2. 整体执行流程

```text
LIBERO reset
  → Observation Adapter
  → PyTorch 推理后端
  → Action Adapter
  → 环境执行动作
  → LIBERO 成功判定
  → reset / 下一条动作
```

`VLAPolicy.act()` 对闭环代码隐藏后端差异：动作队列非空时直接取缓存动作，
队列为空时才调用模型重新预测动作块。

## 3. 观测格式

最终部署模型使用 `yutongzhu/smolvla-libero-spatial-only-10k`：

- `observation.images.image` → `observation.images.camera1`
- `observation.images.image2` → `observation.images.camera2`
- 图像尺寸：256×256，CHW，float32，归一化到 `[0,1]`
- 状态：8 维

状态顺序由 LeRobot 官方 `LiberoProcessorStep` 生成：

```text
[eef_pos_x, eef_pos_y, eef_pos_z,
 eef_axisangle_x, eef_axisangle_y, eef_axisangle_z,
 gripper_qpos_left, gripper_qpos_right]
```

注意：模型 `config.json` 中曾出现 `state shape=[6]`，但归一化统计量文件实际为 8 维，
且模型 `state_proj` 按 `max_state_dim=32` 填充。因此项目以官方处理器输出的 8 维状态为准，
没有截断状态。

## 4. 动作格式与动作块

- 动作维度：7
- 动作范围：由 LIBERO 官方定义为 `[-1, 1]`
- 模型每次输出 50 步动作块
- 实际执行 `n_action_steps=10` 步后重新推理
- 动作后处理直接复用预训练模型自带的 `policy_postprocessor.json` 与统计量
- 项目侧仅做轻微越界裁剪、NaN/Inf 检查与动作块拆分

夹爪动作方向完全由预训练模型动作输出与官方环境决定，项目没有额外翻转。

## 5. 推理后端

`inference/base.py` 定义统一接口：

- `load_model`
- `warmup`
- `preprocess`
- `infer`
- `postprocess`
- `reset`
- `get_stats`

本阶段只实现 `PyTorchBackend`。后续 ONNX Runtime / TensorRT 后端实现同一接口即可替换，
无需改动闭环和评测代码。

GPU 推理时间使用 CUDA Event 测量；缓存动作取用时间单独记录，不混入模型推理延迟。

## 6. 成功与失败机制

任务成功完全来自 LIBERO 的 `env.check_success()`，项目不修改成功标志。

失败类型：

- `max_steps_timeout`：达到最大步数仍未完成；
- `runtime_exception`：闭环运行异常。

每个 episode reset 时都会调用 `VLAPolicy.reset()`，清空动作队列和模型内部缓存。
