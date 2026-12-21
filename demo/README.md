# Embodied Infer 展示素材

本目录只保存从历史真实结果中复制的展示素材，不移动或覆盖原始实验文件。

## 视频素材

| 文件 | 类型 | 后端 | 对应的真实记录 | 说明 |
|---|---|---|---|---|
| `media/01_mujoco_franka_basic_control.mp4` | MuJoCo 基础控制 | 仿真控制 | `results/phase1/franka_demo_summary.json` | Franka Panda 位置控制与夹爪演示，不是 LIBERO 任务成功率视频。 |
| `media/02_pytorch_libero_task8_success.mp4` | LIBERO-Spatial 闭环 | PyTorch | `results/phase2/official_eval_candidate_patched/eval_info.json` | task 8 官方风格评测，1/1 成功。 |
| `media/03_onnx_fp16_libero_task8_success.mp4` | LIBERO-Spatial 闭环 | ONNX FP16 视觉前端 | `results/phase3/onnx/closed_loop/Tesla_T4_Day9/C_onnx_fp16/episodes.csv` | task 8 seed 1000 成功；C 组总体 5/9。 |

重要说明：

- `media/02_...` 是 PyTorch 完整闭环；
- `media/03_...` 是 ONNX FP16 视觉前端参与的完整闭环；
- ONNX FP16 组成功率为 5/9，不能描述为成功率不变；
- TensorRT Python 与 C++ 只验证了视觉编码器 + Connector 独立推理，**没有**完整机器人闭环视频。

## 图表素材

| 文件 | 来源 |
|---|---|
| `figures/01_pytorch_optimization_latency.png` | `results/phase3/pytorch_optimization/Tesla_T4_inference/plots/inference_latency_comparison.png` |
| `figures/02_onnx_cpu_fp32_comparison.png` | `results/phase3/onnx/benchmark/comparison.png` |
| `figures/03_onnx_fp16_latency.png` | `results/phase3/onnx/fp16_benchmark/Tesla_T4_Day8/plots/01_latency_e2e.png` |
| `figures/04_onnx_closed_loop_success.png` | `results/phase3/onnx/closed_loop/Tesla_T4_Day9/plots/01_success_rate.png` |
| `figures/05_tensorrt_fp32_vs_ort_fp32.png` | `results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/plots/01_mean_latency.png` |
| `figures/06_cpp_vs_python_tensorrt.png` | `results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01/plots/01_latency_python_vs_cpp.png` |

`benchmark_summary.json` 是 `results/final_summary/performance_summary.json` 的副本，仅用于展示入口。
