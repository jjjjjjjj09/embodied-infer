# Embodied Infer 项目架构

## 1. 总体架构

```mermaid
flowchart LR
    CAM[相机图像] --> OBS[Observation Adapter]
    LANG[语言指令] --> OBS
    STATE[本体状态] --> OBS

    OBS --> VLA[SmolVLA 策略]

    subgraph VLA_INTERNAL[SmolVLA 内部模块]
      VISION[视觉编码器 + Connector]
      VLM[VLM / 语言理解]
      ACTION_EXPERT[Action Expert]
    end

    VLA --> VISION
    VLA --> VLM
    VLA --> ACTION_EXPERT
    VISION --> TOKENS[visual tokens 1x64x960]
    TOKENS --> ACTION_EXPERT
    VLM --> ACTION_EXPERT

    ACTION_EXPERT --> RAW[raw action 1x50x7]
    RAW --> ACTION_ADAPTER[Action Adapter + 动作队列]
    ACTION_ADAPTER --> CHUNK[Action Chunk 10x7]
    CHUNK --> ENV[LIBERO / MuJoCo]
    ENV --> CAM
    ENV --> STATE
```

## 2. 完整闭环验证路径

以下三条路径在项目中完成了真实 LIBERO 闭环验证。

```mermaid
flowchart LR
    subgraph A[已完成完整闭环：原始 PyTorch]
      A1[PyTorch 视觉编码器] --> A2[SmolVLA] --> A3[Action Expert] --> A4[Action Adapter] --> A5[LIBERO]
    end

    subgraph B[已完成完整闭环：ONNX FP32 视觉前端]
      B1[ORT GPU FP32 visual tokens] --> B2[SmolVLA 其余路径] --> B3[Action Expert] --> B4[Action Adapter] --> B5[LIBERO]
    end

    subgraph C[已完成完整闭环：ONNX FP16 视觉前端]
      C1[ORT GPU FP16 visual tokens] --> C2[SmolVLA 其余路径] --> C3[Action Expert] --> C4[Action Adapter] --> C5[LIBERO]
    end
```

闭环评测结果来自同一组 3 任务 × 3 种子：

| 路径 | 成功率 | 完整模型调用均值 | 视觉前端均值 |
|---|---:|---:|---:|
| 原始 PyTorch | 6/9 | 446.016 ms | 原生路径，未单独计时 |
| ONNX FP32 视觉前端 | 6/9 | 583.678 ms | 110.559 ms |
| ONNX FP16 视觉前端 | 5/9 | 385.595 ms | 17.1487 ms |

注意：FP16 视觉前端速度提升明显，但成功率从 6/9 降到 5/9，不能描述为成功率不变。

## 3. 仅视觉子模块独立部署路径

TensorRT Python 与 C++ 只部署视觉编码器 + Connector，不执行完整策略闭环。

```mermaid
flowchart LR
    IN[pixel_values 1x3x512x512] --> MOD[视觉编码器 + Connector]
    MOD --> OUT[visual tokens 1x64x960]

    MOD --> ONNX[ONNX Runtime GPU FP32/FP16]
    MOD --> TRT_PY[TensorRT Python FP32 Engine]
    MOD --> TRT_CPP[C++17 TensorRT FP32 Engine]

    ONNX --> BENCH[性能评测与自动化测试]
    TRT_PY --> BENCH
    TRT_CPP --> BENCH
```

边界说明：

- TensorRT FP32 Engine 从原始 FP32 ONNX 构建，数值通过严格阈值；
- TensorRT 混合精度候选未通过数值验证，没有部署价值；
- C++ 与 Python 使用同一 Engine、同一输入，输出完全一致；
- 这里没有 TensorRT 完整 VLA 闭环，不得绘制或描述为完整闭环。

## 4. 后端与运行环境

```mermaid
flowchart TB
    CODE[Python 源码] --> VENV_VLA[.venv-vla: PyTorch VLA + LIBERO]
    CODE --> VENV_ORT[.venv-ort-gpu: ONNX Runtime GPU]
    CODE --> VENV_TRT[.venv-trt: TensorRT Python]
    CPP[C++17 源码 + CMake] --> BUILD[cpp/build/trt_infer]
    BUILD --> TRT_LIB[.venv-trt 中的 libnvinfer.so.10]
    BUILD --> CUDA_RT[系统 CUDA Runtime 12.2]
```

## 5. 评测与测试覆盖

```mermaid
flowchart LR
    MEASURE[真实输入与统一计时口径] --> LAT[平均/P50/P95/P99/吞吐量]
    MEASURE --> MEM[GPU 显存与模型大小]
    NUM[输出误差与 NaN/Inf] --> VALID[数值一致性]
    LOOP[LIBERO 成功率与动作异常] --> VALID
    PYTEST[pytest] --> VALID
    CTEST[CTest] --> VALID
    VALID --> REPORT[results/final_summary 与各阶段文档]
```

## 6. 关键边界

- 完整 VLA 闭环：PyTorch、ONNX FP32、ONNX FP16；
- 视觉子模块独立部署：ONNX Runtime、TensorRT Python、TensorRT C++；
- 性能比较必须区分模型范围、GPU、精度、I/O 口径；
- 不把视觉子模块加速等同于完整 VLA 加速；
- 不跨 Tesla T4 与 Tesla V100 计算加速比。

更多运行说明见 `README.md`，各阶段细节见 `docs/phase*_*.md`。
