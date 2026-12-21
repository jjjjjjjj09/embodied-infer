# 第四阶段 Day 3：C++ TensorRT 推理部署

## 1. 结论

本轮完成了一个可独立编译、独立运行的 C++ TensorRT FP32 推理程序，并使用真实输入在 Tesla V100 上完成 GPU 推理、数值验证、性能对比和自动化测试。

核心结论：

1. C++ 程序成功加载 Day2 通过严格数值验证的 FP32 Engine；
2. C++ 与 Python TensorRT 输出完全一致：`max_abs_error = 0`，`mean_abs_error = 0`，`cosine = 1.0`；
3. C++ E2E 平均 `22.0974 ms`，Python E2E 平均 `22.1311 ms`；
4. C++ GPU 常驻平均 `21.5204 ms`，Python GPU 常驻平均 `21.6066 ms`；
5. 两者性能基本相同，说明核心收益来自 TensorRT 引擎本身，C++ 主要价值是独立部署能力；
6. CTest `3/3` 通过，Python 相关测试 `21/21` 通过；
7. 已达到 C++ 部署核心验收要求。

## 2. 实际 GPU 和软件环境

| 项目 | 结果 |
|---|---|
| GPU | Tesla V100-SXM2-32GB |
| GPU UUID | `GPU-8ae1c385-583b-fb4c-ea69-0594d79ba3b4` |
| Compute Capability | `7.0` |
| NVIDIA 驱动 | 580.178.04 |
| g++ | 13.3.0 |
| CMake | 4.0.2 |
| CUDA Runtime | CUDA 12.2 |
| CUDA Runtime header | `/usr/local/cuda/include/cuda_runtime_api.h` |
| CUDA Runtime lib | `/usr/local/cuda/lib64/libcudart.so` |
| TensorRT Python | `10.4.0` |
| TensorRT C++ runtime version int | `100400` |

所有数据来自同一张 V100。

## 3. TensorRT C++ SDK 获取方式及版本

Day2 检查发现环境缺少：

```text
NvInfer.h
NvInferRuntime.h
NvOnnxParser.h
```

本轮只加载已构建好的 Engine，不需要 C++ ONNX Parser，因此没有获取 `NvOnnxParser.h`。

头文件来源：

```text
NVIDIA/TensorRT 官方 GitHub 仓库
分支：release/10.4
commit：08ad45bf3df848e722dfdc7d01474b5ba2eff7e9
URL：https://github.com/NVIDIA/TensorRT/tree/release/10.4/include
```

保存位置：

```text
third_party/tensorrt_sdk/include/
```

版本宏：

```text
NV_TENSORRT_MAJOR 10
NV_TENSORRT_MINOR 4
NV_TENSORRT_PATCH 0
NV_TENSORRT_BUILD 26
```

链接的动态库仍是 `.venv-trt` 中已验证的：

```text
.venv-trt/lib/python3.11/site-packages/tensorrt_libs/libnvinfer.so.10
```

最小 C++ 程序返回 `getInferLibVersion() = 100400`，即 TensorRT 10.4.0。随后真实 Engine 反序列化与推理成功，证明头文件与运行库兼容。

未使用 sudo，未安装系统级 TensorRT，未覆盖 `.venv-trt` 动态库，未升级 CUDA 或驱动。

## 4. CMake 配置和编译结果

项目配置：

- C++17；
- CMake 4.0.2；
- `-Wno-deprecated-declarations` 仅用于抑制 TensorRT 头文件自身废弃 API 警告；
- 静态库：`trt_runtime`；
- 命令行程序：`trt_infer`；
- 测试程序：`trt_runtime_tests`。

编译结果：

```text
[100%] Built target trt_infer
[100%] Built target trt_runtime_tests
```

动态库通过绝对路径链接，并设置 RPATH：

```text
.venv-trt/lib/python3.11/site-packages/tensorrt_libs
/usr/local/cuda/lib64
```

## 5. 新增代码及项目结构

```text
cpp/
├── CMakeLists.txt
├── include/
│   ├── cuda_buffer.hpp
│   └── trt_engine.hpp
├── src/
│   ├── cuda_buffer.cpp
│   ├── trt_engine.cpp
│   └── main.cpp
├── tests/
│   └── test_runtime.cpp
├── build/
└── README.md
```

辅助脚本：

```text
scripts/prepare_cpp_input.py
scripts/benchmark_cpp_deployment_python.py
scripts/summarize_cpp_deployment.py
tests/test_phase4_cpp_deployment.py
```

没有修改任何现有 Python 后端默认行为。

## 6. 使用的 Engine

```text
results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/engines/trt_fp32_from_fp32_onnx.engine
```

SHA256：

```text
72c29ba35d6f2e26e2f4fec95b530d3aedeb1c1c2f97a2ec4485f1cab88d61c7
```

核对信息：

| 项目 | 结果 |
|---|---|
| 来源 | 原始 FP32 ONNX |
| 构建 GPU | Tesla V100-SXM2-32GB |
| TensorRT | 10.4.0 |
| 输入 | `pixel_values`, FP32, `(1,3,512,512)` |
| 输出 | `visual_tokens`, FP32, `(1,64,960)` |
| Day2 数值验证 | 通过严格阈值 |
| FP16 flag | 否 |

## 7. C++ TensorRT Runtime 实现流程

`TensorRTEngine::load()`：

1. 读取 `.engine` 二进制文件；
2. 检查文件存在且非空；
3. `createInferRuntime()`；
4. `deserializeCudaEngine()`；
5. `createExecutionContext()`；
6. 遍历 `getNbIOTensors()`；
7. 核对每个 IO 张量的名称、mode、shape、dtype；
8. 确认只有一个 FP32 输入和一个 FP32 输出；
9. 确认输入 `(1,3,512,512)`、输出 `(1,64,960)`；
10. 分配 GPU buffer；
11. 创建非阻塞 CUDA Stream；
12. 记录加载耗时。

推理：

- `infer(host_input, host_output)`：H2D → `enqueueV3()` → Stream 同步 → D2H → Stream 同步；
- `inferDevice(device_input, device_output)`：设备常驻地址 → `enqueueV3()` → Stream 同步；
- 每次均调用 `setTensorAddress()`；
- 使用 `std::chrono` 记录墙钟时间；
- 不把输入读取、Engine 初始化混入稳态推理延迟。

## 8. GPU 显存管理方式

使用 CUDA Runtime API 和 RAII：

```text
cudaMalloc / cudaFree
cudaStreamCreateWithFlags / cudaStreamDestroy
cudaMemcpyAsync
cudaStreamSynchronize
```

`CudaBuffer` 在析构时自动释放显存，异常路径不会泄漏。

推理循环中不重复分配相同大小显存。

显存统计：

- 容器内 `nvidia-smi --query-compute-apps` 没有返回进程行；
- 因此另做设备显存采样；
- C++ 运行期间设备显存峰值增量：`903 MiB`；
- Python 运行期间设备显存峰值增量：`957 MiB`；
- 来源为 `nvidia-smi device memory.used`，不是单进程精确显存，也不是 PyTorch allocator 数据。

## 9. CUDA Stream 实现方式

使用：

```cpp
cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)
```

执行：

```cpp
context_->setTensorAddress(inputName, input);
context_->setTensorAddress(outputName, output);
context_->enqueueV3(stream_->get());
cudaStreamSynchronize(stream_->get());
```

所有 H2D、D2H 也使用同一 Stream，保证顺序正确。

## 10. 真实 GPU 推理结果

输出文件：

```text
results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01/cpp_output.bin
```

大小：

```text
245760 bytes = 1 × 64 × 960 × 4
```

运行时输出：

```text
trt_cpp_version_int: 100400
input_shape: [1,3,512,512]
output_shape: [1,64,960]
engine_load_ms: 588.830
input_read_ms: 4.78283
e2e_mean_ms: 22.0974
device_resident_mean_ms: 21.5204
```

无 NaN/Inf。

## 11. C++ 与 Python 数值一致性

参考：

```text
python_reference.npy
```

由同一 Python TensorRT Runtime、同一 Engine、同一输入生成。

严格阈值：

```text
max_abs_error <= 0.001
mean_abs_error <= 0.0001
cosine_similarity >= 0.999999
```

实测结果：

| 指标 | 结果 |
|---|---:|
| 输出 shape | `(1,64,960)` |
| 输出 dtype | float32 |
| max_abs_error | `0.0` |
| mean_abs_error | `0.0` |
| cosine_similarity | `1.0` |
| NaN | 无 |
| Inf | 无 |
| 结论 | 通过 |

## 12. Python 与 C++ 性能差异

每组：

- 预热 10 次；
- 正式 50 次；
- batch size 1；
- 同一 Engine；
- 同一输入；
- 同一 GPU；
- 每次推理后同步。

### CPU→GPU→CPU

| 方案 | 平均 | P50 | P95 | P99 | 吞吐量 |
|---|---:|---:|---:|---:|---:|
| Python TensorRT FP32 | 22.1311 ms | 22.0987 ms | 22.3290 ms | 22.4238 ms | 45.1853 sample/s |
| C++ TensorRT FP32 | 22.0974 ms | 21.9379 ms | 22.9500 ms | 23.2613 ms | 45.2543 sample/s |

Python / C++ 平均比值：`1.0015×`。

### GPU 常驻

| 方案 | 平均 | P50 | P95 | P99 | 吞吐量 |
|---|---:|---:|---:|---:|---:|
| Python TensorRT FP32 | 21.6066 ms | 21.5012 ms | 21.6817 ms | 24.1364 ms | 46.2821 sample/s |
| C++ TensorRT FP32 | 21.5204 ms | 21.5142 ms | 21.6541 ms | 21.6720 ms | 46.4675 sample/s |

Python / C++ 平均比值：`1.0040×`。

分析：

- 两种语言调用同一套 TensorRT 底层执行；
- 平均延迟差异约 1%，属于正常波动；
- C++ P99 在 E2E 口径更高，受到主机侧拷贝和调度波动影响；
- 本轮不宣称 C++ 比 Python 有算法级加速；
- C++ 的核心价值是独立部署能力和明确的生产路径。

## 13. C++ 和 Python 测试实际结果

CTest：

```text
100% tests passed, 0 tests failed out of 3
Total Test time (real) = 0.88 sec
```

覆盖：

- Engine 文件不存在；
- 非法 mode；
- 错误输入长度；
- Engine 元数据读取；
- 真实 GPU 推理；
- 输出文件生成；
- 延迟统计函数。

Python：

```text
21 passed in 5.39s
```

覆盖：

- SDK/环境记录；
- 构建报告；
- 二进制输入 shape；
- 数值一致性；
- 阈值拒绝；
- 性能汇总；
- 图表存在；
- 以及此前 TensorRT Python 后端测试。

## 14. 图表及结果文件位置

结果目录：

```text
results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01/
```

主要文件：

```text
environment_snapshot.json
sdk_check.json
build_report.json
numerical_validation.json
benchmark_summary.json
inference_latency.csv
comparison.csv
input_pixel_values.bin
input_metadata.json
cpp_output.bin
python_reference.npy
memory_monitor.json
logs/
plots/
```

图表：

```text
plots/01_latency_python_vs_cpp.png
plots/02_percentiles_python_vs_cpp.png
```

## 15. README 和技术文档

新增：

```text
cpp/README.md
docs/phase4_cpp_deployment.md
```

根目录 README 仅追加本轮成果。

## 16. 当前限制

1. 只部署视觉编码器 + Connector，不是完整 SmolVLA；
2. 没有 C++ ONNX Parser，本轮只加载已有 Engine；
3. 没有 Plugin、没有自定义 CUDA Kernel；
4. 没有 INT8/INT4；
5. 没有 LIBERO 闭环；
6. 没有 Python Binding 或 RPC 服务；
7. 容器内无法获取精确单进程显存，只能提供设备显存峰值增量；
8. TensorRT Engine 不保证跨 GPU 架构或版本可移植；
9. TensorRT 头文件来自官方 GitHub 源码分支，而非完整 SDK tar 包；版本宏为 10.4.0 build 26，与运行库 10.4.0 序列化 Engine 实测兼容。

## 17. 面试知识点

1. C++ 部署可以复用 Python 阶段构建的 TensorRT Engine；
2. TensorRT 10.x 的反序列化使用 `deserializeCudaEngine()`；
3. TensorRT 10.x 使用 `setTensorAddress()` 和 `enqueueV3()`；
4. Engine 必须先核对真实 IO 张量名、shape、dtype，再分配 buffer；
5. `cudaMalloc/cudaFree` 应使用 RAII 管理，避免异常路径泄漏；
6. H2D、推理、D2H 应使用同一 CUDA Stream；
7. `cudaStreamSynchronize()` 是获取稳态墙钟延迟的必要条件；
8. 计时不能混入 Engine 加载、文件读取和首次 kernel 初始化；
9. 同一 Engine、同一输入下，C++ 与 Python 输出应完全一致；
10. C++ 与 Python 性能相近是正常的，因为底层都是 TensorRT Runtime；
11. 头文件版本需要匹配运行库主次版本，最终以真实反序列化与推理为兼容性证据；
12. 设备显存增量不等于精确的进程显存，文档必须说明统计来源。

## 18. 是否达到 C++ 部署核心验收要求

已达到。

完成项：

- 独立目录；
- 官方 10.4 头文件；
- CMake 构建；
- C++17；
- TensorRT Runtime；
- CUDA Buffer/Stream；
- 真实 Engine 读取；
- 真实输入 GPU 推理；
- 与 Python 完全一致；
- C++/Python 正式性能对比；
- CTest 与 Python 测试；
- 图表、日志、文档和 README。

本轮完成核心目标后停止，不进入项目最终交付阶段。
