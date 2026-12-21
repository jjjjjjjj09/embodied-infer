# C++ TensorRT 推理模块

本目录只实现视觉编码器 + Connector 的 C++ TensorRT 推理，不实现完整 SmolVLA，不开发 ONNX Parser、Plugin 或自定义 CUDA Kernel。

## 目录结构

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
└── README.md
```

## 依赖来源

- CUDA Runtime 头文件：`/usr/local/cuda/include`
- CUDA Runtime 动态库：`/usr/local/cuda/lib64/libcudart.so`
- TensorRT C++ 头文件：NVIDIA 官方仓库 `NVIDIA/TensorRT` 的 `release/10.4` 分支，保存在 `third_party/tensorrt_sdk/include`
- TensorRT 动态库：复用 `.venv-trt/lib/python3.11/site-packages/tensorrt_libs/libnvinfer.so.10`

没有安装系统级 TensorRT，没有覆盖 `.venv-trt` 中的运行库。

## 编译

```bash
cd /workspace/embodied_infer
cmake -S cpp -B cpp/build \
  -DPROJECT_ROOT=/workspace/embodied_infer \
  -DTEST_ENGINE=/workspace/embodied_infer/results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/engines/trt_fp32_from_fp32_onnx.engine \
  -DTEST_INPUT=/workspace/embodied_infer/results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01/input_pixel_values.bin
cmake --build cpp/build -j2
```

## 准备真实输入

```bash
PYTHONPATH=$PWD .venv-trt/bin/python scripts/prepare_cpp_input.py \
  --input results/phase3/onnx/benchmark/input_pixel_values.npy \
  --output results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01/input_pixel_values.bin \
  --metadata results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01/input_metadata.json
```

## 运行真实推理

```bash
LD_LIBRARY_PATH="$PWD/.venv-trt/lib/python3.11/site-packages/tensorrt_libs:/usr/local/cuda/lib64:$LD_LIBRARY_PATH" \
cpp/build/trt_infer \
  --engine results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/engines/trt_fp32_from_fp32_onnx.engine \
  --input results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01/input_pixel_values.bin \
  --output results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01/cpp_output.bin \
  --mode both \
  --warmup 10 \
  --iterations 50
```

参数：

```text
--engine       TensorRT Engine 路径
--input        FP32 二进制输入，shape 固定 (1,3,512,512)
--output       FP32 二进制输出，shape 固定 (1,64,960)
--mode         e2e | device | both
--warmup       预热次数
--iterations   正式推理次数
```

## C++ Runtime

`TensorRTEngine` 支持：

- `load(engine_path)`
- `infer(host_input, host_output)`
- `inferDevice(device_input, device_output)`
- `inputTensor()`
- `outputTensor()`
- `ioTensors()`
- `getStats()`
- `trtVersion()`
- `close()`

实现细节：

- 二进制读取 Engine；
- `createInferRuntime()`；
- `deserializeCudaEngine()`；
- `createExecutionContext()`；
- 动态检查 IO 张量名称、shape、dtype 和 I/O mode；
- `cudaMalloc` / `cudaFree` RAII；
- `cudaMemcpyAsync`；
- 非阻塞 CUDA Stream；
- `setTensorAddress()`；
- `enqueueV3()`；
- `cudaStreamSynchronize()`；
- `std::chrono` 墙钟计时。

## 测试

```bash
cd /workspace/embodied_infer/cpp
LD_LIBRARY_PATH="$PWD/../.venv-trt/lib/python3.11/site-packages/tensorrt_libs:/usr/local/cuda/lib64:$LD_LIBRARY_PATH" \
ctest --test-dir build --output-on-failure
```

结果：`3/3` 通过，覆盖：

- Engine 文件不存在；
- 非法 mode；
- 错误输入长度；
- Engine 元数据读取；
- 真实 GPU 推理；
- 输出文件生成；
- 延迟统计函数。
