# 第三阶段 Day 5：ONNX Runtime GPU 部署可行性检查

## 1. 本轮范围与结论

本轮只做只读检查和方案判断，没有：

- 卸载 `onnxruntime`；
- 安装 `onnxruntime-gpu`；
- 升级 PyTorch；
- 修改 CUDA、cuDNN 或 GPU 驱动；
- 修改系统动态库路径；
- 删除 ONNX 模型；
- 运行 LIBERO 闭环；
- 做 TensorRT 开发；
- 提交 Git。

结论：

1. GPU、驱动和设备节点均正常，PyTorch CUDA 可用。
2. 当前 ONNX Runtime 是 CPU wheel，包内没有 CUDA Provider 动态库，所以 `CUDAExecutionProvider` 缺失。
3. `onnxruntime-gpu==1.24.1` 存在 Python 3.11/Linux x86_64 wheel，版本与当前 CPU runtime 一致。
4. 官方兼容矩阵把 ORT 1.24.x 归为 CUDA 12.8 + cuDNN 9.x 构建；当前 PyTorch wheel 自带 CUDA 12.8/cuDNN 9.x 动态库，驱动 580.178.04 支持 CUDA 13.0，因此存在可行路径。
5. 推荐采用独立虚拟环境安装 GPU wheel，避免当前 `onnxruntime` 与 `onnxruntime-gpu` 共用 `onnxruntime` Python 命名空间造成冲突。
6. 本轮未实际安装，因此“能否加载 CUDAExecutionProvider”是可行性判断，仍需下一步安装后实测确认。

## 2. 实际 GPU 环境

`nvidia-smi` 实测输出：

| 项目 | 实测值 |
|---|---|
| GPU | Tesla T4 |
| NVIDIA-SMI 版本 | 580.178.04 |
| 驱动版本 | 580.178.04 |
| `nvidia-smi` 显示 CUDA Version | 13.0 |
| 显存 | 16384 MiB（约 16 GiB） |
| 当前 GPU 利用率 | 0% |
| 当前显存占用 | 0 MiB |
| MIG | Off |

设备节点实际存在：

```text
/dev/nvidia0
/dev/nvidiactl
/dev/nvidia-uvm
/dev/nvidia-uvm-tools
```

PyTorch 实测：

| 项目 | 实测值 |
|---|---|
| Python | 3.11.1 |
| 解释器 | `/workspace/embodied_infer/.venv-vla/bin/python` |
| `torch.__version__` | `2.7.0+cu126` |
| `torch.__file__` | `/root/.pyenv/versions/3.11.1/lib/python3.11/site-packages/torch/__init__.py` |
| `torch.version.cuda` | `12.6` |
| `torch._C._cuda_getCompiledVersion()` | `12060` |
| `torch.cuda.is_available()` | `True` |
| GPU 名称 | Tesla T4 |
| Compute Capability | `(7, 5)` |
| `torch.cuda.device_count()` | 1 |
| PyTorch 报告显存 | 总计约 15.56 GiB，空闲约 15.45 GiB |
| `torch.backends.cudnn.version()` | `90501` |
| `torch.backends.cudnn.is_available()` | `True` |

CUDA 实际矩阵乘法已在此前阶段验证通过，本轮 GPU 可见性再次确认。

## 3. CUDA 和 cuDNN 版本

当前环境同时存在两套 CUDA/cuDNN 库来源。

### 3.1 系统 CUDA Toolkit

```text
nvcc: NVIDIA (R) Cuda compiler driver
Cuda compilation tools, release 12.2, V12.2.140
Build cuda_12.2.r12.2/compiler.33191640_0
```

`ldconfig -p` 可见：

```text
libcuda.so.1       -> /usr/lib/x86_64-linux-gnu/libcuda.so.1
libcudart.so.12    -> /usr/local/cuda-12.2/targets/x86_64-linux/lib/libcudart.so.12
libcublas.so.12    -> /usr/local/cuda-12.2/targets/x86_64-linux/lib/libcublas.so.12
libcublasLt.so.12  -> /usr/local/cuda-12.2/targets/x86_64-linux/lib/libcublasLt.so.12
libcufft.so.11     -> /usr/local/cuda-12.2/targets/x86_64-linux/lib/libcufft.so.11
libcurand.so.10    -> /usr/local/cuda-12.2/targets/x86_64-linux/lib/libcurand.so.10
libnvidia-ml.so.1  -> /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1
```

系统 CUDA Toolkit 是 12.2，低于 ORT 1.24.x 官方表中的 12.8 构建版本，因此不能仅依赖 `/usr/local/cuda-12.2/lib64` 中的旧运行时库。

### 3.2 PyTorch wheel 自带 CUDA/cuDNN 库

`ldd torch/_C*.so` 实测显示 PyTorch 实际加载：

```text
libcudart.so.12    -> .../site-packages/nvidia/cuda_runtime/lib/libcudart.so.12
libcudnn.so.9      -> .../site-packages/nvidia/cudnn/lib/libcudnn.so.9
libcufft.so.11     -> .../site-packages/nvidia/cufft/lib/libcufft.so.11
libcurand.so.10    -> .../site-packages/nvidia/curand/lib/libcurand.so.10
libcublas.so.12    -> .../site-packages/nvidia/cublas/lib/libcublas.so.12
libcublasLt.so.12  -> .../site-packages/nvidia/cublas/lib/libcublasLt.so.12
```

相关 Python 包版本：

| 包 | 版本 |
|---|---|
| `nvidia-cuda-runtime-cu12` | 12.8.90 |
| `nvidia-cuda-nvrtc-cu12` | 12.8.93 |
| `nvidia-cublas-cu12` | 12.8.4.1 |
| `nvidia-cudnn-cu12` | 9.10.2.21 |
| `nvidia-cufft-cu12` | 11.3.3.83 |
| `nvidia-curand-cu12` | 10.3.9.90 |
| `nvidia-cusolver-cu12` | 11.7.3.90 |
| `nvidia-cusparse-cu12` | 12.5.8.93 |
| `nvidia-nccl-cu12` | 2.27.5 |
| `nvidia-nvjitlink-cu12` | 12.8.93 |

PyTorch 运行时报告的 cuDNN 是 `90501`，wheel 元数据为 `9.10.2.21`；两者主版本均为 cuDNN 9.x，符合 ORT 1.24.x 对 cuDNN 9.x 的要求。

当前 `LD_LIBRARY_PATH` 中有多段重复的：

```text
/usr/local/cuda-12.2/lib64
```

如果未来加载 ORT GPU，建议让 PyTorch 先导入以预加载其自带 CUDA 12.8/cuDNN 9.x 库，或调用 `onnxruntime.preload_dlls()`；不要为了适配 ORT 修改系统级动态库路径。

## 4. ONNX Runtime 当前配置

实测：

| 项目 | 结果 |
|---|---|
| `onnxruntime.__version__` | `1.24.1` |
| 安装位置 | `/root/.pyenv/versions/3.11.1/lib/python3.11/site-packages` |
| `onnxruntime.get_available_providers()` | `['AzureExecutionProvider', 'CPUExecutionProvider']` |
| `CUDAExecutionProvider` | 不可用 |
| `onnxruntime-gpu` 元数据 | 缺失 |
| `hasattr(ort, 'preload_dlls')` | True |
| 构建信息 | `git-commit-id=470ae16099, build type=Release` |

当前 `onnxruntime/capi/` 实测包含：

```text
libonnxruntime.so.1.24.1
libonnxruntime_providers_shared.so
onnxruntime_pybind11_state.cpython-311-x86_64-linux-gnu.so
```

没有发现：

```text
libonnxruntime_providers_cuda.so
```

`ldd onnxruntime_pybind11_state*.so` 没有输出任何 CUDA/cuDNN 依赖。

结论：当前包是 CPU-only wheel。Provider 缺失不是驱动或设备节点问题，而是安装的 wheel 本身没有包含 CUDA EP 组件，也没有 CUDA 构建元数据。

## 5. GPU Provider 缺失原因与依赖冲突风险

### 5.1 缺失原因

当前安装的是：

```text
onnxruntime==1.24.1
```

PyPI 上 `onnxruntime` 与 `onnxruntime-gpu` 是两个不同发行包：

- `onnxruntime`：CPU-only；
- `onnxruntime-gpu`：包含 CUDA Execution Provider 组件。

当前包内缺少 `libonnxruntime_providers_cuda.so`，所以即使 GPU 完全可用，也不能凭运行时配置创建 `CUDAExecutionProvider`。

### 5.2 与 PyTorch 的兼容性

官方 CUDA EP 兼容矩阵显示：

| ORT 版本 | CUDA | cuDNN |
|---|---:|---:|
| 1.26.x – 1.21.x | 12.8 | 9.x |

因此 `1.24.x` 对应 CUDA 12.8 + cuDNN 9.x。当前环境满足：

- 驱动 580.178.04 支持 CUDA 13.0，高于 12.8 所需驱动能力；
- PyTorch wheel 自带 CUDA runtime 12.8.90；
- PyTorch wheel 自带 cuDNN 9.x；
- cuDNN 主版本一致；
- GPU 计算能力 7.5，Tesla T4 可运行当前 FP32 ONNX 模型。

官方说明还指出，当 PyTorch 与 ORT GPU 的 CUDA/cuDNN 主版本一致时，可以通过先 `import torch` 或调用 `ort.preload_dlls()` 复用 PyTorch 自带的动态库，避免额外安装 CUDA Toolkit/cuDNN。

### 5.3 依赖冲突风险

本环境有一个既存异常：

| 检查项 | 结果 |
|---|---|
| 运行时 `torch.__version__` | `2.7.0+cu126` |
| `importlib.metadata.version('torch')` | `2.10.0` |
| torch dist-info 目录 | `torch-2.0.0.dist-info`、`torch-2.7.0.dist-info`、`torch-2.10.0.dist-info` 同时存在 |

这说明 site-packages 中有多个 torch 元数据残留，pip 解析出的版本与运行时版本不一致。

另外：

- 当前 `onnxruntime` 安装在 base site-packages；
- `.venv-vla` 使用 `--system-site-packages`；
- `onnx==1.23.2` 安装在 `.venv-vla` 本地；
- `onnxruntime-gpu` 与 `onnxruntime` 都提供 `onnxruntime` Python 包命名空间。

因此不建议直接在 `.venv-vla` 中原地安装 `onnxruntime-gpu`：

1. 容易与现有 `onnxruntime` 文件重叠；
2. 会改变 Day 3/Day 4 CPU 基准的运行环境；
3. 当前 torch 元数据已经不一致，直接让 pip 解析依赖可能带来额外风险。

本轮按限制未做任何安装。

## 6. GPU 部署可行性

| 检查项 | 判断 |
|---|---|
| GPU 硬件 | 可行，Tesla T4 16 GiB |
| 驱动 | 可行，580.178.04 支持 CUDA 13.0 |
| 设备节点 | 可行，`/dev/nvidia*` 均存在 |
| PyTorch CUDA | 可行，CUDA 矩阵与 cuDNN 可用 |
| 系统 CUDA Toolkit | 12.2，单独看低于 ORT 1.24.x 官方 12.8 构建 |
| PyTorch 自带 CUDA 库 | 可行，runtime 12.8.90、cuDNN 9.x |
| cuDNN 主版本 | 可行，均为 9.x |
| ORT-GPU 包可用性 | 可行，PyPI 有 `onnxruntime-gpu==1.24.1` cp311 Linux wheel |
| 容器内加载 CUDA EP | 条件具备，但本轮未安装，需下一步实测 |
| 原地安装安全性 | 不推荐，存在命名空间和 torch 元数据风险 |
| 推荐方式 | 独立虚拟环境安装 GPU wheel，复用 PyTorch CUDA 动态库 |

总体判断：**存在兼容方案，不是硬件或驱动阻塞**。主要风险来自 Python 包命名空间和当前环境已有依赖元数据混乱，而不是 GPU/CUDA/cuDNN 本身。

## 7. 推荐的兼容版本

推荐：

```text
onnxruntime-gpu==1.24.1
```

原因：

1. 与当前 `onnxruntime==1.24.1` 版本一致；
2. PyPI 存在 Python 3.11、Linux x86_64 wheel；
3. 官方将该系列归入 CUDA 12.8 + cuDNN 9.x；
4. 不需要升级 PyTorch；
5. 不需要安装 TensorRT；
6. 不需要安装 CUDA 11 专用 feed；
7. 不需要修改 CUDA/cuDNN 系统动态库。

备选：

```text
onnxruntime-gpu==1.24.4
```

同一 1.24.x 系列，仍属 CUDA 12.8 + cuDNN 9.x；但为避免引入与当前 CPU 结果不同的小版本差异，优先选 `1.24.1`。

不建议：

- `onnxruntime-gpu>=1.27`：PyPI 默认转向 CUDA 13.0，虽然驱动支持，但会偏离当前 CUDA 12.x/PyTorch 路径；
- CUDA 11 feed 版本：当前环境主路径是 CUDA 12.x；
- 原地覆盖 `.venv-vla` 的 CPU runtime。

## 8. 下一步安装及验证命令

以下命令仅作为下一步建议，本轮没有执行。

### 8.1 创建独立 GPU 验证环境

```bash
cd /workspace/embodied_infer

/root/.pyenv/versions/3.11.1/bin/python3.11 -m venv --system-site-packages .venv-ort-gpu

.venv-ort-gpu/bin/pip install --no-deps onnxruntime-gpu==1.24.1
```

说明：

- `--system-site-packages` 用于复用 base 环境中的 PyTorch 和 CUDA wheel 动态库；
- `--no-deps` 避免 pip 重新解析并升级 NumPy、PyTorch 相关依赖；
- `onnxruntime` 仍在 base 环境，没有被卸载；
- 新环境本地的 `onnxruntime-gpu` 会提供优先加载的 `onnxruntime` 模块。

如需在该环境重新做 ONNX checker，可额外安装，但本轮不需要：

```bash
.venv-ort-gpu/bin/pip install --no-deps onnx==1.23.2
```

### 8.2 验证 Provider 与库来源

```bash
cd /workspace/embodied_infer

.venv-ort-gpu/bin/python - <<'PY'
import torch
import onnxruntime as ort

print("torch:", torch.__version__, torch.version.cuda)
print("cudnn:", torch.backends.cudnn.version())
print("ort:", ort.__version__)
print("ort_file:", ort.__file__)
print("providers:", ort.get_available_providers())
assert "CUDAExecutionProvider" in ort.get_available_providers()
PY
```

`import torch` 必须在 `import onnxruntime` 之前，让 PyTorch 先加载兼容的 CUDA 12.8/cuDNN 9.x 动态库。

如果 Provider 仍未出现，再尝试：

```bash
.venv-ort-gpu/bin/python - <<'PY'
import onnxruntime as ort
ort.preload_dlls(cuda=True, cudnn=True)
print(ort.get_available_providers())
PY
```

### 8.3 验证 ONNX 模型能在 CUDA EP 上创建 Session

```bash
cd /workspace/embodied_infer

.venv-ort-gpu/bin/python - <<'PY'
import torch
import onnxruntime as ort

model = "results/phase3/onnx/exported_models/vision_connector.onnx"
sess = ort.InferenceSession(model, providers=["CUDAExecutionProvider"])
print("active_providers:", sess.get_providers())
print("input:", [(i.name, i.shape, i.type) for i in sess.get_inputs()])
print("output:", [(o.name, o.shape, o.type) for o in sess.get_outputs()])
PY
```

只有上述检查成功，才能进入下一步 GPU 延迟基准。本轮不进行 GPU 推理基准，也不把 CPU 结果描述为 GPU 加速。

## 9. 官方参考

- ONNX Runtime Install：`https://onnxruntime.ai/docs/install/`
- ONNX Runtime CUDA Execution Provider：`https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html`
- PyPI `onnxruntime-gpu/1.24.1` JSON：`https://pypi.org/pypi/onnxruntime-gpu/1.24.1/json`

本轮完成检查后停止。
