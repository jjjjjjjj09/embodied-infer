# GitHub 发布准备

本轮只做发布准备，不执行 `git add`、`git commit`、`git push` 或其他 Git 写操作。

## 1. 当前 Git 状态

项目目录：

```text
/workspace/embodied_infer
```

实际 Git 仓库根目录：

```text
/workspace
```

检查到：

- `embodied_infer/` 当前整体为未跟踪目录；
- `/workspace` 根目录下存在与本任务无关的模板文件删除/修改状态；
- 本轮没有执行 `git reset`、`git clean`、`git rm` 或自动提交。

发布建议：

1. 优先在 `/workspace/embodied_infer` 初始化独立 Git 仓库；
2. 或在外部仓库中只添加 `embodied_infer/` 下建议提交的文件；
3. 不处理与本项目无关的 `/workspace` 根目录历史状态。

## 2. 适合提交的内容

### 源代码与工程文件

```text
simulation/
policies/
inference/
benchmark/
evaluation/
cpp/CMakeLists.txt
cpp/include/
cpp/src/
cpp/tests/
cpp/README.md
scripts/
configs/
tests/
pyproject.toml
requirements.txt
requirements-vla.txt
.gitignore
README.md
docs/
demo/README.md
demo/figures/
demo/media/*.mp4
```

### 小型真实性能数据

```text
results/final_summary/*.csv
results/final_summary/*.json
results/phase1/franka_demo_summary.json
results/phase1/mujoco_basic_stats.json
results/phase2/candidate/*/benchmark_summary.json
results/phase2/candidate/*/episodes.csv
results/phase3/pytorch_optimization/Tesla_T4_inference/*.csv
results/phase3/pytorch_optimization/Tesla_T4_inference/*.json
results/phase3/pytorch_optimization/closed_loop_full/*summary.json
results/phase3/pytorch_optimization/closed_loop_full/closed_loop_comparison.json
results/phase3/onnx/benchmark/cpu_benchmark_summary.json
results/phase3/onnx/gpu_benchmark/Tesla_T4_Day7/gpu_benchmark_summary.json
results/phase3/onnx/gpu_benchmark/Tesla_T4_Day7/numerical_validation.json
results/phase3/onnx/fp16_benchmark/Tesla_T4_Day8/fp16_benchmark_summary.json
results/phase3/onnx/fp16_benchmark/Tesla_T4_Day8/numerical_validation.json
results/phase3/onnx/closed_loop/Tesla_T4_Day9/benchmark_summary.json
results/phase3/onnx/closed_loop/Tesla_T4_Day9/numerical_validation.json
results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/*.json
results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/*.csv
results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01/*.json
results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01/*.csv
```

图表：

```text
demo/figures/*.png
results/**/plots/*.png
```

## 3. 不应直接提交的内容

`.gitignore` 已排除：

```text
.venv/
.venv-vla/
.venv-ort-gpu/
.venv-trt/
cpp/build/
models/**/*.safetensors
models/**/*.pth
*.onnx
*.engine
*.trt
*.plan
results/**/*.mp4
results/**/*.log
results/**/profile_*.json
third_party/LIBERO/
third_party/mujoco_menagerie/
third_party/tensorrt_sdk/include/
.env / *.key / *.pem / secrets.*
```

说明：

- 虚拟环境体积大且与平台绑定；
- 模型权重、ONNX 和 Engine 体积大，且可能有再分发限制；
- 全部仿真视频体积大，只保留 `demo/media/` 中少量代表性成功案例；
- TensorRT C++ 头文件来自 NVIDIA 官方源码分支，不作为本项目原创成果发布；
- 第三方代码库应按原许可证单独获取。

## 4. 第三方资源来源与许可证

| 资源 | 来源 | 许可证或限制 | 本项目处理方式 |
|---|---|---|---|
| SmolVLA 微调模型 | `yutongzhu/smolvla-libero-spatial-only-10k` | 模型 README 标注 `apache-2.0` | 本地保留，不提交权重；提供下载来源 |
| SmolVLA 基础模型 | `lerobot/smolvla_base` | 以官方仓库说明为准 | 不提交权重，仅引用来源 |
| LIBERO | `third_party/LIBERO/LICENSE` | MIT | 不提交完整第三方代码；保留引用和许可证说明 |
| MuJoCo Menagerie | `third_party/mujoco_menagerie/LICENSE` | 多模型混合许可证；Franka 目录为 Apache-2.0 | 不提交完整第三方资源；保留引用和许可证说明 |
| ONNX Runtime | PyPI `onnxruntime==1.24.1` | MIT | 由环境安装，不提交二进制 |
| PyTorch | PyPI / CUDA wheel | BSD-3-Clause | 由环境安装，不提交二进制 |
| TensorRT | PyPI `tensorrt==10.4.0` | Proprietary | 不提交运行库或头文件；用户提供官方 SDK |
| CUDA Runtime | 系统 CUDA 12.2 | NVIDIA 许可 | 由平台提供，不提交 |

本项目代码与文档为工程整合成果；不将第三方模型、代码或 SDK 标注为自有原创成果。

## 5. 复现资源获取

### 5.1 模型

```bash
# Hugging Face 模型来源
yutongzhu/smolvla-libero-spatial-only-10k
```

下载后放到：

```text
models/yutongzhu_smolvla_libero_spatial_only_10k/
```

并创建评测目录：

```text
models/yutongzhu_smolvla_libero_spatial_only_10k_eval/
```

该目录在当前工作区使用符号链接指向实际权重，GitHub 发布时不提交符号链接目标中的大型权重。

### 5.2 LIBERO

```text
third_party/LIBERO
```

按 LIBERO 官方仓库说明安装。本项目只提交适配代码、配置和文档，不提交完整第三方仓库。

### 5.3 ONNX 导出

```bash
PYTHONPATH=$PWD .venv-vla/bin/python inference/onnx/export.py \
  --config configs/phase3_recommended.yaml --opset 17
```

详细参数和验证流程见 `docs/phase3_onnx_export.md`。重新导出后应生成：

```text
results/phase3/onnx/exported_models/vision_connector.onnx
```

### 5.4 TensorRT Engine 构建

```bash
PYTHONPATH=$PWD .venv-trt/bin/python - <<'EOF'
from pathlib import Path
from inference.tensorrt.builder import build_engine
root = Path('/workspace/embodied_infer')
report = build_engine(
    root / 'results/phase3/onnx/exported_models/vision_connector.onnx',
    root / 'results/phase4/rebuilt/trt_fp32_from_fp32_onnx.engine',
    fp16_allowed=False,
)
print(report)
EOF
```

Engine 必须在与目标 GPU 相同架构上构建。当前提交结果中的 Engine 来自 Tesla V100；不要在 T4 上直接加载。

### 5.5 TensorRT C++ 头文件

不提交头文件。按 `docs/phase4_cpp_deployment.md` 记录的方式，从 NVIDIA 官方仓库获取：

```text
https://github.com/NVIDIA/TensorRT/tree/release/10.4/include
```

保存到：

```text
third_party/tensorrt_sdk/include/
```

C++ 链接使用 `.venv-trt` 中已安装的 `libnvinfer.so.10`，不要混用 TensorRT 11.x 头文件。

## 6. 建议提交顺序

```text
1. .gitignore
2. README.md
3. docs/
4. simulation/ policies/ inference/ benchmark/ evaluation/
5. cpp/CMakeLists.txt cpp/include cpp/src cpp/tests cpp/README.md
6. scripts/ configs/ tests/
7. pyproject.toml requirements.txt requirements-vla.txt
8. results/final_summary/
9. results/** 中的小型 JSON/CSV/plots
10. demo/README.md demo/figures/ demo/media/*.mp4
```

发布前检查：

```bash
git status --short
git check-ignore -v .venv-trt/bin/python models/yutongzhu_smolvla_libero_spatial_only_10k/model.safetensors results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/engines/trt_fp32_from_fp32_onnx.engine
git diff --check
```

不要执行自动提交或自动上传。
