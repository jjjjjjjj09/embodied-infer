"""Generate final delivery checklist from the actual project tree."""
from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/final_delivery_checklist.md"

ITEMS = [
    ("基础仿真源码", "simulation/", "运行必需", "否", "否"),
    ("策略与 Adapter", "policies/", "运行必需", "否", "否"),
    ("PyTorch/ONNX/TensorRT 后端", "inference/", "运行必需", "否", "否"),
    ("计时工具", "benchmark/", "运行必需", "否", "否"),
    ("闭环评测", "evaluation/", "运行必需", "否", "否"),
    ("C++ 源码", "cpp/CMakeLists.txt", "运行必需", "否", "否"),
    ("C++ Runtime", "cpp/include/", "运行必需", "否", "否"),
    ("C++ 实现", "cpp/src/", "运行必需", "否", "否"),
    ("C++ 测试", "cpp/tests/", "测试", "否", "否"),
    ("C++ 可执行文件", "cpp/build/trt_infer", "运行必需", "否", "否"),
    ("配置", "configs/", "运行必需", "否", "否"),
    ("运行与评测脚本", "scripts/", "运行必需", "否", "否"),
    ("pytest 测试", "tests/", "测试", "否", "否"),
    ("最终 README", "README.md", "运行说明", "否", "否"),
    ("历史 README", "docs/development_history_readme.md", "展示", "否", "否"),
    ("架构文档", "docs/architecture.md", "展示", "是", "否"),
    ("交付清单", "docs/final_delivery_checklist.md", "展示", "否", "否"),
    ("GitHub 发布准备", "docs/github_release_preparation.md", "展示", "否", "否"),
    ("阶段文档", "docs/", "展示", "否", "否"),
    ("基础环境", ".venv/bin/python", "运行必需", "否", "否"),
    ("VLA 环境", ".venv-vla/bin/python", "运行必需", "否", "否"),
    ("ORT GPU 环境", ".venv-ort-gpu/bin/python", "运行必需", "否", "否"),
    ("TensorRT 环境", ".venv-trt/bin/python", "运行必需", "否", "否"),
    ("SmolVLA 权重", "models/yutongzhu_smolvla_libero_spatial_only_10k/model.safetensors", "运行必需", "否", "是"),
    ("评测模型目录", "models/yutongzhu_smolvla_libero_spatial_only_10k_eval/", "运行必需", "否", "是"),
    ("FP32 ONNX", "results/phase3/onnx/exported_models/vision_connector.onnx", "运行必需", "否", "是"),
    ("FP16 ONNX", "results/phase3/onnx/fp16/vision_connector_fp16_v5.onnx", "展示", "否", "是"),
    ("TensorRT FP32 Engine", "results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/engines/trt_fp32_from_fp32_onnx.engine", "运行必需", "否", "是"),
    ("C++ 头文件", "third_party/tensorrt_sdk/include/NvInfer.h", "C++ 编译必需", "否", "是"),
    ("LIBERO", "third_party/LIBERO/", "运行必需", "否", "是"),
    ("MuJoCo Menagerie", "third_party/mujoco_menagerie/", "运行必需", "否", "是"),
    ("Phase1 结果", "results/phase1/", "展示", "是", "否"),
    ("Phase2 结果", "results/phase2/", "展示", "是", "否"),
    ("Phase3 PyTorch 优化结果", "results/phase3/pytorch_optimization/", "展示", "是", "否"),
    ("Phase3 ONNX 结果", "results/phase3/onnx/", "展示", "是", "否"),
    ("Phase4 TensorRT 结果", "results/phase4/tensorrt_optimization/", "展示", "是", "否"),
    ("Phase4 C++ 结果", "results/phase4/cpp_deployment/", "展示", "是", "否"),
    ("最终汇总", "results/final_summary/", "展示", "是", "否"),
    ("最终测试报告", "results/final_summary/test_results.json", "展示", "否", "否"),
    ("最终汇总生成脚本", "scripts/generate_final_summary.py", "复现", "否", "否"),
    ("交付清单生成脚本", "scripts/generate_final_checklist.py", "复现", "否", "否"),
    ("统一演示入口", "scripts/run_demo.py", "运行入口", "否", "否"),
    ("Demo 说明", "demo/README.md", "展示", "否", "否"),
    ("Demo 视频", "demo/media/", "展示", "是", "否"),
    ("Demo 图表", "demo/figures/", "展示", "是", "否"),
    ("Git 忽略规则", ".gitignore", "发布准备", "否", "否"),
]


def status(path: str) -> str:
    p = ROOT / path
    return "存在" if p.exists() else "缺失"


def main() -> None:
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,compute_cap", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    lines = [
        "# 最终交付清单",
        "",
        "本清单由 `scripts/generate_final_checklist.py` 根据当前项目文件实际存在状态生成。",
        "未发现的文件明确标注为“缺失”。",
        "",
        "## 1. 当前环境",
        "",
        f"- GPU：`{gpu}`",
        "- Git 仓库根目录：`/workspace`（项目目录 `embodied_infer/` 当前整体未跟踪）",
        "- 本轮未执行 Git 写操作，未删除或移动任何历史文件。",
        "",
        "## 2. 文件与模块清单",
        "",
        "| 文件/模块 | 实际路径 | 状态 | 运行必需 | 展示素材 | 需用户额外下载 |",
        "|---|---|---|---|---|---|",
    ]
    for name, path, required, display, download in ITEMS:
        lines.append(f"| {name} | `{path}` | {status(path)} | {required} | {display} | {download} |")
    lines += [
        "",
        "## 3. 当前限制与发布边界",
        "",
        "- 虚拟环境、模型权重、ONNX、Engine、C++ 头文件、第三方仓库均保留在本地，但不建议直接提交 GitHub；",
        "- `third_party/tensorrt_sdk/include/` 需要从 NVIDIA 官方仓库按文档获取；",
        "- `models/` 中的模型权重来自 Hugging Face，按原模型 README 标注的 apache-2.0 使用，不作为本项目原创模型；",
        "- LIBERO 为 MIT，MuJoCo Menagerie 目录包含多模型混合许可证，Franka 目录为 Apache-2.0；",
        "- TensorRT 运行库为 Proprietary，不提交运行库或头文件；",
        "- 所有历史实验数据均保留，未进行覆盖式重构。",
        "",
        "## 4. 最终交付状态",
        "",
        "- 项目核心代码、配置、脚本、测试、文档、Demo 和结果汇总均已生成；",
        "- 完整闭环路径：PyTorch、ONNX FP32 视觉前端、ONNX FP16 视觉前端；",
        "- 仅视觉子模块独立部署：ORT、TensorRT Python、TensorRT C++；",
        "- 详细发布建议见 `docs/github_release_preparation.md`。",
    ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
