"""Unified lightweight demo entry for existing Embodied Infer backends."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
VENV = {
    "base": ROOT / ".venv/bin/python",
    "vla": ROOT / ".venv-vla/bin/python",
    "ort": ROOT / ".venv-ort-gpu/bin/python",
    "trt": ROOT / ".venv-trt/bin/python",
}
FILES = {
    "fp32_onnx": ROOT / "results/phase3/onnx/exported_models/vision_connector.onnx",
    "fp16_onnx": ROOT / "results/phase3/onnx/fp16/vision_connector_fp16_v5.onnx",
    "trt_engine": ROOT / "results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/engines/trt_fp32_from_fp32_onnx.engine",
    "input_npy": ROOT / "results/phase3/onnx/benchmark/input_pixel_values.npy",
    "input_bin": ROOT / "results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01/input_pixel_values.bin",
    "cpp_binary": ROOT / "cpp/build/trt_infer",
    "cpp_output": ROOT / "results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01/cpp_output.bin",
    "final_summary": ROOT / "results/final_summary/performance_summary.json",
}


def gpu_info() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,driver_version,compute_cap",
             "--format=csv,noheader,nounits"], text=True, timeout=10,
        ).strip().splitlines()
        return {"available": True, "gpus": out}
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def check_environment() -> dict[str, Any]:
    gpu = gpu_info()
    name = gpu["gpus"][0].split(",")[1].strip() if gpu["available"] and gpu["gpus"] else "unavailable"
    build_report = ROOT / "results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/engine_build_report.json"
    engine_gpu_compatible: bool | None = None
    if build_report.is_file():
        report = json.loads(build_report.read_text())
        engine_gpu_compatible = "Tesla V100" in name and report["fp16_flag"] is False
    status = {
        "gpu": gpu,
        "gpu_name": name,
        "virtualenvs": {key: path.is_file() for key, path in VENV.items()},
        "files": {key: path.is_file() for key, path in FILES.items()},
        "engine_build_gpu": "Tesla V100-SXM2-32GB" if build_report.is_file() else "unknown",
        "engine_gpu_compatible": engine_gpu_compatible,
        "backends": {
            "mujoco_simulation": VENV["base"].is_file(),
            "pytorch_vla": VENV["vla"].is_file() and FILES["fp32_onnx"].parent.is_dir(),
            "onnx_runtime_gpu": VENV["ort"].is_file() and gpu["available"] and FILES["fp32_onnx"].is_file(),
            "tensorrt_python": VENV["trt"].is_file() and gpu["available"] and FILES["trt_engine"].is_file() and bool(engine_gpu_compatible),
            "tensorrt_cpp": FILES["cpp_binary"].is_file() and FILES["input_bin"].is_file() and bool(engine_gpu_compatible),
        },
        "notes": [
            "Different backends use different virtual environments; do not assume one shared Python environment.",
            "TensorRT engines are architecture-specific; do not load the V100 engine on T4 or another GPU.",
            "Full closed-loop VLA results were measured on Tesla T4; TensorRT/C++ results were measured on Tesla V100.",
        ],
    }
    return status


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> int:
    print("$ " + shlex.join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT, env=env)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified lightweight demo entry")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="check GPU, files, venvs and runnable backends")
    sub.add_parser("pytorch", help="run MuJoCo Franka demo from phase 1")
    p_vla = sub.add_parser("pytorch-vla", help="run one LIBERO episode with PyTorch VLA")
    p_vla.add_argument("--task-id", type=int, default=8)
    p_vla.add_argument("--seed", type=int, default=1000)
    sub.add_parser("onnx-vision", help="run standalone ORT GPU visual-frontend benchmark")
    sub.add_parser("onnx-closed-loop", help="run ONNX FP32 closed-loop smoke")
    sub.add_parser("trt-python", help="run TensorRT Python FP32 benchmark")
    sub.add_parser("trt-cpp", help="run C++ TensorRT FP32 inference")
    sub.add_parser("results", help="print final summary JSON")
    args = parser.parse_args()

    status = check_environment()
    if args.command == "check":
        print(json.dumps(status, indent=2, ensure_ascii=False))
        return
    if args.command == "results":
        if not FILES["final_summary"].is_file():
            raise SystemExit("final summary missing; run scripts/generate_final_summary.py")
        print(FILES["final_summary"].read_text())
        return
    if args.command == "pytorch":
        if not status["backends"]["mujoco_simulation"]:
            raise SystemExit("base venv missing")
        raise SystemExit(run([str(VENV["base"]), "scripts/run_franka_demo.py",
                              "--config", str(ROOT / "configs/demo_franka.yaml")]))
    if args.command == "pytorch-vla":
        if not status["backends"]["pytorch_vla"]:
            raise SystemExit("PyTorch VLA environment or model missing")
        raise SystemExit(run([str(VENV["vla"]), "scripts/run_single_task.py",
                              "--config", str(ROOT / "configs/demo_vla.yaml"),
                              "--task-id", str(args.task_id), "--seed", str(args.seed)]))
    if args.command == "onnx-vision":
        if not status["backends"]["onnx_runtime_gpu"]:
            raise SystemExit("ONNX Runtime GPU backend unavailable")
        code = (
            "import numpy as np; "
            "from inference.onnx.backend import OnnxCudaBackend; "
            "x=np.ascontiguousarray(np.load('results/phase3/onnx/benchmark/input_pixel_values.npy')); "
            "b=OnnxCudaBackend('results/phase3/onnx/exported_models/vision_connector.onnx', "
            "input_shape=(1,3,512,512), output_shape=(1,64,960)).load(); "
            "y=np.asarray(b.infer(x)); "
            "print('shape=', y.shape, 'finite=', bool(np.isfinite(y).all())); b.close()"
        )
        raise SystemExit(run([str(VENV["ort"]), "-c", code]))
    if args.command == "onnx-closed-loop":
        if not status["backends"]["onnx_runtime_gpu"]:
            raise SystemExit("ONNX Runtime GPU backend unavailable")
        demo_root = ROOT / "results/final_summary/demo_runs/onnx_closed_loop"
        demo_root.mkdir(parents=True, exist_ok=True)
        raise SystemExit(run([str(VENV["ort"]), "scripts/run_day9_closed_loop.py",
                              "--mode", "onnx_fp32", "--scope", "smoke",
                              "--results-root", str(demo_root)]))
    if args.command == "trt-python":
        if not status["backends"]["tensorrt_python"]:
            raise SystemExit("TensorRT Python backend unavailable or GPU incompatible")
        code = (
            "import numpy as np, time, torch; "
            "from inference.tensorrt.runtime import TensorRTEngineRunner; "
            "x=np.ascontiguousarray(np.load('results/phase3/onnx/benchmark/input_pixel_values.npy')); "
            "r=TensorRTEngineRunner('results/phase4/tensorrt_optimization/Tesla_V100_SXM2_32GB_run01/engines/trt_fp32_from_fp32_onnx.engine'); "
            "y=r.infer(x); "
            "print('shape=', y.shape, 'finite=', bool(np.isfinite(y).all()))"
        )
        raise SystemExit(run([str(VENV["trt"]), "-c", code]))
    if args.command == "trt-cpp":
        if not status["backends"]["tensorrt_cpp"]:
            raise SystemExit("C++ backend unavailable or GPU incompatible")
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = (
            str(ROOT / ".venv-trt/lib/python3.11/site-packages/tensorrt_libs")
            + ":/usr/local/cuda/lib64:" + env.get("LD_LIBRARY_PATH", "")
        )
        demo_out = ROOT / "results/final_summary/demo_runs/cpp_output.bin"
        demo_out.parent.mkdir(parents=True, exist_ok=True)
        raise SystemExit(run([str(FILES["cpp_binary"]),
                              "--engine", str(FILES["trt_engine"]),
                              "--input", str(FILES["input_bin"]),
                              "--output", str(demo_out),
                              "--mode", "both", "--warmup", "10", "--iterations", "50"], env=env))
    raise SystemExit(f"unsupported command: {args.command}")


if __name__ == "__main__":
    main()
