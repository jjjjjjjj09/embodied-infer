"""导出并验证 SmolVLA vision_model + connector。

只导出固定 batch=1、512x512 输入的 FP32 wrapper；原始模型不修改。
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference.onnx.wrapper import VisionConnectorOnnxWrapper


def environment_snapshot() -> dict[str, Any]:
    snap: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        snap.update({
            "gpu": torch.cuda.get_device_name(0),
            "gpu_capability": list(torch.cuda.get_device_capability(0)),
        })
    for name in ("onnx", "onnxruntime"):
        try:
            module = __import__(name)
            snap[name] = getattr(module, "__version__", "unknown")
        except Exception as exc:
            snap[name] = f"unavailable: {type(exc).__name__}: {exc}"
    try:
        import onnxruntime as ort
        snap["onnxruntime_providers"] = ort.get_available_providers()
        snap["cuda_execution_provider"] = "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        snap["onnxruntime_providers"] = []
        snap["cuda_execution_provider"] = False
    return snap


def load_policy_for_input(config_path: Path):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.factory import make_env_config
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    cfg = yaml.safe_load(config_path.read_text())
    model = cfg["model"]
    model_path = ROOT / model["path"]
    rename = model.get("camera_rename", {})
    policy_cfg = PreTrainedConfig.from_pretrained(str(model_path), **{"device": "cuda"})
    policy_cfg.pretrained_path = str(model_path)
    policy_cfg.num_steps = int(model.get("num_denoising_steps", 10))
    policy_cfg.use_amp = False
    env_cfg = make_env_config(
        "libero",
        task=cfg["env"]["suite"],
        task_ids=[int(cfg["env"]["task_id"])],
        observation_height=int(cfg["env"]["image_size"]),
        observation_width=int(cfg["env"]["image_size"]),
    )
    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg, rename_map=rename)
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=str(model_path),
        preprocessor_overrides={
            "device_processor": {"device": "cuda"},
            "rename_observations_processor": {"rename_map": rename},
        },
    )

    ref_path = ROOT / "results/phase3/pytorch_optimization/Tesla_T4_inference/reference_observation.pt"
    observation = torch.load(ref_path, map_location="cpu", weights_only=False)
    batch = preprocessor(dict(observation))
    images, _ = policy.prepare_images(batch)
    pixel_values = images[0].detach().cpu().float().contiguous()
    return policy, pixel_values, str(model_path)


def to_numpy(t: torch.Tensor) -> np.ndarray:
    # NumPy 不支持 BF16；比较用数组统一提升到 FP32。
    if t.dtype in (torch.bfloat16, torch.float16):
        t = t.float()
    return t.detach().cpu().numpy()


def compare(name: str, a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {
        "name": name,
        "a_shape": list(a.shape),
        "b_shape": list(b.shape),
        "shape_match": a.shape == b.shape,
        "max_abs_error": float(diff.max()) if diff.size else 0.0,
        "mean_abs_error": float(diff.mean()) if diff.size else 0.0,
        "a_has_nan": bool(np.isnan(a).any()),
        "a_has_inf": bool(np.isinf(a).any()),
        "b_has_nan": bool(np.isnan(b).any()),
        "b_has_inf": bool(np.isinf(b).any()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/phase3_recommended.yaml"))
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    import onnx
    import onnxruntime as ort

    results = ROOT / "results/phase3/onnx"
    models_dir = results / "exported_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    snap = environment_snapshot()
    (results / "environment_snapshot.json").write_text(json.dumps(snap, indent=2))

    print("Loading policy and real reference observation...", flush=True)
    policy, pixel_values, model_path = load_policy_for_input(Path(args.config))
    expected_shape = (1, 3, 512, 512)
    if tuple(pixel_values.shape) != expected_shape:
        raise ValueError(f"真实输入形状应为 {expected_shape}，实际 {tuple(pixel_values.shape)}")

    # 原始 BF16 PyTorch 模块输出（GPU，真实运行精度）。
    vlm = policy.model.vlm_with_expert.get_vlm_model()
    with torch.inference_mode():
        orig_out = vlm.vision_model(
            pixel_values=pixel_values.to(device="cuda", dtype=torch.bfloat16),
            patch_attention_mask=None,
        ).last_hidden_state
        orig_out = vlm.connector(orig_out)
    orig_np = to_numpy(orig_out)

    # 不修改原模型：深拷贝为 FP32 CPU wrapper。
    wrapper = VisionConnectorOnnxWrapper.from_policy(policy, device="cpu", dtype=torch.float32)
    with torch.inference_mode():
        fp32_out = wrapper(pixel_values)
    fp32_np = to_numpy(fp32_out)

    conversions = [compare("bf16_original_vs_fp32_copy", orig_np, fp32_np)]

    onnx_path = models_dir / "vision_connector.onnx"
    print("Exporting ONNX...", flush=True)
    t0 = time.perf_counter()
    torch.onnx.export(
        wrapper,
        (pixel_values,),
        str(onnx_path),
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["pixel_values"],
        output_names=["visual_tokens"],
        dynamic_axes=None,
        dynamo=False,
        external_data=False,
    )
    export_s = time.perf_counter() - t0

    print("Checking ONNX...", flush=True)
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    checked = True

    print("Running ONNX Runtime CPU...", flush=True)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(["visual_tokens"], {"pixel_values": pixel_values.numpy()})[0]
    ort_np = np.asarray(ort_out)

    comparisons = conversions + [
        compare("fp32_pytorch_vs_ort_cpu", fp32_np, ort_np),
        compare("bf16_original_vs_ort_cpu", orig_np, ort_np),
    ]

    export_report = {
        "model_path": model_path,
        "exported_onnx": str(onnx_path.relative_to(ROOT)),
        "opset": args.opset,
        "export_time_s": round(export_s, 3),
        "onnx_checker_passed": checked,
        "onnx_file_size_mb": round(onnx_path.stat().st_size / 1024**2, 2),
        "input": {
            "name": "pixel_values",
            "shape": list(tuple(pixel_values.shape)),
            "dtype": str(pixel_values.dtype),
            "source": "results/phase3/pytorch_optimization/Tesla_T4_inference/reference_observation.pt",
            "preprocessing": "LeRobot preprocessor + SmolVLAPolicy.prepare_images (resize 512, normalize [-1,1])",
        },
        "output": {
            "name": "visual_tokens",
            "shape": list(orig_np.shape),
            "original_dtype": str(orig_out.dtype),
            "wrapper_dtype": str(fp32_out.dtype),
            "ort_dtype": str(ort_np.dtype),
        },
        "original_vision_dtype": str(next(vlm.vision_model.parameters()).dtype),
        "export_precision": "float32 copy of BF16 weights",
        "original_model_modified": False,
        "onnx_runtime_providers": snap["onnxruntime_providers"],
        "onnx_runtime_used": "CPUExecutionProvider",
    }
    (results / "export_report.json").write_text(json.dumps(export_report, indent=2))
    (results / "numerical_validation.json").write_text(json.dumps({
        "comparisons": comparisons,
        "onnx_checker_passed": checked,
        "note": "CPU 结果仅用于数值验证，不代表 GPU 加速。",
    }, indent=2))

    print(json.dumps(export_report, indent=2))
    print(json.dumps({"comparisons": comparisons}, indent=2))

    del policy, wrapper, onnx_model, session
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
