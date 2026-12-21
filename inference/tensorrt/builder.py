"""从已有 FP16 ONNX 构建 TensorRT Engine。"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

try:
    import tensorrt as trt
except ImportError as exc:  # pragma: no cover - depends on runtime environment
    raise RuntimeError(
        "TensorRT unavailable. Activate .venv-trt or install a compatible TensorRT package."
    ) from exc


ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_engine(
    onnx_path: Path,
    engine_path: Path,
    *,
    workspace_mib: int = 4096,
    fp16_allowed: bool = True,
    logger: trt.Logger | None = None,
) -> dict[str, Any]:
    """解析 ONNX 并构建固定 shape Engine。

    使用 FP16 flag 允许 TensorRT 选择合适 kernel，但不设置 strict FP16，
    不强制所有算子降精度，也不做 INT8/INT4。
    """
    onnx_path = Path(onnx_path)
    engine_path = Path(engine_path)
    if not onnx_path.is_file():
        raise FileNotFoundError(onnx_path)
    if engine_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing engine: {engine_path}")
    engine_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logger or trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    parser_errors: list[str] = []
    t0 = time.perf_counter()
    ok = parser.parse_from_file(str(onnx_path))
    parse_s = time.perf_counter() - t0
    for i in range(parser.num_errors):
        parser_errors.append(str(parser.get_error(i)))
    if not ok:
        raise RuntimeError(f"ONNX parse failed: {parser_errors}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mib * 1024 * 1024)
    if fp16_allowed:
        config.set_flag(trt.BuilderFlag.FP16)

    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    build_s = time.perf_counter() - t0
    if serialized is None:
        raise RuntimeError("TensorRT build_serialized_network returned None")
    if not bytes(serialized):
        raise RuntimeError("TensorRT engine serialization failed")
    engine_path.write_bytes(bytes(serialized))

    engine = trt.Runtime(logger).deserialize_cuda_engine(bytes(serialized))
    if engine is None:
        raise RuntimeError("failed to deserialize just-built engine for metadata")

    io: list[dict[str, Any]] = []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        io.append({
            "name": name,
            "mode": str(engine.get_tensor_mode(name)),
            "dtype": str(engine.get_tensor_dtype(name)),
            "shape": list(engine.get_tensor_shape(name)),
        })

    return {
        "onnx_path": str(onnx_path.relative_to(ROOT)),
        "onnx_sha256": sha256(onnx_path),
        "onnx_size_bytes": onnx_path.stat().st_size,
        "engine_path": str(engine_path.relative_to(ROOT)),
        "engine_size_bytes": engine_path.stat().st_size,
        "parse_time_s": round(parse_s, 4),
        "build_time_s": round(build_s, 4),
        "workspace_mib": workspace_mib,
        "fp16_flag": fp16_allowed,
        "strict_fp16": False,
        "int8": False,
        "network_definition": "EXPLICIT_BATCH",
        "parser_errors": parser_errors,
        "io_tensors": io,
    }
