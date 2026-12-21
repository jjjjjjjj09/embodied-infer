"""TensorRT Engine Inspector：保存可获得的结构、层名与精度信息。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import tensorrt as trt


def parse_json_or_raw(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        return {"raw": text}


def inspect(engine_path: Path) -> dict[str, Any]:
    if not engine_path.is_file():
        raise FileNotFoundError(engine_path)
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError(f"failed to deserialize {engine_path}")

    verbosity = str(engine.profiling_verbosity)
    inspector = engine.create_engine_inspector()
    engine_info_text = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    engine_info = parse_json_or_raw(engine_info_text)

    io: list[dict[str, Any]] = []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        io.append({
            "name": name,
            "mode": str(engine.get_tensor_mode(name)),
            "dtype": str(engine.get_tensor_dtype(name)),
            "shape": list(engine.get_tensor_shape(name)),
        })

    layers: list[dict[str, Any]] = []
    for i in range(engine.num_layers):
        try:
            text = inspector.get_layer_information(i, trt.LayerInformationFormat.JSON)
        except Exception as exc:
            text = f"INSPECT_ERROR: {type(exc).__name__}: {exc}"
        layers.append({
            "index": i,
            "information": parse_json_or_raw(text),
        })

    return {
        "engine_path": str(engine_path),
        "engine_size_bytes": engine_path.stat().st_size,
        "num_layers": engine.num_layers,
        "profiling_verbosity": verbosity,
        "io_tensors": io,
        "engine_information": engine_info,
        "layers": layers,
    }
