"""将 Day 7 FP32 ONNX 视觉前端转换为内部 FP16 模型。

约束：
- 外部输入/输出保持 FP32；
- 内部权重、浮点 Constant 和原有 Cast-to-FP32 转为 FP16；
- 不重新训练、不随机初始化、不修改原始模型；
- 使用 onnx 包直接做图级转换，不依赖额外转换器。
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import AttributeProto, TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SRC = ROOT / "results/phase3/onnx/exported_models/vision_connector.onnx"
DEFAULT_DST = ROOT / "results/phase3/onnx/fp16/vision_connector_fp16.onnx"


def dtype_name(value: int) -> str:
    return TensorProto.DataType.Name(value)


def convert_float_initializers(model: onnx.ModelProto) -> int:
    converted = 0
    for tensor in model.graph.initializer:
        if tensor.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(tensor).astype(np.float16)
        replacement = numpy_helper.from_array(arr, name=tensor.name)
        tensor.CopyFrom(replacement)
        converted += 1
    return converted


def range_input_names(model: onnx.ModelProto) -> set[str]:
    """反向遍历位置编号控制链，返回必须保持 FP32 的张量名。

    ORT CUDA EP 的 Range 不接受 FP16；ScatterND 及其位置编号计算链
    也必须与 Range 保持一致。从 Range/ScatterND 输入开始，只沿控制类
    算子反向传播，遇到 Conv/MatMul/LayerNorm 等主干算子即停止，避免把
    主干计算错误地保留为 FP32。
    """
    control_ops = {
        "Cast", "Constant", "Concat", "ConstantOfShape", "Div", "Equal",
        "Expand", "Gather", "Less", "Mul", "NonZero", "Not", "Range",
        "ReduceSum", "ScatterND", "Shape", "Slice", "Squeeze", "Split",
        "Sub", "Unsqueeze", "Where",
    }
    producers = {output: node for node in model.graph.node for output in node.output}
    protected: set[str] = set()
    queue: list[str] = []
    for node in model.graph.node:
        if node.op_type in {"Range", "ScatterND"}:
            for name in node.input:
                if name and name not in protected:
                    protected.add(name)
                    queue.append(name)

    while queue:
        name = queue.pop()
        producer = producers.get(name)
        if producer is None or producer.op_type not in control_ops:
            continue
        for upstream in producer.input:
            if upstream and upstream not in protected:
                protected.add(upstream)
                queue.append(upstream)

    # Range 下游到 position_ids 的分支也必须保持 FP32。
    downstream_control = (
        "/vision_model/embeddings/Cast_4_output_0",
        "/vision_model/embeddings/Cast_5_output_0",
        "/vision_model/embeddings/Cast_8_output_0",
        "/vision_model/embeddings/Constant_4_output_0",
        "/vision_model/embeddings/Constant_11_output_0",
        "/vision_model/embeddings/Constant_12_output_0",
        "/vision_model/embeddings/Constant_14_output_0",
        "/vision_model/embeddings/Constant_18_output_0",
    )
    protected.update(downstream_control)
    return protected


def convert_float_tensor_attributes(model: onnx.ModelProto, protected_outputs: set[str]) -> int:
    converted = 0
    for node in model.graph.node:
        if any(output in protected_outputs for output in node.output):
            continue
        for attr in node.attribute:
            tensors: list[TensorProto] = []
            if attr.type == AttributeProto.TENSOR:
                tensors = [attr.t]
            elif attr.type == AttributeProto.TENSORS:
                tensors = list(attr.tensors)
            for tensor in tensors:
                if tensor.data_type != TensorProto.FLOAT:
                    continue
                arr = numpy_helper.to_array(tensor).astype(np.float16)
                replacement = numpy_helper.from_array(arr, name=tensor.name)
                tensor.CopyFrom(replacement)
                converted += 1
    return converted


def convert_cast_to_fp16(model: onnx.ModelProto, protected_outputs: set[str]) -> int:
    converted = 0
    for node in model.graph.node:
        if node.op_type != "Cast":
            continue
        if any(output in protected_outputs for output in node.output):
            continue
        for attr in node.attribute:
            if attr.name == "to" and attr.i == TensorProto.FLOAT:
                attr.i = TensorProto.FLOAT16
                converted += 1
    return converted


def insert_boundary_casts(model: onnx.ModelProto) -> dict[str, Any]:
    graph = model.graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError("This converter expects exactly one input and one output")

    input_name = graph.input[0].name
    output_name = graph.output[0].name
    if graph.input[0].type.tensor_type.elem_type != TensorProto.FLOAT:
        raise ValueError("External input is not FP32")
    if graph.output[0].type.tensor_type.elem_type != TensorProto.FLOAT:
        raise ValueError("External output is not FP32")

    internal_input = f"{input_name}_fp16_internal"
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name == input_name:
                node.input[i] = internal_input
    graph.node.insert(0, helper.make_node(
        "Cast",
        inputs=[input_name],
        outputs=[internal_input],
        name="day8_input_cast_fp32_to_fp16",
        to=TensorProto.FLOAT16,
    ))

    producer = None
    for node in graph.node:
        if output_name in node.output:
            producer = node
            break
    if producer is None:
        raise RuntimeError(f"Cannot find producer of graph output {output_name}")
    for i, name in enumerate(producer.output):
        if name == output_name:
            producer.output[i] = f"{output_name}_fp16_internal"
            internal_output = producer.output[i]
            break
    else:
        raise RuntimeError("Graph output replacement failed")

    graph.node.append(helper.make_node(
        "Cast",
        inputs=[internal_output],
        outputs=[output_name],
        name="day8_output_cast_fp16_to_fp32",
        to=TensorProto.FLOAT,
    ))
    return {
        "external_input": input_name,
        "internal_input": internal_input,
        "internal_output": internal_output,
        "external_output": output_name,
        "output_producer": producer.name,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(DEFAULT_SRC))
    parser.add_argument("--output", default=str(DEFAULT_DST))
    args = parser.parse_args()

    src = Path(args.source)
    dst = Path(args.output)
    if not src.is_file():
        raise FileNotFoundError(src)
    if dst.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    model = onnx.load(str(src))
    onnx.checker.check_model(model)

    before_size = src.stat().st_size
    before_ops = collections.Counter(node.op_type for node in model.graph.node)
    before_cast_to = collections.Counter(
        dtype_name(attr.i)
        for node in model.graph.node if node.op_type == "Cast"
        for attr in node.attribute if attr.name == "to"
    )

    protected = range_input_names(model)
    initializers = convert_float_initializers(model)
    tensor_attrs = convert_float_tensor_attributes(model, protected)
    cast_attrs = convert_cast_to_fp16(model, protected)
    boundary = insert_boundary_casts(model)

    onnx.checker.check_model(model)
    try:
        model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    except Exception as exc:
        print(f"shape inference skipped: {type(exc).__name__}: {exc}")
    onnx.checker.check_model(model)
    onnx.save_model(model, str(dst))

    after_size = dst.stat().st_size
    after_ops = collections.Counter(node.op_type for node in model.graph.node)
    after_cast_to = collections.Counter(
        dtype_name(attr.i)
        for node in model.graph.node if node.op_type == "Cast"
        for attr in node.attribute if attr.name == "to"
    )
    report = {
        "source": str(src.relative_to(ROOT)),
        "output": str(dst.relative_to(ROOT)),
        "source_size_bytes": before_size,
        "output_size_bytes": after_size,
        "source_size_mib": round(before_size / 1024**2, 2),
        "output_size_mib": round(after_size / 1024**2, 2),
        "size_ratio": round(after_size / before_size, 4),
        "converted_float_initializers": initializers,
        "converted_float_tensor_attributes": tensor_attrs,
        "converted_cast_to_fp16": cast_attrs,
        "range_inputs_kept_fp32": sorted(protected),
        "boundary": boundary,
        "opset": [[x.domain, x.version] for x in model.opset_import],
        "node_count_before": dict(before_ops),
        "node_count_after": dict(after_ops),
        "cast_to_before": dict(before_cast_to),
        "cast_to_after": dict(after_cast_to),
        "external_input_type": dtype_name(model.graph.input[0].type.tensor_type.elem_type),
        "external_output_type": dtype_name(model.graph.output[0].type.tensor_type.elem_type),
        "onnx_checker_passed": True,
        "original_model_modified": False,
    }
    report_path = dst.with_suffix(".conversion_report.json")
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
