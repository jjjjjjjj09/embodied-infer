"""Phase4 Day3 C++ TensorRT 部署辅助测试。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.summarize_cpp_deployment import compare


ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/phase4/cpp_deployment/Tesla_V100_SXM2_32GB_run01"


def load_json(name: str) -> dict:
    path = R / name
    if not path.is_file():
        pytest.skip(f"{name} not generated")
    return json.loads(path.read_text())


def test_environment_and_sdk_check():
    env = load_json("environment_snapshot.json")
    sdk = load_json("sdk_check.json")
    assert "Tesla V100-SXM2-32GB" in env["gpu_query"]
    assert sdk["branch"] == "release/10.4"
    assert sdk["header_version"]["major"] == 10
    assert sdk["runtime_version_int"] == 100400
    assert sdk["compatibility_evidence"]


def test_build_report():
    report = load_json("build_report.json")
    assert report["result"] == "success"
    assert report["standard"] == "C++17"
    assert "trt_infer" in report["targets"]


def test_binary_input_shapes():
    metadata = load_json("input_metadata.json")
    assert metadata["shape"] == [1, 3, 512, 512]
    assert metadata["dtype"] == "float32"
    assert metadata["byte_size"] == 1 * 3 * 512 * 512 * 4
    assert (R / "input_pixel_values.bin").stat().st_size == metadata["byte_size"]


def test_numerical_validation():
    if not (R / "python_reference.npy").is_file() or not (R / "cpp_output.bin").is_file():
        pytest.skip("C++ outputs not generated")
    ref = np.load(R / "python_reference.npy")
    out = np.fromfile(R / "cpp_output.bin", dtype=np.float32).reshape(1, 64, 960)
    result = compare(ref, out)
    assert result["passed"] is True
    assert result["has_nan"] is False
    assert result["has_inf"] is False


def test_numerical_threshold_rejects_large_error():
    ref = np.ones((1, 64, 960), dtype=np.float32)
    out = ref + 2.0
    assert compare(ref, out)["passed"] is False


def test_benchmark_summary_and_comparison():
    summary = load_json("benchmark_summary.json")
    rows = list(__import__("csv").DictReader((R / "comparison.csv").open()))
    assert summary["same_engine"] is True
    assert summary["same_input"] is True
    assert summary["warmup_runs"] == 10
    assert summary["measured_runs"] == 50
    assert len(rows) == 2
    assert {row["scope"] for row in rows} == {"e2e_cpu_to_cpu", "device_resident"}
    assert summary["numerical_validation"]["passed"] is True


def test_plots_exist():
    for name in ["01_latency_python_vs_cpp.png", "02_percentiles_python_vs_cpp.png"]:
        assert (R / "plots" / name).stat().st_size > 0
