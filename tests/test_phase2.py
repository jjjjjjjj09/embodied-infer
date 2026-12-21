"""第二阶段轻量级 pytest 测试（不加载完整 VLA 模型）。"""
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.timing import TimingStats, percentile
from evaluation.metrics import summarize_benchmark
from policies.adapters import ActionAdapter, ObservationAdapter
from policies.vla_policy import VLAPolicy


class DummyPreprocessor:
    def __init__(self):
        self.last = None

    def __call__(self, batch):
        self.last = dict(batch)
        return self.last


class DummyPostprocessor:
    def __init__(self, value):
        self.value = value

    def __call__(self, action):
        return self.value


class DummyBackend:
    def __init__(self, actions):
        self.actions = list(actions)
        self.reset_calls = 0

    def preprocess(self, observation):
        return observation

    def infer(self, batch):
        return "raw"

    def postprocess(self, raw):
        return self.actions.pop(0)

    def reset(self):
        self.reset_calls += 1


def test_observation_adapter_rename_and_state_dim():
    pre = DummyPreprocessor()
    adapter = ObservationAdapter(
        pre,
        rename_map={"observation.images.image": "observation.images.camera1"},
        expected_state_dim=8,
    )
    batch = adapter({
        "observation.images.image": np.zeros((1, 3, 4, 4), dtype=np.float32),
        "observation.state": np.zeros((1, 8), dtype=np.float32),
        "task": "pick up bowl",
    })
    assert "observation.images.camera1" in batch
    assert "observation.images.image" not in batch
    assert batch["task"] == ["pick up bowl"]


def test_observation_adapter_rejects_bad_state_dim():
    adapter = ObservationAdapter(DummyPreprocessor(), expected_state_dim=8)
    with pytest.raises(ValueError):
        adapter({"observation.state": np.zeros((1, 6), dtype=np.float32)})


def test_action_adapter_chunk_split_and_clip():
    chunk = np.tile(np.array([[1.05, 0.0, 0.0, 0.0, 0.0, 0.0, -1.05]]), (12, 1))
    adapter = ActionAdapter(DummyPostprocessor(chunk), action_dim=7, n_action_steps=5)
    actions = adapter.process("raw")
    assert len(actions) == 12
    assert actions[0][0] == 1.0
    assert actions[0][-1] == -1.0
    adapter.reset()
    assert len(adapter) == 0


def test_action_adapter_rejects_bad_shape_and_nan():
    adapter = ActionAdapter(DummyPostprocessor(np.zeros((1, 6))), action_dim=7)
    with pytest.raises(ValueError):
        adapter.process("raw")
    adapter.postprocessor = DummyPostprocessor(np.full((1, 7), np.nan))
    with pytest.raises(ValueError):
        adapter.process("raw")


def test_vla_policy_uses_action_chunk_and_reset():
    backend = DummyBackend([[np.full(7, 0.1, dtype=np.float32) for _ in range(3)]])
    policy = VLAPolicy(backend)
    actions = [policy.act({}) for _ in range(3)]
    assert len(actions) == 3
    assert policy.queued_actions == 0
    policy.reset()
    assert backend.reset_calls == 1
    assert policy.queued_actions == 0


def test_timing_stats_percentiles():
    stats = TimingStats([1.0, 2.0, 3.0, 4.0])
    s = stats.summary()
    assert s["count"] == 4
    assert s["p50_ms"] == 2.5
    assert s["p95_ms"] == 4.0
    assert percentile([0.0, 10.0], 0.5) == 5.0


def test_benchmark_summary_metrics():
    episodes = [
        {"success": True, "steps": 80, "wall_time_s": 20.0, "failure_type": None},
        {"success": False, "steps": 280, "wall_time_s": 90.0,
         "failure_type": "max_steps_timeout"},
    ]
    s = summarize_benchmark(episodes)
    assert s["episodes"] == 2
    assert s["successes"] == 1
    assert s["success_rate"] == 0.5
    assert s["timeouts"] == 1


def test_gpu_unavailable_memory_stats(monkeypatch):
    torch = pytest.importorskip("torch")
    from inference.pytorch_backend import PyTorchBackend, PyTorchBackendConfig

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    backend = PyTorchBackend(PyTorchBackendConfig(model_path="unused"))
    assert backend.memory_stats() == {"available": False}


def test_inference_backend_interface_is_abstract():
    from inference.base import InferenceBackend

    with pytest.raises(TypeError):
        InferenceBackend()
