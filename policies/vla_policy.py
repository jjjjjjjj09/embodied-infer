"""统一 VLA 策略接口。

对闭环代码只暴露 act(observation) -> 单步动作；后端差异（PyTorch/ONNX/TensorRT）
由 inference.InferenceBackend 吸收，后续替换后端无需修改闭环逻辑。
"""
from __future__ import annotations

from typing import Any

import numpy as np

from inference.base import InferenceBackend


class VLAPolicy:
    def __init__(self, backend: InferenceBackend):
        self.backend = backend
        self._queue: list[np.ndarray] = []
        self.last_call_was_inference = False
        self.last_call_ms = 0.0

    def act(self, observation: dict[str, Any]) -> np.ndarray:
        import time

        t0 = time.perf_counter()
        self.last_call_was_inference = False
        if not self._queue:
            batch = self.backend.preprocess(observation)
            raw = self.backend.infer(batch)
            self._queue.extend(self.backend.postprocess(raw))
            self.last_call_was_inference = True
        self.last_call_ms = (time.perf_counter() - t0) * 1000.0
        if not self._queue:
            raise RuntimeError("策略未产生任何动作")
        return self._queue.pop(0)

    def reset(self) -> None:
        self._queue.clear()
        self.last_call_was_inference = False
        self.last_call_ms = 0.0
        self.backend.reset()

    @property
    def queued_actions(self) -> int:
        return len(self._queue)
