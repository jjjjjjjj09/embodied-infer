"""统一推理后端接口，预留 PyTorch / ONNX Runtime / TensorRT 替换能力。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class InferenceBackend(ABC):
    """模型推理后端抽象。

    生命周期：load_model() -> warmup() -> [preprocess -> infer -> postprocess]* -> reset()
    后续 ONNX Runtime / TensorRT 后端只需实现同一接口，闭环代码无需改动。
    """

    @abstractmethod
    def load_model(self) -> dict[str, Any]:
        """加载模型与预处理器，返回加载统计。"""

    @abstractmethod
    def warmup(self, observation: dict[str, Any]) -> dict[str, Any]:
        """模型预热，返回首次推理延迟等统计。"""

    @abstractmethod
    def preprocess(self, observation: dict[str, Any]) -> dict[str, Any]:
        """把环境观测转换为模型输入 batch。"""

    @abstractmethod
    def infer(self, batch: dict[str, Any]) -> Any:
        """执行模型推理，返回原始模型输出。"""

    @abstractmethod
    def postprocess(self, raw_action: Any) -> list:
        """反归一化、校验并拆分动作块。"""

    @abstractmethod
    def reset(self) -> None:
        """重置模型内部状态与动作队列。"""

    @abstractmethod
    def get_stats(self) -> dict[str, Any]:
        """返回推理耗时与显存统计。"""
