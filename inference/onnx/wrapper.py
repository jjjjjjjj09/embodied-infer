"""SmolVLA 视觉前端 ONNX wrapper。

把 `vision_model` 与 `connector` 组合为独立 nn.Module：
    pixel_values (B,3,512,512) -> visual tokens (B,64,960)

原始模型权重不会被修改。导出时通过 `from_policy()` 深拷贝模块并转换为 FP32。
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch
from torch import nn


class LongIndexEmbedding(nn.Module):
    """给 nn.Embedding 增加 long 索引转换，修正 ONNX Gather 类型要求。"""

    def __init__(self, embedding: nn.Module):
        super().__init__()
        self.embedding = embedding

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        return self.embedding(indices.long())


class VisionConnectorOnnxWrapper(nn.Module):
    """仅包含视觉编码器和 connector 的纯 Tensor 接口。"""

    def __init__(self, vision_model: nn.Module, connector: nn.Module):
        super().__init__()
        self.vision_model = vision_model
        self.connector = connector

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # 与 SmolVLMWithExpertModel.embed_image() 一致：
        # patch_attention_mask=None，由 vision_model 内部根据图像尺寸生成。
        output = self.vision_model(
            pixel_values=pixel_values,
            patch_attention_mask=None,
        )
        hidden = output.last_hidden_state if hasattr(output, "last_hidden_state") else output[0]
        return self.connector(hidden)

    @classmethod
    def from_policy(cls, policy: Any, device: str = "cpu", dtype: torch.dtype = torch.float32):
        """从 SmolVLAPolicy 创建一个独立的 FP32 副本，不修改原 policy。"""
        model = policy.model
        vlm = model.vlm_with_expert.get_vlm_model()
        vision_model = deepcopy(vlm.vision_model)
        connector = deepcopy(vlm.connector)
        # 原始实现生成 float position_ids；ONNX Gather 需要整数索引。
        # 仅在副本上包装 embedding，不改原模型。
        embeddings = getattr(vision_model, "embeddings", None)
        if embeddings is not None and hasattr(embeddings, "position_embedding"):
            embeddings.position_embedding = LongIndexEmbedding(embeddings.position_embedding)
        # 固定为 eager attention，降低 SDPA/flash symbolic 导出风险。
        for module in (vision_model, connector):
            config = getattr(module, "config", None)
            if config is not None and hasattr(config, "_attn_implementation"):
                config._attn_implementation = "eager"
        wrapper = cls(vision_model, connector)
        wrapper.eval()
        wrapper.to(device=device, dtype=dtype)
        return wrapper
