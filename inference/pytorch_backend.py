"""PyTorch 推理后端（本阶段唯一实现的后端）。

使用 CUDA Event 测量 GPU 推理耗时，避免把异步提交耗时误认为实际推理耗时。
"""
from __future__ import annotations

import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from benchmark.timing import TimingStats, percentile
from inference.base import InferenceBackend
from inference.optimization import validate_optimization_config
from policies.adapters import ActionAdapter, ObservationAdapter


@dataclass
class PyTorchBackendConfig:
    model_path: str | Path
    task: str = "libero_spatial"
    task_ids: tuple[int, ...] = (8,)
    image_size: int = 256
    device: str = "cuda"
    n_action_steps: int = 50
    action_dim: int = 7
    action_low: float = -1.0
    action_high: float = 1.0
    rename_map: dict[str, str] = field(default_factory=dict)
    seed: int = 1000
    precision: str = "fp32"
    num_denoising_steps: int = 10
    benchmark_iterations: int = 50
    warmup_iterations: int = 5

    def __post_init__(self) -> None:
        validate_optimization_config(self.precision, self.num_denoising_steps)
        if self.benchmark_iterations <= 0 or self.warmup_iterations < 0:
            raise ValueError("benchmark_iterations 必须为正，warmup_iterations 不能为负")


class PyTorchBackend(InferenceBackend):
    def __init__(self, config: PyTorchBackendConfig):
        self.config = config
        self.autocast_dtype = torch.float16 if config.precision == "fp16" else None
        self.policy = None
        self.preprocessor = None
        self.postprocessor = None
        self.observation_adapter: ObservationAdapter | None = None
        self.action_adapter: ActionAdapter | None = None
        self.load_time_s = 0.0
        self.first_infer_ms = 0.0
        self.infer_stats = TimingStats()
        self.preprocess_stats = TimingStats()
        self.postprocess_stats = TimingStats()
        self.actions_per_infer: list[int] = []
        self.cuda_events: list[tuple[Any, Any]] = []
        self.infer_wall_stats = TimingStats()
        self.first_infer_wall_ms = 0.0
        self.dtype_probe: dict[str, str] = {}

    def load_model(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.envs.factory import make_env_config
        from lerobot.policies.factory import make_policy, make_pre_post_processors
        from lerobot.utils.random_utils import set_seed

        set_seed(self.config.seed)
        model_path = str(self.config.model_path)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        cfg = PreTrainedConfig.from_pretrained(model_path, **{"device": self.config.device})
        cfg.pretrained_path = model_path
        for key, value in (overrides or {}).items():
            if not hasattr(cfg, key):
                raise ValueError(f"模型配置不支持覆盖字段: {key}")
            setattr(cfg, key, value)
        cfg.num_steps = self.config.num_denoising_steps
        cfg.use_amp = self.config.precision == "fp16"
        env_cfg = make_env_config(
            "libero",
            task=self.config.task,
            task_ids=list(self.config.task_ids),
            observation_height=self.config.image_size,
            observation_width=self.config.image_size,
        )
        self.policy = make_policy(
            cfg=cfg, env_cfg=env_cfg, rename_map=self.config.rename_map or None
        )
        preprocessor_overrides = {
            "device_processor": {"device": self.config.device},
            "rename_observations_processor": {"rename_map": self.config.rename_map},
        }
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=cfg, pretrained_path=model_path,
            preprocessor_overrides=preprocessor_overrides,
        )
        self.observation_adapter = ObservationAdapter(
            self.preprocessor,
            rename_map=self.config.rename_map,
            expected_state_dim=8,
        )
        self.action_adapter = ActionAdapter(
            self.postprocessor,
            action_dim=self.config.action_dim,
            n_action_steps=self.config.n_action_steps,
            action_low=self.config.action_low,
            action_high=self.config.action_high,
        )
        self.load_time_s = time.perf_counter() - t0
        self.policy.reset()
        return {"load_time_s": round(self.load_time_s, 3), "model_path": model_path,
                "policy_type": cfg.type, "device": cfg.device,
                "precision": self.config.precision,
                "autocast_enabled": self.config.precision == "fp16",
                "n_action_steps": getattr(cfg, "n_action_steps", None),
                "num_steps": getattr(cfg, "num_steps", None),
                "denoising_steps_effective": getattr(cfg, "num_steps", None),
                "use_amp": getattr(cfg, "use_amp", None)}

    def warmup(self, observation: dict[str, Any]) -> dict[str, Any]:
        batch = self.preprocess(observation)
        raw = self.infer(batch, record=True)
        actions = self.postprocess(raw)
        self.action_adapter.reset()
        self.first_infer_ms = round(self.infer_stats.samples_ms[0] if self.infer_stats.samples_ms
                                    else 0.0, 3)
        self.first_infer_wall_ms = round(
            self.infer_wall_stats.samples_ms[0] if self.infer_wall_stats.samples_ms else 0.0, 3
        )
        return {"first_infer_ms": self.first_infer_ms,
                "first_infer_wall_ms": self.first_infer_wall_ms,
                "warmup_actions": len(actions)}

    def preprocess(self, observation: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        batch = self.observation_adapter(observation)
        self.preprocess_stats.add((time.perf_counter() - t0) * 1000.0)
        return batch

    def infer(self, batch: dict[str, Any], record: bool = True, noise: Any = None) -> Any:
        wall_start = time.perf_counter()
        use_cuda = self.config.device.startswith("cuda") and torch.cuda.is_available()
        start = end = None
        if use_cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=self.autocast_dtype)
            if use_cuda and self.autocast_dtype is not None else nullcontext()
        )
        with torch.inference_mode(), autocast_ctx:
            raw = self.policy.predict_action_chunk(batch, noise=noise)
        if start is not None and end is not None:
            end.record()
            torch.cuda.synchronize()
            ms = start.elapsed_time(end)
        else:
            ms = 0.0
        if record:
            self.infer_stats.add(ms)
            self.infer_wall_stats.add((time.perf_counter() - wall_start) * 1000.0)
        return raw

    def probe_runtime_dtypes(self, observation: dict[str, Any], noise: Any = None) -> dict[str, Any]:
        """通过 forward hook 记录关键模块实际输出 dtype，验证 autocast 是否生效。"""
        if self.policy is None:
            raise RuntimeError("模型尚未加载")
        batch = self.observation_adapter(dict(observation))
        result: dict[str, Any] = {
            "precision_config": self.config.precision,
            "autocast_enabled": self.config.precision == "fp16",
            "input_dtypes": {},
            "module_output_dtypes": {},
        }
        for k, v in batch.items():
            if hasattr(v, "dtype"):
                result["input_dtypes"][k] = str(v.dtype).replace("torch.", "")

        handles = []
        targets = {
            "state_proj": getattr(self.policy.model, "state_proj", None),
            "vlm_with_expert": getattr(self.policy.model, "vlm_with_expert", None),
            "action_out_proj": getattr(self.policy.model, "action_out_proj", None),
        }

        def first_tensor(obj: Any) -> Any:
            if hasattr(obj, "dtype") and not isinstance(obj, type):
                return obj
            if isinstance(obj, (tuple, list)):
                for item in obj:
                    t = first_tensor(item)
                    if t is not None:
                        return t
            for attr in ("logits", "last_hidden_state", "hidden_states", "to_tuple"):
                if hasattr(obj, attr):
                    candidate = getattr(obj, attr)
                    if callable(candidate):
                        try:
                            candidate = candidate()
                        except Exception:
                            continue
                    t = first_tensor(candidate)
                    if t is not None:
                        return t
            return None

        def make_hook(name: str):
            def hook(_module, _inputs, output):
                t = first_tensor(output)
                if t is not None:
                    result["module_output_dtypes"][name] = str(t.dtype).replace("torch.", "")
            return hook

        for name, module in targets.items():
            if module is not None:
                handles.append(module.register_forward_hook(make_hook(name)))
        try:
            self.infer(batch, record=False, noise=noise)
        finally:
            for handle in handles:
                handle.remove()
        self.dtype_probe = result
        return result

    def postprocess(self, raw_action: Any) -> list:
        t0 = time.perf_counter()
        actions = self.action_adapter.process(raw_action)
        # 严格按模型评测配置只执行前 n_action_steps 个动作，其余 chunk 丢弃。
        executed = actions[: self.config.n_action_steps]
        self.postprocess_stats.add((time.perf_counter() - t0) * 1000.0)
        self.actions_per_infer.append(len(executed))
        return executed

    def reset(self) -> None:
        if self.policy is not None:
            self.policy.reset()
        if self.action_adapter is not None:
            self.action_adapter.reset()

    def reset_stats(self) -> None:
        """清空统计，便于逐 episode 或逐实验独立统计。"""
        self.infer_stats = TimingStats()
        self.infer_wall_stats = TimingStats()
        self.preprocess_stats = TimingStats()
        self.postprocess_stats = TimingStats()
        self.actions_per_infer.clear()
        self.first_infer_ms = 0.0
        self.first_infer_wall_ms = 0.0

    def get_stats(self) -> dict[str, Any]:
        inf = self.infer_stats.summary()
        return {
            "load_time_s": round(self.load_time_s, 3),
            "first_infer_ms": self.first_infer_ms,
            "first_infer_wall_ms": self.first_infer_wall_ms,
            "inference": inf,
            "inference_wall": self.infer_wall_stats.summary(),
            "precision_config": self.config.precision,
            "autocast_enabled": self.config.precision == "fp16",
            "autocast_dtype": str(self.autocast_dtype) if self.autocast_dtype else None,
            "denoising_steps": self.config.num_denoising_steps,
            "runtime_dtype_probe": self.dtype_probe,
            "preprocess": self.preprocess_stats.summary(),
            "postprocess": self.postprocess_stats.summary(),
            "actions_per_infer": {
                "count": len(self.actions_per_infer),
                "mean": round(sum(self.actions_per_infer) / len(self.actions_per_infer), 2)
                if self.actions_per_infer else 0,
                "min": min(self.actions_per_infer) if self.actions_per_infer else 0,
                "max": max(self.actions_per_infer) if self.actions_per_infer else 0,
            },
            "gpu_memory": self.memory_stats(),
        }

    def memory_stats(self) -> dict[str, Any]:
        if not torch.cuda.is_available():
            return {"available": False}
        return {
            "available": True,
            "device": torch.cuda.get_device_name(0),
            "allocated_gib": round(torch.cuda.memory_allocated() / 1024**3, 3),
            "reserved_gib": round(torch.cuda.memory_reserved() / 1024**3, 3),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 3),
        }
