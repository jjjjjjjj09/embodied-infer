"""性能计时统计工具。"""
from __future__ import annotations

from dataclasses import dataclass, field
import statistics


@dataclass
class TimingStats:
    """保存毫秒级耗时样本并给出汇总指标。"""

    samples_ms: list[float] = field(default_factory=list)

    def add(self, ms: float) -> None:
        self.samples_ms.append(float(ms))

    def summary(self) -> dict[str, float]:
        s = sorted(self.samples_ms)
        if not s:
            return {"count": 0}
        mean = statistics.fmean(s)
        return {
            "count": len(s),
            "mean_ms": round(mean, 4),
            "p50_ms": round(statistics.median(s), 4),
            "p95_ms": round(s[min(len(s) - 1, int(0.95 * len(s)))], 4),
            "p99_ms": round(s[min(len(s) - 1, int(0.99 * len(s)))], 4),
            "max_ms": round(max(s), 4),
            "hz": round(1000.0 / mean, 2) if mean > 0 else 0.0,
        }


def percentile(values: list[float], q: float) -> float:
    """线性插值分位数（q 为 0~1）。"""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))
