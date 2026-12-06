"""评测指标小工具：百分位、均值、安全除法。"""

from __future__ import annotations

import statistics
from typing import Any


def mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 2) if values else None


def percentile(values: list[float], ratio: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * ratio))))
    return round(ordered[index], 2)


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def latency_summary(values: list[float]) -> dict[str, float | None]:
    return {
        "avg_ms": mean(values),
        "p50_ms": percentile(values, 0.5),
        "p95_ms": percentile(values, 0.95),
        "max_ms": round(max(values), 2) if values else None,
    }


def flatten(prefix: str, value: Any, out: dict[str, Any]) -> None:
    """把嵌套 metrics 压平成 dotted key，例如 providers.hybrid.accuracy。"""

    if isinstance(value, dict):
        for key, child in value.items():
            flatten(f"{prefix}.{key}" if prefix else str(key), child, out)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        out[prefix] = value
