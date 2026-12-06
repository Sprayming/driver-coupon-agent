"""基线对比与 CI 门禁。

基线是「上一版可接受的指标快照」。看板展示当前值相对基线的 Δ，
CI 用同一份数据判断是否回归。基线文件首次用 --update-baseline 生成。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .metrics import flatten

DEFAULT_BASELINE_PATH = Path(
    os.getenv("AGENT_EVAL_BASELINE", str(Path(__file__).resolve().parent / "baseline.json"))
)

# 这些指标越小越好；其余默认越大越好。
_LOWER_IS_BETTER = ("latency", "p95", "p99", "error_rate", "cost", "tokens")


def load(path: Path | str | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else DEFAULT_BASELINE_PATH
    if not target.exists():
        return {}
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def save(metrics_by_suite: dict[str, dict[str, Any]], path: Path | str | None = None) -> Path:
    target = Path(path) if path is not None else DEFAULT_BASELINE_PATH
    target.write_text(
        json.dumps(metrics_by_suite, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return target


def _direction(metric: str) -> str:
    lowered = metric.lower()
    return "lower" if any(token in lowered for token in _LOWER_IS_BETTER) else "higher"


def compare(
    suite: str, metrics: dict[str, Any], path: Path | str | None = None
) -> list[dict[str, Any]]:
    """返回当前运行与基线的逐指标对比。没有基线时 status=no_baseline。"""

    baseline = load(path).get(suite) or {}
    flat: dict[str, Any] = {}
    flatten("", metrics, flat)

    rows: list[dict[str, Any]] = []
    for metric in sorted(flat):
        current = flat[metric]
        base = baseline.get(metric)
        direction = _direction(metric)
        if base is None:
            rows.append(
                {
                    "metric": metric,
                    "current": current,
                    "baseline": None,
                    "delta": None,
                    "direction": direction,
                    "status": "no_baseline",
                }
            )
            continue
        delta = round(float(current) - float(base), 6)
        if abs(delta) < 1e-9:
            status = "stable"
        elif (delta > 0) == (direction == "higher"):
            status = "improved"
        else:
            status = "regressed"
        rows.append(
            {
                "metric": metric,
                "current": current,
                "baseline": base,
                "delta": delta,
                "direction": direction,
                "status": status,
            }
        )
    return rows


def check_gate(
    suite: str,
    metrics: dict[str, Any],
    *,
    path: Path | str | None = None,
    tolerance: float = 0.0,
) -> list[str]:
    """只对已有基线的指标判回归；返回问题列表。"""

    problems: list[str] = []
    for row in compare(suite, metrics, path):
        if row["status"] != "regressed" or row["baseline"] is None:
            continue
        if abs(row["delta"]) <= tolerance:
            continue
        problems.append(
            f"{suite} {row['metric']}: {row['current']} 差于基线 {row['baseline']}"
            f"（Δ {row['delta']:+,}）"
        )
    return problems
