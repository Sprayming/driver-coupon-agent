"""跨项目 token 成本估算。

driver 有真实 CostSummary；其余项目只采集到 token，需要统一换算成金额。
价格通过环境变量配置（单位：元 / 1K tokens），默认值只用于量级对比，
报告会标注 cost_source=estimated，不冒充供应商账单。

- EVAL_INPUT_PRICE_PER_1K   默认 0.002 元 / 1K 输入 token
- EVAL_OUTPUT_PRICE_PER_1K  默认 0.008 元 / 1K 输出 token
"""

from __future__ import annotations

import os

DEFAULT_INPUT_PRICE_PER_1K = 0.002
DEFAULT_OUTPUT_PRICE_PER_1K = 0.008


def _rate(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw in (None, ""):
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value >= 0 else default


def estimate_cost_cny(prompt_tokens: int = 0, completion_tokens: int = 0,
                      total_tokens: int | None = None) -> float:
    """按分项 token 估算成本；只有总量时按输入价保守估算。"""
    prompt = max(0, int(prompt_tokens or 0))
    completion = max(0, int(completion_tokens or 0))
    total = max(0, int(total_tokens if total_tokens is not None else prompt + completion))

    if prompt or completion:
        cost = (
            prompt / 1000 * _rate("EVAL_INPUT_PRICE_PER_1K", DEFAULT_INPUT_PRICE_PER_1K)
            + completion / 1000 * _rate("EVAL_OUTPUT_PRICE_PER_1K", DEFAULT_OUTPUT_PRICE_PER_1K)
        )
        return round(cost, 6)
    if total:
        return round(total / 1000 * _rate("EVAL_INPUT_PRICE_PER_1K", DEFAULT_INPUT_PRICE_PER_1K), 6)
    return 0.0
