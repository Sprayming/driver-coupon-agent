"""评测中台统一数据结构。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class CaseResult:
    """单条用例（或单个配置）的结果。

    intent_bakeoff / retrieval_ablation 不是逐条对话，而是「一个 provider /
    一个配置」一行，此时 case_id 用 `<provider>/<case_id>` 或配置名表示。
    """

    case_id: str
    passed: bool
    latency_ms: float = 0.0
    tokens: int = 0
    cost_cny: float = 0.0
    failure_type: str = "ok"
    detail: str = ""
    output: dict[str, Any] = field(default_factory=dict)
    checks: list[dict[str, Any]] = field(default_factory=list)
    # 节点级执行轨迹：name/status/duration_ms/error/stage，用于失败节点归因。
    steps: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SuiteResult:
    """一次 suite 运行的完整结果。"""

    suite: str
    run_id: str
    started_at: str
    finished_at: str
    metrics: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    cases: list[CaseResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "metrics": self.metrics,
            "meta": self.meta,
            "cases": [case.to_dict() for case in self.cases],
        }
