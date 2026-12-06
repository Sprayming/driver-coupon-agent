"""把各项目 latest 报告归一化写入评测中台 SQLite。

看板直接读各项目 JSON；归因 Agent 读 SQLite。这里负责把 ride Python / Java
的评测报告转成统一的 SuiteResult（含节点级 steps），避免两套数据源割裂。

用法（backend 目录）：
    ../.venv/bin/python -m eval_center.ingest
    ../.venv/bin/python -m eval_center.ingest --project ride-py
"""

from __future__ import annotations

import argparse
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import schema, store
from .collectors import RIDE_JAVA, RIDE_PY


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _normalize_steps(items: list[dict] | None) -> list[dict[str, Any]]:
    """把 Python 的 steps 和 Java 的 node_trace 统一成同一结构。"""

    steps: list[dict[str, Any]] = []
    for item in items or []:
        name = item.get("name") or item.get("node")
        if not name:
            continue
        steps.append(
            {
                "name": name,
                "status": str(item.get("status") or "ok"),
                "duration_ms": float(item.get("duration_ms") or 0),
                "error": str(item.get("error") or ""),
                "stage": str(item.get("stage") or ""),
            }
        )
    return steps


def _pick_steps(case: dict[str, Any]) -> list[dict[str, Any]]:
    """失败用例取失败那一次的轨迹，通过用例取第一次，避免多轮轨迹混在一起。"""

    runs = case.get("runs") or []
    if runs:
        run = next((item for item in runs if not item.get("passed")), runs[0])
        return _normalize_steps(run.get("steps"))
    return _normalize_steps(case.get("node_trace"))


def _save(suite: str, cases: list[schema.CaseResult], metrics: dict, meta: dict, finished_at: str) -> None:
    # 各项目指标口径不同：统一补 passed/total/pass_rate，归因 Agent 才能直接消费。
    normalized = dict(metrics or {})
    passed = sum(1 for case in cases if case.passed)
    normalized.setdefault("passed", passed)
    normalized.setdefault("total", len(cases))
    if normalized.get("pass_rate") is None:
        normalized["pass_rate"] = (
            normalized.get("case_pass_rate")
            or (passed / len(cases) if cases else None)
        )
    store.save_run(
        schema.SuiteResult(
            suite=suite,
            run_id=f"{suite}-{uuid.uuid4().hex[:8]}",
            started_at=finished_at or _now(),
            finished_at=finished_at or _now(),
            metrics=normalized,
            meta=meta,
            cases=cases,
        )
    )


def ingest_ride_python() -> list[str]:
    report = _read(RIDE_PY / "eval" / "reports" / "latest.json")
    generated_at = report.get("generated_at") or _now()
    suites: list[str] = []
    for agent in report.get("agents") or []:
        suite = f"ride-py:{agent.get('agent')}"
        cases = [
            schema.CaseResult(
                case_id=str(case.get("case_id")),
                passed=bool(case.get("passed")),
                latency_ms=float(case.get("elapsed_ms") or 0),
                tokens=int(case.get("tokens_used") or 0),
                failure_type=str(case.get("failure_type") or ("ok" if case.get("passed") else "unknown")),
                detail=str(case.get("reason") or ""),
                output={
                    key: case.get(key)
                    for key in (
                        "question",
                        "category",
                        "stage",
                        "expect_stage",
                        "accept_stages",
                        "rows",
                        "gold_rows",
                        "pass_rate",
                    )
                    if case.get(key) is not None
                },
                steps=_pick_steps(case),
            )
            for case in agent.get("cases") or []
        ]
        _save(
            suite,
            cases,
            agent.get("metrics") or {},
            {
                "project": "ride-nl2sql-python",
                "agent": agent.get("agent"),
                "mode": agent.get("mode"),
                "gate": agent.get("gate"),
                "source": str(RIDE_PY / "eval" / "reports" / "latest.json"),
            },
            generated_at,
        )
        suites.append(suite)
    return suites


def ingest_ride_java() -> list[str]:
    report = _read(RIDE_JAVA / "eval" / "nl2sql" / "reports" / "latest_e2e.json")
    if not report:
        return []
    suite = "ride-java:e2e"
    cases = []
    for case in report.get("cases") or []:
        error = str(case.get("error") or "")
        passed = bool(case.get("passed"))
        cases.append(
            schema.CaseResult(
                case_id=str(case.get("case_id")),
                passed=passed,
                latency_ms=float(case.get("latency_ms") or 0),
                tokens=int(case.get("tokens_used") or 0),
                failure_type="ok" if passed else ("runtime_error" if error else "stage_mismatch"),
                detail=error or str(case.get("reason") or ""),
                output={
                    key: case.get(key)
                    for key in (
                        "question",
                        "stage",
                        "expected_stage",
                        "plan",
                        "actual",
                        "expected",
                        "session_id",
                    )
                    if case.get(key) is not None
                },
                steps=_pick_steps(case),
            )
        )
    _save(
        suite,
        cases,
        report.get("metrics") or {},
        {
            "project": "ride-nl2sql-java",
            "agent": "e2e",
            "model": report.get("model"),
            "source": str(RIDE_JAVA / "eval" / "nl2sql" / "reports" / "latest_e2e.json"),
        },
        report.get("generated_at") or _now(),
    )
    return [suite]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="把各项目报告写入评测中台 SQLite")
    parser.add_argument(
        "--project",
        choices=["all", "ride-py", "ride-java"],
        default="all",
        help="选择要入库的项目",
    )
    args = parser.parse_args(argv)

    store.init_db()
    suites: list[str] = []
    if args.project in ("all", "ride-py"):
        suites.extend(ingest_ride_python())
    if args.project in ("all", "ride-java"):
        suites.extend(ingest_ride_java())
    if not suites:
        print("没有可入库的报告")
        return 1
    for suite in suites:
        run = store.latest_run(suite)
        count = len(store.list_cases(run["run_id"])) if run else 0
        print(f"{suite}: {count} 条用例 -> {run['run_id'] if run else '未写入'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
