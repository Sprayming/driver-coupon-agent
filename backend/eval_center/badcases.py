"""失败样本池：把线上失败 / 用户反馈转成可回归的用例。

链路：
1. collect：扫描 trace_events，把工具错误、意图 unknown、fallback、降级等失败会话
   写入 SQLite bad_cases（自动去重）。
2. 反馈：/feedback/submit 的 backfilled_case 也写入同一张表（source=feedback）。
3. promote：人工审核后把样本写入 evals/online_cases.yml，runner 会自动并入回归。

命令行：
    python -m eval_center.badcases collect [--limit 200] [--include-eval]
    python -m eval_center.badcases list [--status pending]
    python -m eval_center.badcases promote --id 12 --intent order_query --action answer_user
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from . import store

BACKEND_DIR = Path(__file__).resolve().parents[1]
ONLINE_CASES_PATH = BACKEND_DIR / "evals" / "online_cases.yml"

# 评测自身产生的 session 不回流，避免“评测失败 → 新回归用例”自我污染。
EVAL_SESSION_PREFIXES = ("evalcenter-", "eval-")

_FAILURE_PRIORITY = {
    "tool_error": 0,
    "intent_unknown": 1,
    "degradation": 2,
    "fallback_answer": 3,
    "feedback": 4,
}


def _question_from_events(events: list[dict[str, Any]]) -> str:
    for event in events:
        if event.get("event_type") == "intent":
            question = str((event.get("data") or {}).get("user_message") or "").strip()
            if question:
                return question
    return ""


def _intent_from_events(events: list[dict[str, Any]]) -> str:
    for event in events:
        if event.get("event_type") == "intent":
            return str((event.get("data") or {}).get("classified_intent") or "")
    return ""


def _next_action_from_events(events: list[dict[str, Any]]) -> str:
    for event in reversed(events):
        if event.get("event_type") == "final_answer_generated":
            return str((event.get("data") or {}).get("next_action") or "")
    return ""


def _failure_signals(events: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    """返回 [(failure_type, node, detail)]，按优先级排序。"""
    signals: list[tuple[str, str, str]] = []

    for event in events:
        if event.get("event_type") != "tool_finished":
            continue
        data = event.get("data") or {}
        if str(data.get("status") or "").lower() in {"error", "failed"}:
            signals.append(
                ("tool_error", "tool", f"{data.get('tool_name', '')}: {data.get('error', '')}".strip(": "))
            )
            break

    if _intent_from_events(events) == "unknown":
        signals.append(("intent_unknown", "intent", "classified_intent=unknown"))

    for event in events:
        if event.get("event_type") != "degradation_triggered":
            continue
        reason = str((event.get("data") or {}).get("reason") or "")
        if reason and reason not in {"high_risk_write_blocked"}:
            signals.append(("degradation", "degradation", reason))

    if _next_action_from_events(events) == "fallback_answer":
        signals.append(("fallback_answer", "final_answer", "final next_action=fallback_answer"))

    signals.sort(key=lambda item: _FAILURE_PRIORITY.get(item[0], 99))
    return signals


def collect_from_traces(
    limit: int = 200, include_eval: bool = False, path: Path | str | None = None
) -> int:
    """扫描最近 trace 会话，把失败样本写入 bad_cases；返回新增/更新的条数。"""
    sessions = store.list_trace_sessions(limit=max(limit, 1), path=path)
    touched = 0
    for session in sessions:
        session_id = str(session.get("session_id") or "")
        if not session_id:
            continue
        if not include_eval and session_id.startswith(EVAL_SESSION_PREFIXES):
            continue
        events = store.get_trace_events(session_id, path=path)
        signals = _failure_signals(events)
        if not signals:
            continue
        question = _question_from_events(events)
        if not question:
            continue
        failure_type, node, detail = signals[0]
        store.upsert_bad_case(
            {
                "session_id": session_id,
                "question": question,
                "failure_type": failure_type,
                "node": node,
                "detail": detail,
                "expected_intent": _intent_from_events(events) if failure_type != "intent_unknown" else "",
                "expected_next_action": _next_action_from_events(events),
                "source": "trace_scan",
                "status": "pending",
            },
            path=path,
        )
        touched += 1
    return touched


def record_feedback_case(
    backfilled: dict[str, Any],
    runtime_context: dict[str, Any] | None = None,
    path: Path | str | None = None,
) -> int:
    """把 /feedback/submit 回填的用例持久化到失败样本池。"""
    return store.upsert_bad_case(
        {
            "session_id": backfilled.get("session_id") or "",
            "case_id": backfilled.get("case_id") or "",
            "question": backfilled.get("user_message") or "",
            "failure_type": backfilled.get("attribution_category") or "feedback",
            "node": "",
            "detail": backfilled.get("attribution_reason") or backfilled.get("user_comment") or "",
            "expected_intent": backfilled.get("expected_intent") or "",
            "expected_next_action": backfilled.get("expected_next_action") or "",
            "runtime_context": runtime_context or {},
            "source": "feedback",
            "status": "pending",
        },
        path=path,
    )


def _load_online_cases() -> list[dict[str, Any]]:
    if not ONLINE_CASES_PATH.exists():
        return []
    with open(ONLINE_CASES_PATH, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    cases = raw.get("cases") if isinstance(raw, dict) else raw
    return [item for item in (cases or []) if isinstance(item, dict)]


def promote(
    case_pk: int,
    intent: str | None = None,
    action: str | None = None,
    path: Path | str | None = None,
) -> str:
    """把一条失败样本写成 evals/online_cases.yml，返回新用例 id。"""
    case = store.get_bad_case(case_pk, path=path)
    if not case:
        raise ValueError(f"失败样本不存在: id={case_pk}")
    if case["status"] == "promoted" and case["promoted_case_id"]:
        return str(case["promoted_case_id"])

    expected_intent = intent or case.get("expected_intent") or ""
    if not expected_intent:
        raise ValueError("该样本没有可用的 expected_intent，请用 --intent 指定")

    case_id = f"online-{case['fingerprint'][:8]}"
    item: dict[str, Any] = {
        "case_id": case_id,
        "user_message": case["question"],
        "expected_intent": expected_intent,
        "expected_next_action": action or case.get("expected_next_action") or None,
        "source": f"badcase:{case.get('source', '')}",
    }
    if case.get("runtime_context"):
        item["runtime_context"] = case["runtime_context"]

    cases = _load_online_cases()
    if not any(str(existing.get("case_id")) == case_id for existing in cases):
        cases.append(item)
        ONLINE_CASES_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(ONLINE_CASES_PATH, "w", encoding="utf-8") as handle:
            yaml.safe_dump(
                {"cases": cases}, handle, allow_unicode=True, sort_keys=False, default_flow_style=False
            )
    store.mark_bad_case_promoted(case_pk, case_id, path=path)
    return case_id


def _print_cases(cases: list[dict[str, Any]]) -> None:
    if not cases:
        print("失败样本池为空")
        return
    for case in cases:
        print(
            f"[{case['id']}] {case['status']:8} {case['failure_type']:15} "
            f"{case['node']:12} {case['question']}"
        )
        if case.get("detail"):
            print(f"      detail: {case['detail']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="失败样本池：采集 / 查看 / 提升为回归用例")
    sub = parser.add_subparsers(dest="command", required=True)

    collect_parser = sub.add_parser("collect", help="扫描 trace_events 收集失败样本")
    collect_parser.add_argument("--limit", type=int, default=200)
    collect_parser.add_argument("--include-eval", action="store_true", help="包含评测 session")

    list_parser = sub.add_parser("list", help="查看失败样本池")
    list_parser.add_argument("--status", default=None)

    promote_parser = sub.add_parser("promote", help="提升为在线回归用例")
    promote_parser.add_argument("--id", type=int, required=True)
    promote_parser.add_argument("--intent", default=None)
    promote_parser.add_argument("--action", default=None)

    dismiss_parser = sub.add_parser("dismiss", help="忽略该样本（正常 off-topic 等）")
    dismiss_parser.add_argument("--id", type=int, required=True)

    args = parser.parse_args(argv)
    if args.command == "collect":
        count = collect_from_traces(limit=args.limit, include_eval=args.include_eval)
        print(f"已收集/更新 {count} 条失败样本")
        _print_cases(store.list_bad_cases(status="pending", limit=20))
        return 0
    if args.command == "list":
        _print_cases(store.list_bad_cases(status=args.status, limit=100))
        return 0
    if args.command == "promote":
        case_id = promote(args.id, intent=args.intent, action=args.action)
        print(f"已提升为回归用例: {case_id}（{ONLINE_CASES_PATH}）")
        return 0
    if args.command == "dismiss":
        store.mark_bad_case_dismissed(args.id)
        print(f"已忽略失败样本: id={args.id}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
