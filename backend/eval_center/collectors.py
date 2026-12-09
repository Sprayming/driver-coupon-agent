"""跨项目评测数据采集器。

原则：
- 只读各项目已有产物，不伪造数据；
- 能跑到节点级的（driver）用真实 trace_events；
- 只有 Agent 级产物的（ride / java / training）如实标注「无节点级 trace」；
- 产物缺失时返回 not_run，而不是空表冒充通过。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from . import baseline, catalog, pricing, store

COURSES_ROOT = Path(__file__).resolve().parents[3]
DRIVER_DIR = COURSES_ROOT / "driver-coupon-refund-agent"
RIDE_PY = COURSES_ROOT / "ride-nl2sql-python"
RIDE_JAVA = COURSES_ROOT / "ride-nl2sql-java"
LINK_AB_REPORT = RIDE_PY / "eval" / "reports" / "link_ab.json"
TRAINING = COURSES_ROOT / "training-agent"
DATA_PLATFORM = COURSES_ROOT / "ride-data-platform"
EVAL_HUB = COURSES_ROOT / "ai-data-eval-gate"

# 质量巡检只覆盖真实 DWD 宽表，与 agent/quality_watch.py 的 REAL_DQ_TABLES 保持一致
DQ_TABLES = (
    "dwd_bill_recon",
    "dwd_capacity_day",
    "dwd_card_revenue",
    "dwd_coupon_day",
    "dwd_coupon_driver",
    "dwd_driver_assessment",
    "dwd_fin_completion",
    "dwd_hourly",
    "dwd_marketing",
    "dwd_order_funnel",
)

# driver 的 trace event_type → 客服总控 Agent 节点
_EVENT_NODE = {
    "intent": "intent",
    "prompt_security_blocked": "security",
    "clarification_required": "clarify",
    "tool_clarification_required": "clarify",
    "tool_clarification_resolved": "clarify",
    "tool_clarification_expired": "clarify",
    "rag_pre_retrieved": "plan",
    "route_plan_built": "plan",
    "rag_retrieval": "rag",
    "rag_hybrid_retrieved": "rag",
    "rag_low_confidence_fallback": "rag",
    "tool_started": "tool",
    "tool_finished": "tool",
    "tool_call": "tool",
    "langchain_tool_agent_completed": "tool",
    "mcp_binding_resolved": "tool",
    "refund_workflow": "refund_workflow",
    "workflow_node_finished": "refund_workflow",
    "workflow_completed": "refund_workflow",
    "human_approval_required": "refund_workflow",
    "refund_eligibility_blocked": "refund_workflow",
    "model_answer_generated": "answer",
    "model_answer_skipped": "answer",
    "final_answer_generated": "answer",
    "prompt_context_built": "answer",
    "cost_recorded": "cost",
}

_FAILURE_NODE = {
    "intent": "intent",
    "next_action": "clarify",
    "runtime_error": "answer",
    "cost_summary": "cost",
    "trace_events": "answer",
}


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _rate(passed: int, total: int) -> float | None:
    return round(passed / total, 4) if total else None


def _status_from_rate(rate: float | None) -> str:
    if rate is None:
        return "not_run"
    if rate >= 0.9:
        return "ok"
    if rate >= 0.6:
        return "warn"
    return "fail"


EVIDENCE_TEXT = {
    "trace": "实测 · 节点级 trace",
    "check": "实测 · 规则检查",
    "artifact": "产物推断 · Agent 级 / 评测产物",
    "static": "静态 · 仅拓扑，未执行",
}


def _apply_evidence(agent: dict[str, Any], evidence: str, note: str = "") -> dict[str, Any]:
    """给 Agent 及其节点标注证据级别，避免把产物推断/静态拓扑误读成实测。"""
    agent["evidence"] = evidence
    agent["evidence_text"] = EVIDENCE_TEXT.get(evidence, evidence)
    agent["evidence_note"] = note
    for node in agent.get("nodes", []):
        node["evidence"] = evidence
    return agent


def _agent_skeleton(spec: dict, **overrides: Any) -> dict[str, Any]:
    agent = {
        "id": spec["id"],
        "name": spec["name"],
        "role": spec["role"],
        "entry": spec["entry"],
        "capability": spec["capability"],
        "nodes": [dict(node, status="not_run", events=0, failures=0, evidence="static") for node in spec["nodes"]],
        "regression_suite": spec["regression_suite"],
        "ab": dict(spec.get("ab") or {}),
        "ablation": spec.get("ablation"),
        "status": "not_run",
        "status_text": "未运行",
        "metrics": {},
        "regression": [],
        "ab_rows": [],
        "ablation_rows": [],
        "evidence": "static",
        "evidence_text": EVIDENCE_TEXT["static"],
        "evidence_note": "未执行，节点仅来自静态拓扑",
        "trace": {"level": "none", "note": "暂无节点级 trace", "sessions": []},
    }
    agent.update(overrides)
    return agent


def _case_usage(case: dict) -> tuple[int, int, int]:
    """汇总一条用例的 token：优先 runs，其次 case 级字段。返回 (prompt, completion, total)。"""
    runs = case.get("runs") or []
    if runs:
        prompt = sum(int(run.get("prompt_tokens") or 0) for run in runs)
        completion = sum(int(run.get("completion_tokens") or 0) for run in runs)
        total = sum(int(run.get("tokens_used") or 0) for run in runs)
    else:
        prompt = int(case.get("prompt_tokens") or 0)
        completion = int(case.get("completion_tokens") or 0)
        total = int(case.get("tokens_used") or 0)
    if not total:
        total = prompt + completion
    return prompt, completion, total


def _usage_metrics(cases: list[dict]) -> dict[str, Any]:
    """按用例汇总 token 与估算成本，供 Agent 指标区展示。"""
    rows = [_case_usage(case) for case in cases]
    total_tokens = sum(total for _, _, total in rows)
    total_prompt = sum(prompt for prompt, _, _ in rows)
    total_completion = sum(completion for _, completion, _ in rows)
    total_cost = sum(pricing.estimate_cost_cny(prompt, completion, total) for prompt, completion, total in rows)
    return {
        "total_tokens": total_tokens,
        "prompt_tokens": total_prompt,
        "completion_tokens": total_completion,
        "avg_tokens": round(total_tokens / len(rows), 1) if rows else 0.0,
        "total_cost_cny": round(total_cost, 6),
        "avg_cost_cny": round(total_cost / len(rows), 6) if rows else 0.0,
        "cost_source": "estimated_from_tokens",
    }


def _step_node_stats(cases: list[dict]) -> dict[str, dict[str, Any]]:
    """把报告里的 run.steps 聚合成节点统计（ride Python 的阶段埋点）。"""
    stats: dict[str, dict[str, Any]] = {}
    for case in cases:
        for run in case.get("runs") or []:
            for step in run.get("steps") or []:
                name = step.get("name")
                if not name:
                    continue
                entry = stats.setdefault(name, {"runs": 0, "failures": 0, "duration_ms": 0.0})
                entry["runs"] += 1
                entry["duration_ms"] += float(step.get("duration_ms") or 0)
                if str(step.get("status") or "ok").lower() in {"error", "failed"}:
                    entry["failures"] += 1
    return stats


def _nodes_from_step_stats(spec_nodes: list[dict], stats: dict[str, dict[str, Any]]) -> list[dict]:
    """按真实 steps 生成节点状态；未出现的节点标记 not_reached。"""
    nodes = []
    for node in spec_nodes:
        stat = stats.get(node["id"])
        if stat:
            nodes.append(
                dict(
                    node,
                    status="warn" if stat["failures"] else "ok",
                    events=stat["runs"],
                    failures=stat["failures"],
                    duration_ms=round(stat["duration_ms"], 2),
                )
            )
        else:
            nodes.append(dict(node, status="not_reached", events=0, failures=0))
    return nodes


# ===========================================================================
# driver-coupon-refund-agent
# ===========================================================================


def _collect_driver() -> dict[str, Any]:
    project = catalog.get_project("driver-coupon-refund-agent")
    reg = store.latest_run("regression")
    cases = store.list_cases(reg["run_id"]) if reg else []
    intent = store.latest_run("intent_bakeoff")
    ablation = store.latest_run("retrieval_ablation")

    sessions: list[dict[str, Any]] = []
    events_by_session: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        session_id = (case.get("output") or {}).get("session_id")
        if not session_id:
            continue
        events = store.get_trace_events(session_id)
        events_by_session[session_id] = events
        sessions.append(
            {
                "session_id": session_id,
                "case_id": case["case_id"],
                "passed": case["passed"],
                "events": len(events),
            }
        )

    # token 口径：driver 优先用模型平台 usage，缺失时才本地估算。
    token_sources = {
        (event.get("data") or {}).get("token_source")
        for events in events_by_session.values()
        for event in events
        if event.get("event_type") == "cost_recorded"
    }
    if "model_usage" in token_sources:
        driver_token_source = "model_usage"
    elif "local_estimate" in token_sources:
        driver_token_source = "local_estimate"
    else:
        driver_token_source = "model_usage_or_local"

    node_stats: dict[str, dict[str, int]] = {}
    for events in events_by_session.values():
        for event in events:
            node_id = _EVENT_NODE.get(event["event_type"])
            if not node_id:
                continue
            stat = node_stats.setdefault(node_id, {"events": 0, "failures": 0})
            stat["events"] += 1
            data = event.get("data") or {}
            # blocked 可能是安全拦截/资格阻断等预期结果，不算节点执行失败。
            if str(data.get("status", "")).lower() in {"error", "failed"}:
                stat["failures"] += 1

    failure_nodes: dict[str, int] = {}
    for case in cases:
        if case["passed"]:
            continue
        node_id = _FAILURE_NODE.get(case["failure_type"])
        if node_id:
            failure_nodes[node_id] = failure_nodes.get(node_id, 0) + 1

    def nodes_with_status(spec_nodes: list[dict], stats: dict[str, dict[str, int]]) -> list[dict]:
        result = []
        for node in spec_nodes:
            stat = stats.get(node["id"], {"events": 0, "failures": 0})
            failures = stat["failures"] + failure_nodes.get(node["id"], 0)
            if stat["events"] or failures:
                status = "warn" if failures else "ok"
            else:
                status = "not_reached"
            result.append(
                dict(node, status=status, events=stat["events"], failures=failures)
            )
        return result

    total = len(cases)
    passed = sum(1 for case in cases if case["passed"])
    pass_rate = _rate(passed, total)
    latencies = [case["latency_ms"] for case in cases]
    p95 = sorted(latencies)[min(len(latencies) - 1, int(round(0.95 * (len(latencies) - 1))))] if latencies else None
    total_cost = round(sum(case["cost_cny"] for case in cases), 6)
    avg_tokens = round(sum(case["tokens"] for case in cases) / total, 1) if total else None

    # A/B 行
    providers = ((intent or {}).get("metrics") or {}).get("providers") or {}
    ab_rows = [
        {
            "name": name,
            "accuracy": entry.get("accuracy"),
            "macro_f1": entry.get("macro_f1"),
            "p95_ms": (entry.get("latency") or {}).get("p95_ms"),
            "error_count": entry.get("error_count"),
            "note": entry.get("status") if not entry.get("total") else "",
        }
        for name, entry in providers.items()
    ]

    configs = ((ablation or {}).get("metrics") or {}).get("configs") or {}
    ablation_rows = [
        {
            "name": name,
            "hit_at_2": entry.get("hit_at_2"),
            "mrr_at_8": entry.get("mrr_at_8"),
            "avg_ms": entry.get("avg_ms"),
        }
        for name, entry in configs.items()
    ]

    customer_spec = next(a for a in project["agents"] if a["id"] == "customer_service")
    customer = _agent_skeleton(
        customer_spec,
        status=_status_from_rate(pass_rate),
        status_text=f"回归 {passed}/{total} 通过，P95 {p95}ms",
        nodes=nodes_with_status(customer_spec["nodes"], node_stats),
        metrics={
            "pass_rate": pass_rate,
            "passed": passed,
            "total": total,
            "p95_ms": p95,
            "avg_tokens": avg_tokens,
            "total_tokens": sum(case["tokens"] for case in cases),
            "total_cost_cny": total_cost,
            "cost_source": "actual_cost_summary",
            "token_source": driver_token_source,
            "trace_events": sum(len(events) for events in events_by_session.values()),
        },
        regression=[
            {
                "case_id": case["case_id"],
                "passed": case["passed"],
                "failure_type": case["failure_type"],
                "detail": case["detail"],
                "latency_ms": case["latency_ms"],
                "tokens": case["tokens"],
                "cost_cny": case["cost_cny"],
                "session_id": (case.get("output") or {}).get("session_id"),
            }
            for case in cases
        ],
        ab_rows=ab_rows,
        ablation_rows=ablation_rows,
        trace={
            "level": "node",
            "note": "节点级 trace 来自 observability/trace.py 落盘事件",
            "sessions": sessions,
            "events": events_by_session,
        },
    )

    # 退款审批工作流：只统计真正走到退款分支的用例
    refund_cases = [
        case
        for case in cases
        if (case.get("output") or {}).get("expected_next_action") == "route_to_controlled_workflow"
        or "refund_workflow" in {
            _EVENT_NODE.get(event["event_type"], "") for event in events_by_session.get(
                (case.get("output") or {}).get("session_id", ""), []
            )
        }
    ]
    refund_passed = sum(1 for case in refund_cases if case["passed"])
    refund_rate = _rate(refund_passed, len(refund_cases))
    refund_stats = {
        "assess_eligibility": {"events": 0, "failures": 0},
        "pause_for_human_approval": {"events": 0, "failures": 0},
    }
    for case in refund_cases:
        for event in events_by_session.get((case.get("output") or {}).get("session_id", ""), []):
            data = event.get("data") or {}
            node_name = data.get("node")
            if event["event_type"] == "refund_workflow" or event["event_type"] == "refund_eligibility_blocked":
                refund_stats["assess_eligibility"]["events"] += 1
            # pause 节点只认真实节点事件；human_approval_required 是结果，不代表节点执行过。
            if event["event_type"] == "workflow_node_finished" and node_name in refund_stats:
                refund_stats[node_name]["events"] += 1
                if str(data.get("status", "")).lower() in {"error", "failed"}:
                    refund_stats[node_name]["failures"] += 1
        if not case["passed"] and case["failure_type"] == "next_action":
            refund_stats["assess_eligibility"]["failures"] += 1

    refund_spec = next(a for a in project["agents"] if a["id"] == "refund_approval")
    refund = _agent_skeleton(
        refund_spec,
        status=_status_from_rate(refund_rate) if refund_cases else "not_run",
        status_text=(
            f"退款分支 {refund_passed}/{len(refund_cases)} 通过"
            if refund_cases
            else "本次回归没有命中退款分支"
        ),
        nodes=nodes_with_status(refund_spec["nodes"], refund_stats),
        metrics={
            "pass_rate": refund_rate,
            "passed": refund_passed,
            "total": len(refund_cases),
            # 退款审批是确定性政策流程，不调用模型，成本明确为 0。
            "total_tokens": 0,
            "avg_tokens": 0.0,
            "total_cost_cny": 0.0,
            "avg_cost_cny": 0.0,
            "cost_source": "no_model_call",
            "token_source": "no_model_call",
        },
        regression=[
            {
                "case_id": case["case_id"],
                "passed": case["passed"],
                "failure_type": case["failure_type"],
                "detail": case["detail"],
                "latency_ms": case["latency_ms"],
                "session_id": (case.get("output") or {}).get("session_id"),
            }
            for case in refund_cases
        ],
        trace={
            "level": "node",
            "note": "workflow_node_finished 事件带真实节点名",
            "sessions": [s for s in sessions if s["case_id"] in {c["case_id"] for c in refund_cases}],
            "events": events_by_session,
        },
    )

    _apply_evidence(customer, "trace", "观测事件由 observability/trace.py 逐节点落盘")
    _apply_evidence(
        refund,
        "trace",
        "只统计真实 workflow_node_finished 节点事件"
        if refund_cases
        else "trace 已接入，但本次回归没有命中退款分支",
    )
    return {
        **{key: project[key] for key in ("id", "name", "kind", "path", "runnable", "note")},
        "agents": [customer, refund],
        "badcases": store.list_bad_cases(limit=50),
        "source": "eval_center.db（回归 / A/B / 消融 + trace_events + bad_cases）",
    }


# ===========================================================================
# ride-nl2sql-python
# ===========================================================================


def _collect_ride_python() -> dict[str, Any]:
    project = catalog.get_project("ride-nl2sql-python")
    report = _read_json(RIDE_PY / "eval" / "reports" / "latest.json") or {}
    by_agent = {
        item.get("agent"): item
        for item in report.get("agents", [])
        if isinstance(item, dict) and item.get("agent")
    }
    skipped = {
        item.get("agent"): item.get("reason", "")
        for item in report.get("skipped", [])
        if isinstance(item, dict)
    }

    agents = []
    for spec in project["agents"]:
        agent_id = spec["id"]
        if agent_id in skipped:
            agents.append(
                _agent_skeleton(
                    spec,
                    status="skipped",
                    status_text=f"跳过：{skipped[agent_id]}",
                    trace={"level": "none", "note": "未执行，因此没有 trace", "sessions": []},
                )
            )
            continue
        item = by_agent.get(agent_id)
        if not item:
            agents.append(
                _agent_skeleton(
                    spec,
                    status="not_run",
                    status_text="最新报告中无该 Agent 产物",
                )
            )
            continue

        cases = item.get("cases") or []
        total = len(cases)
        passed = sum(1 for case in cases if case.get("passed"))
        rate = _rate(passed, total)
        metrics = item.get("metrics") or {}
        first_run = (cases[0].get("runs") or [{}])[0] if cases else {}
        trace_list = first_run.get("trace") or []

        failure_type = next(
            (case.get("failure_type") for case in cases if not case.get("passed") and case.get("failure_type")),
            None,
        )
        # 有 run.steps 时按真实阶段埋点渲染节点；否则退回 Agent 级产物推断。
        step_stats = _step_node_stats(cases)
        if step_stats:
            nodes = _nodes_from_step_stats(spec["nodes"], step_stats)
            evidence = "trace"
            evidence_note = f"节点级 steps 由 BaseAgent.begin_step/end_step 记录（{len(step_stats)} 个节点）"
            trace = {
                "level": "node",
                "note": "报告 run.steps 含每个阶段的 status / duration_ms / error",
                "sessions": [],
                "events": {},
            }
        else:
            nodes = []
            for index, node in enumerate(spec["nodes"]):
                status = "ok" if total and passed == total else "warn"
                if failure_type and index == len(spec["nodes"]) - 1:
                    status = "warn"
                nodes.append(dict(node, status=status, events=total, failures=0 if status == "ok" else 1))
            evidence = "artifact"
            evidence_note = "该 Agent 没有阶段埋点，节点状态由用例通过率推断"
            trace = {
                "level": "agent",
                "note": f"报告只记录 Agent 级 trace：{trace_list or '无'}；节点级需在 Agent 内插桩",
                "sessions": [],
                "events": {},
            }

        ab_rows = []
        if agent_id == "nl2sql_semantic":
            ab_rows = [
                {"name": "gold_only", "accuracy": metrics.get("gold_pass_rate"), "note": "数据库语义基线"},
                {"name": "semantic", "accuracy": metrics.get("semantic_accuracy"), "note": f"覆盖率 {metrics.get('semantic_coverage')}"},
            ]

        usage_metrics = _usage_metrics(cases)
        usage_metrics["token_source"] = (
            "model_usage" if usage_metrics["total_tokens"] else "no_model_call"
        )

        regression_rows = []
        for case in cases:
            prompt, completion, used = _case_usage(case)
            runs = case.get("runs") or []
            regression_rows.append(
                {
                    "case_id": case.get("case_id"),
                    "passed": bool(case.get("passed")),
                    "failure_type": case.get("failure_type") or "ok",
                    "detail": case.get("reason") or case.get("category") or "",
                    "latency_ms": case.get("elapsed_ms") or (runs[0].get("latency_ms", 0) if runs else 0),
                    "tokens": used,
                    "cost_cny": pricing.estimate_cost_cny(prompt, completion, used),
                    "session_id": "",
                }
            )

        agents.append(
            _apply_evidence(
                _agent_skeleton(
                    spec,
                    status=_status_from_rate(rate),
                    status_text=f"{passed}/{total} 用例通过",
                    nodes=nodes,
                    metrics={
                        "pass_rate": rate,
                        "passed": passed,
                        "total": total,
                        "gold_pass_rate": metrics.get("gold_pass_rate"),
                        "semantic_coverage": metrics.get("semantic_coverage"),
                        **usage_metrics,
                    },
                    regression=regression_rows,
                    ab_rows=ab_rows,
                    trace=trace,
                ),
                evidence,
                evidence_note,
            )
        )

    return {
        **{key: project[key] for key in ("id", "name", "kind", "path", "runnable", "note")},
        "agents": agents,
        "source": "eval/reports/latest.json",
    }


# ===========================================================================
# ride-nl2sql-java
# ===========================================================================


def _java_node_trace_stats(limit: int = 2000) -> dict[str, dict[str, Any]]:
    """读取 Java NodeTrace 落盘的 JSONL（logs/node_trace.jsonl）并聚合节点。"""
    path = RIDE_JAVA / "logs" / "node_trace.jsonl"
    if not path.exists():
        return {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
    except OSError:
        return {}
    stats: dict[str, dict[str, Any]] = {}
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        name = item.get("node")
        if not name:
            continue
        entry = stats.setdefault(name, {"runs": 0, "failures": 0, "duration_ms": 0.0})
        entry["runs"] += 1
        entry["duration_ms"] += float(item.get("duration_ms") or 0)
        if str(item.get("status", "ok")).lower() in {"error", "failed"}:
            entry["failures"] += 1
    return stats


def _collect_java() -> dict[str, Any]:
    project = catalog.get_project("ride-nl2sql-java")
    gold = _read_json(RIDE_JAVA / "eval" / "nl2sql" / "reports" / "latest.json") or {}
    e2e = _read_json(RIDE_JAVA / "eval" / "nl2sql" / "reports" / "latest_e2e.json") or {}
    spec = project["agents"][0]
    gold_metrics = gold.get("metrics") or {}
    e2e_metrics = e2e.get("metrics") or {}
    gold_cases = gold.get("cases") or []
    e2e_cases = e2e.get("cases") or []

    # e2e 报告带 node_summary 时优先用它（NodeTrace 落盘的节点级事件）。
    node_stats: dict[str, dict[str, Any]] = {}
    for case in e2e_cases:
        for item in case.get("node_summary") or []:
            name = item.get("node")
            if not name:
                continue
            entry = node_stats.setdefault(name, {"runs": 0, "failures": 0, "duration_ms": 0.0})
            entry["runs"] += int(item.get("runs") or 1)
            entry["failures"] += int(item.get("failures") or 0)
            entry["duration_ms"] += float(item.get("duration_ms") or 0)

    from_report = bool(node_stats)
    if not node_stats:
        node_stats = _java_node_trace_stats()

    if node_stats:
        nodes = _nodes_from_step_stats(spec["nodes"], node_stats)
        evidence = "trace"
        evidence_note = (
            "node_summary 来自 e2e 报告的节点级 trace"
            if from_report
            else "logs/node_trace.jsonl 的 NodeTrace 节点事件"
        )
        trace = {
            "level": "node",
            "note": "planner / plan_validation / human_feedback / sql_execute 逐节点落盘",
            "sessions": [],
            "events": {},
        }
        cases = e2e_cases
    elif e2e_cases:
        exec_rate = e2e_metrics.get("execution_accuracy")
        nodes = [
            dict(node, status="ok" if (exec_rate or 0) >= 0.9 else "warn", events=len(e2e_cases), failures=0)
            for node in spec["nodes"]
        ]
        evidence = "artifact"
        evidence_note = "e2e 报告只有 stage 序列；节点由端到端通过率推断，未回放节点耗时"
        trace = {
            "level": "agent",
            "note": "重启 Java 服务后 NodeTrace 会写入 logs/node_trace.jsonl，e2e 报告将带 node_summary",
            "sessions": [],
            "events": {},
        }
        cases = e2e_cases
    elif gold_cases:
        rate = _rate(sum(1 for case in gold_cases if case.get("passed")), len(gold_cases))
        nodes = [
            dict(node, status="ok" if (rate or 0) >= 0.9 else "warn", events=len(gold_cases), failures=0)
            for node in spec["nodes"]
        ]
        evidence = "artifact"
        evidence_note = "只有 gold SQL 自检产物，节点状态由数据语义通过率推断"
        trace = {"level": "none", "note": "Java 服务未启动，没有节点级 trace", "sessions": [], "events": {}}
        cases = gold_cases
    else:
        nodes = [dict(node, status="not_run", events=0, failures=0) for node in spec["nodes"]]
        evidence, evidence_note = "static", "无评测产物，节点仅来自静态拓扑"
        trace = {"level": "none", "note": "无评测产物", "sessions": [], "events": {}}
        cases = []

    total = len(cases)
    passed = sum(1 for case in cases if case.get("passed"))
    rate = _rate(passed, total)
    gold_rate = gold_metrics.get("gold_pass_rate")
    exec_rate = e2e_metrics.get("execution_accuracy")
    ab_rows = [
        {"name": "gold_only", "accuracy": gold_rate, "note": "直接执行 gold SQL，验数据语义"},
        {
            "name": "e2e",
            "accuracy": exec_rate,
            "note": "端到端模型计划" if e2e_cases else "未跑：需要 Java 服务 + 模型 Key",
        },
    ]
    status_parts = []
    if gold_rate is not None:
        status_parts.append(f"gold SQL {gold_rate:.0%}")
    if exec_rate is not None:
        status_parts.append(f"e2e {exec_rate:.0%}")
    usage_metrics = _usage_metrics(cases)
    usage_metrics["token_source"] = (
        "model_usage" if usage_metrics["total_tokens"]
        else ("no_usage" if cases else "not_run")
    )
    agent = _apply_evidence(
        _agent_skeleton(
            spec,
            status=_status_from_rate(rate) if cases else "not_run",
            status_text=" / ".join(status_parts) if status_parts else "无评测产物",
            nodes=nodes,
            metrics={
                "pass_rate": rate,
                "passed": passed,
                "total": total,
                "gold_pass_rate": gold_rate,
                "execution_accuracy": exec_rate,
                "semantic_coverage": e2e_metrics.get("semantic_coverage"),
                **usage_metrics,
            },
            regression=[
                {
                    "case_id": case.get("case_id"),
                    "passed": bool(case.get("passed")),
                    "failure_type": "ok" if case.get("passed") else "result_mismatch",
                    "detail": case.get("error") or case.get("reason") or case.get("category") or "",
                    "latency_ms": case.get("latency_ms") or 0,
                    "tokens": _case_usage(case)[2],
                    "cost_cny": pricing.estimate_cost_cny(*_case_usage(case)),
                    "session_id": case.get("session_id") or "",
                }
                for case in cases
            ],
            ab_rows=ab_rows,
            trace=trace,
        ),
        evidence,
        evidence_note,
    )
    return {
        **{key: project[key] for key in ("id", "name", "kind", "path", "runnable", "note")},
        "agents": [agent],
        "source": "eval/nl2sql/reports/latest.json + latest_e2e.json",
    }


# ===========================================================================
# training-agent
# ===========================================================================


def _training_trace_stats(limit: int = 50) -> tuple[dict[str, dict[str, Any]], int]:
    """读取 training-agent 落盘的 trace_json，聚合 query_rewrite / retrieve / generate span。"""
    db = TRAINING / "memory_db" / "query_traces.db"
    if not db.exists():
        return {}, 0
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2)
    except sqlite3.Error:
        return {}, 0
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(query_traces)")}
        if "trace_json" not in columns:
            return {}, 0
        rows = conn.execute(
            "SELECT trace_json FROM query_traces WHERE trace_json IS NOT NULL "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    except sqlite3.Error:
        return {}, 0
    finally:
        conn.close()

    stats: dict[str, dict[str, Any]] = {}
    samples = 0
    for (raw,) in rows:
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            continue
        spans = payload.get("spans") or []
        if not spans:
            continue
        samples += 1
        for span in spans:
            name = span.get("name")
            if not name:
                continue
            entry = stats.setdefault(name, {"runs": 0, "failures": 0, "duration_ms": 0.0})
            entry["runs"] += 1
            entry["duration_ms"] += float(span.get("duration_ms") or 0)
            if span.get("error"):
                entry["failures"] += 1
    return stats, samples


def _training_usage(limit: int = 200) -> dict[str, Any]:
    """读取最近 N 条问答的 token 用量并估算成本。"""
    db = TRAINING / "memory_db" / "query_traces.db"
    empty = {
        "total_tokens": 0, "prompt_tokens": 0, "completion_tokens": 0,
        "avg_tokens": 0.0, "total_cost_cny": 0.0, "avg_cost_cny": 0.0,
        "cost_source": "estimated_from_tokens", "token_samples": 0,
    }
    if not db.exists():
        return empty
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2)
    except sqlite3.Error:
        return empty
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(query_traces)")}
        if "prompt_tokens" not in columns:
            rows = conn.execute(
                "SELECT token_usage FROM query_traces WHERE token_usage > 0 "
                "ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            usage = [(int(row[0] or 0), 0, 0) for row in rows]
        else:
            rows = conn.execute(
                "SELECT token_usage, prompt_tokens, completion_tokens FROM query_traces "
                "WHERE token_usage > 0 ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            usage = [
                (int(row[0] or 0), int(row[1] or 0), int(row[2] or 0))
                for row in rows
            ]
    except sqlite3.Error:
        return empty
    finally:
        conn.close()

    if not usage:
        return empty
    total_tokens = sum(item[0] for item in usage)
    prompt_tokens = sum(item[1] for item in usage)
    completion_tokens = sum(item[2] for item in usage)
    total_cost = sum(
        pricing.estimate_cost_cny(prompt, completion, total)
        for total, prompt, completion in usage
    )
    return {
        "total_tokens": total_tokens,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "avg_tokens": round(total_tokens / len(usage), 1),
        "total_cost_cny": round(total_cost, 6),
        "avg_cost_cny": round(total_cost / len(usage), 6),
        "cost_source": "estimated_from_tokens",
        "token_samples": len(usage),
    }


def _collect_training() -> dict[str, Any]:
    project = catalog.get_project("training-agent")
    ablation = _read_json(TRAINING / "evaluation_ablation.json") or {}
    report = _read_json(TRAINING / "evaluation_report.json") or {}
    spec = project["agents"][0]
    current = ablation.get("full_hybrid") or {}
    metrics = {
        "faithfulness": current.get("faithfulness"),
        "answer_relevancy": current.get("answer_relevancy"),
        "context_precision": current.get("context_precision"),
        "context_recall": current.get("context_recall"),
    }
    faithfulness = metrics["faithfulness"]
    status = "ok" if isinstance(faithfulness, (int, float)) and faithfulness >= 0.9 else ("warn" if ablation else "not_run")
    rows = [
        {
            "name": name,
            "accuracy": (value or {}).get("faithfulness"),
            "note": f"context_precision={(value or {}).get('context_precision')}",
        }
        for name, value in ablation.items()
    ]
    trace_stats, trace_samples = _training_trace_stats()
    metrics.update(_training_usage())
    metrics["token_source"] = "model_usage" if metrics.get("total_tokens") else "not_run"

    if trace_stats:
        nodes = _nodes_from_step_stats(spec["nodes"], trace_stats)
        evidence = "trace"
        evidence_note = f"读取 query_traces.db 最近 {trace_samples} 次问答的 trace_json spans"
        trace = {
            "level": "node",
            "note": "query_rewrite / retrieve / generate 三个阶段由 TraceContext 落盘",
            "sessions": [],
            "events": {},
        }
        trace_text = f" · {trace_samples} 次问答 trace"
    else:
        # 只有 RAGAS 汇总产物，没有节点级 trace：节点不能借 Agent 的分数变绿。
        nodes = [
            dict(node, status="not_run" if status == "ok" else "warn", events=0, failures=0)
            for node in spec["nodes"]
        ]
        evidence = "artifact" if ablation else "static"
        evidence_note = (
            "只有 RAGAS 汇总产物，未回放单次 trace_json"
            if ablation
            else "无消融产物，节点仅来自静态拓扑"
        )
        trace = {
            "level": "span" if ablation else "none",
            "note": "trace_json 已支持落盘；当前库中没有带 spans 的问答记录",
            "sessions": [],
            "events": {},
        }
        trace_text = ""

    metrics["trace_samples"] = trace_samples
    agent = _apply_evidence(
        _agent_skeleton(
            spec,
            status=status,
            status_text=(
                f"RAGAS faithfulness={faithfulness}（full_hybrid）{trace_text}"
                if ablation
                else "无消融产物"
            ),
            nodes=nodes,
            metrics=metrics,
            regression=[],
            ab_rows=rows,
            ablation_rows=rows,
            trace=trace,
        ),
        evidence,
        evidence_note,
    )
    return {
        **{key: project[key] for key in ("id", "name", "kind", "path", "runnable", "note")},
        "agents": [agent],
        "source": f"evaluation_ablation.json（{report.get('total', 0)} 题 RAGAS）",
    }


# ===========================================================================
# 非 Agent 项目
# ===========================================================================


def _days_since(value: str) -> int | None:
    from datetime import date, datetime

    try:
        day = datetime.strptime(value[:10], "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None
    return (date.today() - day).days


def _data_quality_rules(dt: str) -> list[dict[str, Any]]:
    """按最新分区直接读取 meta_dq_result，作为回归明细与失败集来源。

    数据中台已切 MySQL，但本地仍留着一份只读的 sqlite 快照；没有它就退回
    报告里的 alerts / baseline，不伪造规则明细。
    """

    db = DATA_PLATFORM / "data" / "ride_platform.db"
    if not dt or not db.exists():
        return []
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error:
        return []
    try:
        placeholders = ",".join("?" * len(DQ_TABLES))
        rows = conn.execute(
            f"""SELECT table_name, rule_code, severity, passed, metric_value, threshold, detail
                FROM meta_dq_result
                WHERE dt = ? AND table_name IN ({placeholders})
                ORDER BY passed, table_name, rule_code""",
            (dt, *DQ_TABLES),
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    return [dict(row) for row in rows]


def _collect_data_platform() -> dict[str, Any]:
    project = catalog.get_project("ride-data-platform")
    spec = project["agents"][0]
    report = _read_json(DATA_PLATFORM / "dashboard" / "reports" / "quality_latest.json") or {}
    summary = report.get("summary") or {}
    rules = int(summary.get("rules") or 0)
    passed = int(summary.get("passed") or 0)
    failed = int(summary.get("failed") or 0)
    block = int(summary.get("block_failed") or 0)
    baseline_failed = int(summary.get("baseline_failures") or 0)
    latest_dt = str(report.get("dt") or "")
    age = _days_since(latest_dt)
    rule_rows = _data_quality_rules(latest_dt)

    nodes = [
        {
            "id": "rules",
            "name": "质量规则执行",
            "level": 0,
            "kind": "step",
            "desc": "meta_dq_result",
            "status": "ok" if failed == 0 else ("fail" if block else "warn"),
            "events": rules,
            "failures": failed,
            "duration_ms": 0,
        },
        {
            "id": "blocking",
            "name": "阻断项",
            "level": 1,
            "kind": "branch",
            "desc": "block_failed",
            "status": "ok" if block == 0 else "fail",
            "events": rules,
            "failures": block,
            "duration_ms": 0,
        },
        {
            "id": "baseline",
            "name": "已知基线",
            "level": 1,
            "kind": "branch",
            "desc": "baseline_failures",
            "status": "ok",
            "events": baseline_failed,
            "failures": 0,
            "duration_ms": 0,
        },
        {
            "id": "freshness",
            "name": "分区新鲜度",
            "level": 2,
            "kind": "step",
            "desc": "MAX(dt)",
            "status": "ok" if age is not None and age <= 7 else "warn",
            "events": 1 if latest_dt else 0,
            "failures": 0,
            "duration_ms": 0,
        },
    ]
    if block:
        status = "fail"
    elif failed or (age is not None and age > 7):
        status = "warn"
    else:
        status = "ok"
    status_text = f"{passed}/{rules} 规则通过 · 最新分区 {latest_dt or '—'}"
    if age is not None and age > 7:
        status_text += f"（距今 {age} 天）"

    agent = _agent_skeleton(
        spec,
        status=status,
        status_text=status_text,
        nodes=nodes,
        metrics={
            "pass_rate": summary.get("pass_rate"),
            "rules": rules,
            "passed": passed,
            "failed": failed,
            "block_failed": block,
            "baseline_failures": baseline_failed,
            "latest_dt": latest_dt,
            "days_since_latest": age,
            "total_tokens": 0,
            "avg_tokens": 0.0,
            "total_cost_cny": 0.0,
            "avg_cost_cny": 0.0,
            "token_samples": 0,
            "token_source": "no_model_call",
            "cost_source": "no_model_call",
        },
        regression=[
            {
                "case_id": f"{row.get('table_name')}.{row.get('rule_code')}",
                "passed": bool(row.get("passed")) or row.get("severity") == "info",
                "failure_type": "ok"
                if row.get("passed") or row.get("severity") == "info"
                else (row.get("severity") or "data_quality"),
                "detail": (
                    ("已知基线：" if row.get("severity") == "info" else "")
                    + (row.get("detail") or f"{row.get('metric_value')} / 阈值 {row.get('threshold')}")
                ),
                "latency_ms": 0,
                "tokens": 0,
                "cost_cny": 0.0,
                "session_id": "",
            }
            for row in rule_rows
        ]
        or [
            {
                "case_id": item.get("table") or "dq",
                "passed": False,
                "failure_type": "data_quality",
                "detail": f"{item.get('rule', '')}: {item.get('detail', '')}".strip(": "),
                "latency_ms": 0,
                "tokens": 0,
                "cost_cny": 0.0,
                "session_id": "",
            }
            for item in report.get("alerts") or []
        ],
        ab_rows=[],
        trace={
            "level": "check",
            "note": "quality_watch 直接执行只读质量规则并计算分区新鲜度",
            "sessions": [],
            "events": {},
        },
    )
    agent = _apply_evidence(
        agent,
        "check",
        "quality_watch 规则巡检产物；分区新鲜度按最新 dt 与当天日期计算",
    )
    fallbacks = [
        {
            "item": f"{item.get('table', '')}.{item.get('rule', '')}".strip("."),
            "status": "baseline" if item.get("level") == "info" else "failed",
            "action": item.get("suggestion") or item.get("owner_job") or "人工核查",
            "source": f"meta_dq_result · {item.get('owner_job', '')}".strip(),
        }
        for item in (report.get("alerts") or []) + (report.get("baseline") or [])
    ]
    return {
        **{key: project[key] for key in ("id", "name", "kind", "path", "runnable", "note")},
        "agents": [agent],
        "fallbacks": fallbacks,
        "source": "dashboard/reports/quality_latest.json（quality_watch）",
    }


def _collect_eval_hub() -> dict[str, Any]:
    import yaml

    project = catalog.get_project("ai-data-eval-gate")
    spec = project["agents"][0]
    suites_file = EVAL_HUB / "suites.yaml"
    suites = {}
    if suites_file.exists():
        try:
            payload = yaml.safe_load(suites_file.read_text(encoding="utf-8")) or {}
            suites = payload.get("suites") or {}
        except yaml.YAMLError:
            suites = {}

    checks = []
    for name, config in suites.items():
        artifact = (EVAL_HUB / str(config.get("project", "")) / str(config.get("artifact", ""))).resolve()
        # 优先读评测中台翻译后的报告（统一 metrics 结构），没有再退回源产物。
        translated = sorted(
            (EVAL_HUB / "reports").glob(f"*-{name}.json"),
            key=lambda path: path.stat().st_mtime,
        )
        source = translated[-1] if translated else artifact
        exists = source.exists()
        age = None
        metrics_ok = False
        if exists:
            age = _days_since(
                __import__("datetime").datetime.fromtimestamp(source.stat().st_mtime).strftime("%Y-%m-%d")
            )
            report = _read_json(source) or {}
            metrics = report.get("metrics") or {}
            required = config.get("required_metrics") or []
            metrics_ok = all(key in metrics for key in required) if required else bool(metrics)
        checks.append(
            {
                "suite": name,
                "exists": exists,
                "age": age,
                "metrics_ok": metrics_ok,
                "artifact": str(source.relative_to(COURSES_ROOT)) if exists else str(source),
                "command": str(config.get("command") or "").strip(),
            }
        )

    total = len(checks)
    present = sum(1 for item in checks if item["exists"])
    metrics_ok = sum(1 for item in checks if item["metrics_ok"])
    fresh = sum(1 for item in checks if item["exists"] and (item["age"] is None or item["age"] <= 30))
    baseline_files = len(list((EVAL_HUB / "baselines").glob("*"))) if (EVAL_HUB / "baselines").exists() else 0

    nodes = [
        {
            "id": "suites", "name": "套件注册", "level": 0, "kind": "step", "desc": "suites.yaml",
            "status": "ok" if total else "warn", "events": total, "failures": 0, "duration_ms": 0,
        },
        {
            "id": "artifacts", "name": "产物新鲜度", "level": 1, "kind": "step", "desc": "reports/*.json",
            "status": "ok" if present == total else "warn",
            "events": present, "failures": total - present,
            "duration_ms": 0,
        },
        {
            "id": "metrics", "name": "指标完整性", "level": 2, "kind": "step", "desc": "required_metrics",
            "status": "ok" if metrics_ok == total else "warn",
            "events": metrics_ok, "failures": total - metrics_ok,
            "duration_ms": 0,
        },
        {
            "id": "baseline", "name": "基线与门禁", "level": 3, "kind": "step", "desc": "baselines/",
            "status": "ok" if baseline_files else "warn",
            "events": baseline_files, "failures": 0,
            "duration_ms": 0,
        },
    ]
    status = "ok" if total and present == total and metrics_ok == total and fresh == total else "warn"
    status_text = (
        f"{total} 套件 · 产物 {present}/{total} · "
        f"指标完整 {metrics_ok}/{total} · 30 天内 {fresh}/{total}"
    )
    agent = _agent_skeleton(
        spec,
        status=status,
        status_text=status_text,
        nodes=nodes,
        metrics={
            "suites_total": total,
            "artifacts_present": present,
            "artifacts_fresh": fresh,
            "metrics_complete": metrics_ok,
            "baseline_files": baseline_files,
            "total_tokens": 0,
            "avg_tokens": 0.0,
            "total_cost_cny": 0.0,
            "avg_cost_cny": 0.0,
            "token_samples": 0,
            "token_source": "no_model_call",
            "cost_source": "no_model_call",
        },
        regression=[
            {
                "case_id": item["suite"],
                "passed": item["exists"] and item["metrics_ok"],
                "failure_type": "ok" if item["exists"] and item["metrics_ok"] else "artifact_gap",
                "detail": (
                    f"{item['artifact']} · "
                    + ("产物缺失" if not item["exists"] else f"{item['age']} 天前 · 指标{'完整' if item['metrics_ok'] else '缺失'}")
                ),
                "latency_ms": 0,
                "tokens": 0,
                "cost_cny": 0.0,
                "session_id": "",
            }
            for item in checks
        ],
        ab_rows=[],
        trace={
            "level": "check",
            "note": "看板构建时直接核对 suites.yaml、产物和 required_metrics",
            "sessions": [],
            "events": {},
        },
    )
    agent = _apply_evidence(
        agent,
        "check",
        "自检直接解析套件注册表与产物；不运行评测 harness，不伪造指标",
    )
    fallbacks = [
        {
            "item": item["suite"],
            "status": "ok"
            if item["exists"] and item["metrics_ok"] and (item["age"] is None or item["age"] <= 30)
            else "gap",
            "action": item.get("command") or "重跑该套件并刷新产物",
            "source": item["artifact"],
        }
        for item in checks
    ]
    return {
        **{key: project[key] for key in ("id", "name", "kind", "path", "runnable", "note")},
        "agents": [agent],
        "fallbacks": fallbacks,
        "source": "suites.yaml + reports/ + baselines/",
    }


# ===========================================================================
# 汇总
# ===========================================================================


def _project_summary(project: dict[str, Any]) -> dict[str, Any]:
    counts = {"ok": 0, "warn": 0, "fail": 0, "skipped": 0, "not_run": 0}
    evidence = {"trace": 0, "artifact": 0, "static": 0}
    for agent in project["agents"]:
        counts[agent["status"]] = counts.get(agent["status"], 0) + 1
        level = agent.get("evidence", "static")
        evidence[level] = evidence.get(level, 0) + 1
    summary = {
        "agents": len(project["agents"]),
        **counts,
        "evidence": evidence,
    }
    badcases = project.get("badcases")
    if badcases is not None:
        summary["badcases_total"] = len(badcases)
        summary["badcases_pending"] = sum(1 for case in badcases if case.get("status") == "pending")
    return summary


def build_projects() -> list[dict[str, Any]]:
    collectors = {
        "driver-coupon-refund-agent": _collect_driver,
        "ride-nl2sql-python": _collect_ride_python,
        "ride-nl2sql-java": _collect_java,
        "training-agent": _collect_training,
        "ride-data-platform": _collect_data_platform,
        "ai-data-eval-gate": _collect_eval_hub,
    }
    projects = []
    for spec in catalog.list_projects():
        collector = collectors.get(spec["id"])
        try:
            project = collector() if collector else {**spec}
        except Exception as exc:  # noqa: BLE001 —— 单个项目产物损坏不能拖垮整页
            project = {
                **{key: spec[key] for key in ("id", "name", "kind", "path", "runnable", "note")},
                "agents": [],
                "source": f"采集失败：{type(exc).__name__}: {exc}",
            }
        project["summary"] = _project_summary(project)
        projects.append(project)
    return projects


def _pct(value: Any) -> str:
    return f"{value:.1%}" if isinstance(value, (int, float)) else "—"


def _ms(value: Any) -> str:
    return f"{value:.0f}ms" if isinstance(value, (int, float)) else "—"


def _ab_results() -> dict[str, list[dict[str, str]]]:
    """把各项目已有的 A/B 产物统一成「候选 → 一行摘要」。

    看板只负责展示，不在前端做口径判断；缺产物的 A/B 不编造结果。
    """

    results: dict[str, list[dict[str, str]]] = {}

    # 1. 客服总控：意图分类方案（rules / hybrid / llm / jev）
    run = store.latest_run("intent_bakeoff")
    providers = ((run or {}).get("metrics") or {}).get("providers") or {}
    rows = []
    for name, item in providers.items():
        if item.get("status") != "ok":
            continue
        rows.append(
            {
                "variant": name,
                "summary": (
                    f"accuracy {_pct(item.get('accuracy'))} · "
                    f"macro_f1 {item.get('macro_f1') or 0:.3f} · "
                    f"p95 {_ms((item.get('latency') or {}).get('p95_ms'))}"
                ),
            }
        )
    if rows:
        results["意图分类方案"] = rows

    # 2. 受控语义 NL2SQL：gold SQL vs 语义计划
    ride = _read_json(RIDE_PY / "eval" / "reports" / "latest.json") or {}
    semantic = next(
        (agent for agent in ride.get("agents") or [] if agent.get("agent") == "nl2sql_semantic"),
        None,
    )
    if semantic:
        metrics = semantic.get("metrics") or {}
        results["gold SQL vs 语义计划"] = [
            {"variant": "gold_only", "summary": f"gold SQL 通过 {_pct(metrics.get('gold_pass_rate'))}"},
            {
                "variant": "semantic",
                "summary": (
                    f"语义命中 {_pct(metrics.get('semantic_accuracy'))} · "
                    f"覆盖 {_pct(metrics.get('semantic_coverage'))}"
                ),
            },
        ]

    # 3. 链路实现：single / multi / sql 同题 A/B
    link = _read_json(LINK_AB_REPORT) or {}
    if link.get("agents"):
        results["链路实现：single vs multi vs sql"] = [
            {
                "variant": name,
                "summary": (
                    f"{_pct(item.get('pass_rate'))} · "
                    f"{_ms(item.get('avg_latency_ms'))} · "
                    f"{float(item.get('avg_tokens') or 0):.0f} tok"
                ),
            }
            for name, item in link["agents"].items()
        ]

    # 4. Java：gold SQL vs 端到端模型计划
    gold = _read_json(RIDE_JAVA / "eval" / "nl2sql" / "reports" / "latest.json") or {}
    e2e = _read_json(RIDE_JAVA / "eval" / "nl2sql" / "reports" / "latest_e2e.json") or {}
    if gold or e2e:
        results["gold SQL vs 端到端模型计划"] = [
            {
                "variant": "gold_only",
                "summary": f"gold SQL 通过 {_pct((gold.get('metrics') or {}).get('gold_pass_rate'))}",
            },
            {
                "variant": "e2e",
                "summary": (
                    f"执行准确率 {_pct((e2e.get('metrics') or {}).get('execution_accuracy'))} · "
                    f"覆盖 {_pct((e2e.get('metrics') or {}).get('semantic_coverage'))}"
                ),
            },
        ]

    # 5. RAG：检索配置消融
    ablation = _read_json(TRAINING / "evaluation_ablation.json") or {}
    if ablation:
        results["检索配置"] = [
            {
                "variant": name,
                "summary": (
                    f"faithfulness {_pct(item.get('faithfulness'))} · "
                    f"precision {_pct(item.get('context_precision'))}"
                ),
            }
            for name, item in ablation.items()
        ]

    return results


def build_ab_matrix(projects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = _ab_results()
    link_variants = {"single_agent", "multi_agent", "sql_agent"}
    rows = []
    for project in projects:
        for agent in project["agents"]:
            ab = agent.get("ab") or {}
            if not ab:
                continue
            implemented = bool(ab.get("implemented"))
            variants = ab.get("variants") or []
            if link_variants <= set(variants):
                result = results.get("链路实现：single vs multi vs sql")
            else:
                result = results.get(ab.get("dimension") or "")
            rows.append(
                {
                    "project": project["name"],
                    "agent": agent["name"],
                    "capability": agent["capability"],
                    "needed": bool(ab.get("needed")),
                    "dimension": ab.get("dimension") or "—",
                    "variants": variants,
                    "reason": ab.get("reason") or "",
                    "implemented": implemented,
                    "status": "已实现" if implemented else ("不建议" if not ab.get("needed") else "待补齐"),
                    "result": result,
                }
            )
    return rows


def build_payload() -> dict[str, Any]:
    from datetime import datetime

    store.init_db()
    projects = build_projects()
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "projects": projects,
        "ab_matrix": build_ab_matrix(projects),
        "baseline_note": "基线文件：" + str(baseline.DEFAULT_BASELINE_PATH),
    }
