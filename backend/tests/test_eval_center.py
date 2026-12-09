"""评测中台存储、基线与 Trace 落盘的最小回归测试。"""

from __future__ import annotations

from eval_center import baseline, store
from eval_center.schema import CaseResult, SuiteResult


def _suite_result(run_id: str = "run-1") -> SuiteResult:
    return SuiteResult(
        suite="regression",
        run_id=run_id,
        started_at="2026-12-05T10:00:00",
        finished_at="2026-12-05T10:00:01",
        metrics={"pass_rate": 1.0, "passed": 1, "total": 1},
        meta={"source": "test"},
        cases=[
            CaseResult(
                case_id="case-1",
                passed=True,
                latency_ms=12.5,
                tokens=100,
                cost_cny=0.001,
                output={"session_id": "s-1"},
            )
        ],
    )


def test_store_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_EVAL_DB_PATH", str(tmp_path / "eval.db"))
    store.init_db()
    store.save_run(_suite_result())

    latest = store.latest_run("regression")
    assert latest is not None
    assert latest["metrics"]["pass_rate"] == 1.0
    assert latest["meta"]["source"] == "test"

    cases = store.list_cases("run-1")
    assert cases[0]["case_id"] == "case-1"
    assert cases[0]["tokens"] == 100

    history = store.history("regression")
    assert [run["run_id"] for run in history] == ["run-1"]


def test_store_persists_steps_and_analyzes_failed_node(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_EVAL_DB_PATH", str(tmp_path / "eval.db"))
    store.init_db()
    store.save_run(
        SuiteResult(
            suite="ride-py:sql_agent",
            run_id="run-fail",
            started_at="2026-12-05T10:00:00",
            finished_at="2026-12-05T10:00:01",
            metrics={"pass_rate": 0.0, "passed": 0, "total": 1},
            meta={"source": "test"},
            cases=[
                CaseResult(
                    case_id="case-fail",
                    passed=False,
                    failure_type="error",
                    detail="执行失败",
                    steps=[
                        {"name": "semantic_parse", "status": "ok", "duration_ms": 10},
                        {"name": "sql_execute", "status": "error", "duration_ms": 3, "error": "no such table"},
                    ],
                )
            ],
        )
    )

    cases = store.list_cases("run-fail")
    assert cases[0]["steps"][1]["name"] == "sql_execute"

    from eval_center.analysis_agent import analyze

    report = analyze("run-fail", use_llm=False)
    assert report["node_findings"][0]["node"] == "sql_execute"
    assert report["node_findings"][0]["failures"] == 1
    assert report["failure_groups"][0]["examples"][0]["failed_node"] == "sql_execute"


def test_baseline_compare(tmp_path):
    path = tmp_path / "baseline.json"
    baseline.save({"regression": {"pass_rate": 0.8, "latency.p95_ms": 2000}}, path)

    rows = {row["metric"]: row for row in baseline.compare(
        "regression", {"pass_rate": 0.9, "latency.p95_ms": 1500}, path
    )}
    assert rows["pass_rate"]["status"] == "improved"
    assert rows["latency.p95_ms"]["status"] == "improved"

    problems = baseline.check_gate(
        "regression", {"pass_rate": 0.7, "latency.p95_ms": 2500}, path=path
    )
    assert len(problems) == 2


def test_trace_persists_across_store_instances(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_TRACE_DB_PATH", str(tmp_path / "trace.db"))
    from observability.trace import TraceStore

    first = TraceStore()
    first.add("session-1", "intent", {"intent": "refund_request"})
    first.add("session-1", "tool_started", {"tool_name": "lookup_coupon"})

    # 模拟进程重启：新实例内存为空，但仍能回放落盘事件。
    second = TraceStore()
    events = second.get("session-1")
    assert [event["event_type"] for event in events] == ["intent", "tool_started"]
    assert "session-1" in second.list_sessions()


def test_nodes_from_step_stats_marks_not_reached():
    from eval_center.collectors import _nodes_from_step_stats

    nodes = [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}]
    result = _nodes_from_step_stats(nodes, {"a": {"runs": 2, "failures": 1, "duration_ms": 5.0}})
    assert result[0]["status"] == "warn"
    assert result[0]["events"] == 2
    assert result[1]["status"] == "not_reached"


def test_pricing_estimates_from_split_tokens(monkeypatch):
    from eval_center import pricing

    monkeypatch.setenv("EVAL_INPUT_PRICE_PER_1K", "1.0")
    monkeypatch.setenv("EVAL_OUTPUT_PRICE_PER_1K", "2.0")
    assert pricing.estimate_cost_cny(1000, 500) == 2.0
    assert pricing.estimate_cost_cny(0, 0, 1000) == 1.0
    assert pricing.estimate_cost_cny(0, 0) == 0.0


def test_collectors_mark_evidence_levels():
    from eval_center.collectors import build_payload

    payload = build_payload()
    agents = {agent["id"]: agent for project in payload["projects"] for agent in project["agents"]}
    assert agents["customer_service"]["evidence"] == "trace"
    assert agents["analysis_agent"]["evidence"] == "trace"
    # single_agent 现在有真实模型执行报告与节点 steps，不再是静态占位。
    assert agents["single_agent"]["evidence"] == "trace"
    # nl2sql_semantic 已给语义工作流补上节点级 steps，不再按通过率推断。
    assert agents["nl2sql_semantic"]["evidence"] == "trace"
    # 数据平台 / 评测中台没有 Agent 节点树，证据来自实际执行的规则自检。
    assert agents["data_quality"]["evidence"] == "check"
    assert agents["selfcheck"]["evidence"] == "check"
    for agent in agents.values():
        assert agent["evidence"] in {"trace", "check", "artifact", "static"}
        assert all(node.get("evidence") == agent["evidence"] for node in agent["nodes"])


def test_bad_case_store_dedup_and_promote(tmp_path, monkeypatch):
    from eval_center import badcases, store

    db = tmp_path / "eval_center.db"
    store.init_db(db)
    first = store.upsert_bad_case(
        {"question": "我要退款", "failure_type": "tool_error", "node": "tool", "detail": "first"},
        path=db,
    )
    second = store.upsert_bad_case(
        {"question": "我要退款", "failure_type": "tool_error", "node": "tool", "detail": "second"},
        path=db,
    )
    assert first == second
    rows = store.list_bad_cases(path=db)
    assert len(rows) == 1
    assert rows[0]["detail"] == "second"

    online = tmp_path / "online_cases.yml"
    monkeypatch.setattr(badcases, "ONLINE_CASES_PATH", online)
    case_id = badcases.promote(first, intent="refund_request", action="ask_clarification", path=db)
    assert case_id.startswith("online-")
    assert online.exists()
    assert store.get_bad_case(first, path=db)["status"] == "promoted"


def test_collect_bad_cases_from_trace_events(tmp_path):
    from eval_center import badcases, store

    db = tmp_path / "eval_center.db"
    store.init_db(db)
    connection = store.connect(db)
    try:
        connection.execute(
            "INSERT INTO trace_events(session_id, event_type, timestamp, data_json) VALUES (?,?,?,?)",
            ("online-1", "intent", "2026-12-05T10:00:00",
             '{"user_message":"帮我查下卡券","classified_intent":"order_query"}'),
        )
        connection.execute(
            "INSERT INTO trace_events(session_id, event_type, timestamp, data_json) VALUES (?,?,?,?)",
            ("online-1", "tool_finished", "2026-12-05T10:00:01",
             '{"tool_name":"get_coupon_status","status":"error","error":"timeout"}'),
        )
        connection.commit()
    finally:
        connection.close()

    count = badcases.collect_from_traces(path=db)
    assert count == 1
    rows = store.list_bad_cases(path=db)
    assert rows[0]["question"] == "帮我查下卡券"
    assert rows[0]["failure_type"] == "tool_error"


def test_load_eval_cases_merges_online(tmp_path, monkeypatch):
    from evals import runner

    base = tmp_path / "cases.yml"
    base.write_text(
        "cases:\n  - case_id: base\n    user_message: hello\n    expected_intent: general_chat\n",
        encoding="utf-8",
    )
    online = tmp_path / "online_cases.yml"
    online.write_text(
        "cases:\n  - case_id: online-1\n    user_message: 退款\n"
        "    expected_intent: refund_request\n    expected_next_action: ask_clarification\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(runner, "DEFAULT_ONLINE_CASES_PATH", str(online))
    cases = runner.load_eval_cases(str(base))
    assert {case.case_id for case in cases} == {"base", "online-1"}


def test_render_dashboard_contains_data(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_EVAL_DB_PATH", str(tmp_path / "eval.db"))
    store.init_db()
    store.save_run(_suite_result())

    from eval_center import render_dashboard

    output = render_dashboard.render(tmp_path / "dashboard.html")
    html = output.read_text(encoding="utf-8")
    assert "跨项目 Agent 评测中台" in html
    assert "driver-coupon-refund-agent" in html
    assert "ride-nl2sql-python" in html
    assert (tmp_path / "index.html").exists()
