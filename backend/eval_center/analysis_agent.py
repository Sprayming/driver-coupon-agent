"""评测分析 Agent：读一次运行的失败用例与 trace，产出归因与修复建议。

用法（backend 目录）：
    ../.venv/bin/python -m eval_center.analysis_agent --latest
    ../.venv/bin/python -m eval_center.analysis_agent --run <run_id> --no-llm
"""

from __future__ import annotations

import argparse
import html
import json
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from . import store

REPORTS_DIR = Path(__file__).resolve().parent / "reports"

FAILURE_HINTS: dict[str, tuple[str, str]] = {
    "intent_mismatch": (
        "意图识别偏差",
        "检查规则词表与语义分类阈值，补充该问法的训练样本",
    ),
    "clarification_missing": (
        "澄清动作缺失",
        "检查澄清规划触发条件与必填参数判定",
    ),
    "wrong_next_action": (
        "下一步动作错误",
        "核对 next_action 与工具契约",
    ),
    "next_action": (
        "下一步动作与预期不符",
        "检查 intent→action 路由、澄清触发条件与工具契约",
    ),
    "order_query_unknown": (
        "订单查询被识别为 unknown",
        "补订单查询关键词与槽位抽取",
    ),
    "tool_error": (
        "工具调用异常",
        "查看 trace 中的工具返回与异常栈",
    ),
    "cost": (
        "成本超阈值",
        "压缩 system prompt 或减少检索片段",
    ),
    "latency": (
        "延迟超阈值",
        "拆解检索/重排/LLM 各段耗时",
    ),
    "low_recall": (
        "召回不足",
        "补知识库切片或调整 top_k",
    ),
    "unknown": (
        "未分类失败",
        "结合 trace 与日志进一步定位",
    ),
}


def _llm_config() -> dict[str, Any]:
    try:
        from config.settings import load_course_env

        load_course_env()
    except Exception:
        pass
    key = (os.getenv("AGENT_OPENAI_API_KEY") or "").strip()
    return {
        "api_key": key,
        "base_url": (
            os.getenv("AGENT_OPENAI_BASE_URL") or "https://api.siliconflow.cn/v1"
        ).rstrip("/"),
        "model": (
            os.getenv("AGENT_OPENAI_MODEL")
            or os.getenv("AGENT_CLASSIFIER_MODEL")
            or "Qwen/Qwen3-8B"
        ),
        "available": bool(key)
        and key not in {"你的模型平台 Key", "your-api-key", "YOUR_API_KEY"},
    }


def _trace_samples(failed: list[dict], limit: int) -> list[dict]:
    samples = []
    for case in failed[:limit]:
        session_id = (case.get("output") or {}).get("session_id")
        if not session_id:
            continue
        try:
            events = store.get_trace_events(session_id)
        except Exception:
            continue
        samples.append(
            {
                "case_id": case["case_id"],
                "session_id": session_id,
                "event_types": [event["event_type"] for event in events],
                "events": events[:20],
            }
        )
    return samples


def _failing_checks(case: dict) -> list[str]:
    return [
        check.get("name") or check.get("check") or "?"
        for check in (case.get("checks") or [])
        if not check.get("passed")
    ]


_FAILED_STATUSES = {"error", "failed", "blocked"}


def _node_finding(case: dict) -> dict[str, Any] | None:
    """从节点级 steps 里定位失败节点；没有 error 时退化为最后一个节点。"""

    steps = case.get("steps") or []
    if not steps:
        return None
    index = len(steps) - 1
    for position in range(len(steps) - 1, -1, -1):
        if str(steps[position].get("status") or "").lower() in _FAILED_STATUSES:
            index = position
            break
    step = steps[index]
    return {
        "node": step.get("name") or step.get("node") or "?",
        "status": step.get("status") or "ok",
        "error": step.get("error") or "",
        "duration_ms": round(float(step.get("duration_ms") or 0), 2),
        "stage": step.get("stage") or "",
        "previous_node": steps[index - 1].get("name") if index > 0 else "",
        "next_node": steps[index + 1].get("name") if index + 1 < len(steps) else "",
        "total_steps": len(steps),
    }


def _aggregate_nodes(failed: list[dict]) -> list[dict[str, Any]]:
    """按失败节点聚合，给出每个节点的失败次数和代表用例。"""

    buckets: dict[str, dict[str, Any]] = {}
    for case in failed:
        finding = _node_finding(case)
        if not finding:
            continue
        entry = buckets.setdefault(
            finding["node"],
            {
                "node": finding["node"],
                "failures": 0,
                "cases": [],
                "last_error": "",
                "avg_duration_ms": 0.0,
            },
        )
        entry["failures"] += 1
        entry["cases"].append(case["case_id"])
        entry["last_error"] = finding["error"] or entry["last_error"]
        entry["avg_duration_ms"] += finding["duration_ms"]
    findings = []
    for entry in buckets.values():
        entry["avg_duration_ms"] = round(entry["avg_duration_ms"] / entry["failures"], 2)
        findings.append(entry)
    return sorted(findings, key=lambda item: (-item["failures"], item["node"]))


def _llm_enrich(report: dict) -> None:
    cfg = _llm_config()
    if not cfg["available"]:
        raise RuntimeError("未配置 AGENT_OPENAI_API_KEY")

    import httpx

    groups = [
        {
            "failure_type": group["failure_type"],
            "count": group["count"],
            "examples": group["examples"][:2],
        }
        for group in report["failure_groups"]
    ]
    messages = [
        {
            "role": "system",
            "content": (
                "你是 Agent 评测分析助手。根据失败用例数据和失败节点分布，输出严格 JSON："
                '{"summary":"一句话描述主要原因，不要写失败条数（条数由系统统计）",'
                '"failure_groups":[{"failure_type":"...","likely_cause":"...",'
                '"suggested_fix":"..."}],'
                '"actions":["可执行的下一步"]}。'
                "likely_cause 要尽量指出失败发生在哪个节点；不要编造数据。"
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "suite": report["suite"],
                    "pass_rate": report["pass_rate"],
                    "failure_count": report["failure_count"],
                    "groups": groups,
                    "node_findings": report.get("node_findings", [])[:5],
                    "trace_samples": report.get("trace_samples", [])[:2],
                },
                ensure_ascii=False,
            )[:8000],
        },
    ]
    payload: dict[str, Any] = {
        "model": cfg["model"],
        "messages": messages,
        "temperature": 0,
        "max_tokens": 900,
    }
    if "siliconflow.cn" in cfg["base_url"]:
        payload["enable_thinking"] = False
    response = httpx.post(
        f"{cfg['base_url']}/chat/completions",
        headers={
            "Authorization": f"Bearer {cfg['api_key']}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        lines = content.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        content = "\n".join(lines).strip()
    data = json.loads(content)

    # summary 用确定性统计生成，避免模型把失败条数说错；模型结论单独放 insight。
    report["llm_insight"] = data.get("summary") or ""
    report["actions"] = data.get("actions") or report["actions"]
    by_type = {item.get("failure_type"): item for item in data.get("failure_groups", [])}
    for group in report["failure_groups"]:
        hint = by_type.get(group["failure_type"])
        if hint:
            group["likely_cause"] = hint.get("likely_cause") or group["likely_cause"]
            group["suggested_fix"] = hint.get("suggested_fix") or group["suggested_fix"]
    report["llm_model"] = cfg["model"]


def _fallback_summary(report: dict) -> str:
    if not report["failure_count"]:
        return (
            f"{report['suite']} 全部通过"
            f"（{report.get('passed')}/{report.get('total')}）。"
        )
    top = report["failure_groups"][0]
    node = (report.get("node_findings") or [{}])[0].get("node")
    node_hint = f"，最集中的失败节点是 {node}" if node else ""
    return (
        f"{report['suite']} 通过率 {report.get('pass_rate') or 0:.1%}，"
        f"失败 {report['failure_count']} 条；"
        f"主要集中在 {top['failure_type']}（{top['count']} 条）{node_hint}。"
    )


def _fallback_actions(report: dict) -> list[str]:
    actions = [
        f"{finding['node']} 节点失败 {finding['failures']} 条，先查该节点的输入、异常与耗时"
        for finding in (report.get("node_findings") or [])[:2]
    ]
    actions.extend(
        f"{group['failure_type']}：{group['suggested_fix']}"
        for group in report["failure_groups"][:3]
    )
    return actions or ["保持现有基线，继续观察下一次运行。"]


def analyze(
    run_id: str | None = None,
    suite: str = "regression",
    use_llm: bool = True,
    trace_limit: int = 3,
) -> dict:
    run = store.get_run(run_id) if run_id else store.latest_run(suite)
    if not run:
        raise SystemExit(f"没有找到运行记录：{run_id or suite}")

    cases = store.list_cases(run["run_id"])
    failed = [case for case in cases if not case["passed"]]

    groups: dict[str, list[dict]] = defaultdict(list)
    for case in failed:
        groups[case.get("failure_type") or "unknown"].append(case)

    failure_groups = []
    for failure_type, items in sorted(
        groups.items(), key=lambda pair: (-len(pair[1]), pair[0])
    ):
        cause, fix = FAILURE_HINTS.get(failure_type, FAILURE_HINTS["unknown"])
        examples = []
        for case in items[:3]:
            output = case.get("output") or {}
            finding = _node_finding(case)
            examples.append(
                {
                    "case_id": case["case_id"],
                    "detail": case.get("detail"),
                    "expected_intent": output.get("expected_intent"),
                    "actual_intent": output.get("actual_intent"),
                    "expected_next_action": output.get("expected_next_action"),
                    "actual_next_action": output.get("actual_next_action"),
                    "session_id": output.get("session_id"),
                    "failing_checks": _failing_checks(case),
                    "failed_node": (finding or {}).get("node"),
                    "node_status": (finding or {}).get("status"),
                    "node_error": (finding or {}).get("error"),
                }
            )
        failure_groups.append(
            {
                "failure_type": failure_type,
                "count": len(items),
                "cases": [case["case_id"] for case in items],
                "examples": examples,
                "likely_cause": cause,
                "suggested_fix": fix,
            }
        )

    metrics = run.get("metrics") or {}
    report = {
        "run_id": run["run_id"],
        "suite": run["suite"],
        "finished_at": run["finished_at"],
        "pass_rate": metrics.get("pass_rate"),
        "passed": metrics.get("passed"),
        "total": metrics.get("total"),
        "failure_count": len(failed),
        "failure_groups": failure_groups,
        "node_findings": _aggregate_nodes(failed),
        "trace_samples": _trace_samples(failed, trace_limit),
        "summary": "",
        "actions": [],
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }

    if use_llm and failed:
        try:
            _llm_enrich(report)
        except Exception as exc:
            report["llm_error"] = str(exc)

    if not report["summary"]:
        report["summary"] = _fallback_summary(report)
    if not report["actions"]:
        report["actions"] = _fallback_actions(report)
    return report


def format_text(report: dict) -> str:
    lines = [
        f"评测分析 · {report['suite']} · {report['run_id']}",
        f"通过率 {report.get('pass_rate')} "
        f"（{report.get('passed')}/{report.get('total')}）  "
        f"失败 {report['failure_count']} 条",
        f"结论：{report['summary']}",
    ]
    if report.get("llm_insight"):
        lines.append(f"分析：{report['llm_insight']}")
    if report.get("node_findings"):
        lines.append("失败节点：")
        for finding in report["node_findings"]:
            error = f" | {finding['last_error']}" if finding.get("last_error") else ""
            lines.append(
                f"  - {finding['node']} × {finding['failures']}"
                f"（平均 {finding['avg_duration_ms']}ms{error}）"
            )
    lines.append("")
    for group in report["failure_groups"]:
        lines.append(f"- {group['failure_type']} × {group['count']}")
        lines.append(f"  可能原因：{group['likely_cause']}")
        lines.append(f"  修复建议：{group['suggested_fix']}")
        for example in group["examples"][:2]:
            node = example.get("failed_node")
            node_text = f" | 节点 {node}" if node else ""
            lines.append(
                f"  例：{example['case_id']} | {example.get('detail') or ''}{node_text}"
            )
    lines.append("")
    lines.append("下一步：")
    lines.extend(f"  - {action}" for action in report["actions"])
    if report.get("llm_error"):
        lines.append(f"  （LLM 未启用：{report['llm_error']}）")
    return "\n".join(lines)


def _render_html(report: dict) -> str:
    esc = html.escape

    groups_html = ""
    for group in report["failure_groups"]:
        examples = "".join(
            f"<tr><td class='mono'>{esc(str(ex.get('case_id')))}</td>"
            f"<td>{esc(str(ex.get('detail') or ''))}</td>"
            f"<td class='mono'>{esc(str(ex.get('failed_node') or ''))}</td>"
            f"<td class='mono'>{esc(', '.join(ex.get('failing_checks') or []))}</td></tr>"
            for ex in group["examples"]
        )
        groups_html += f"""
        <section class="card">
          <div class="row">
            <h3>{esc(group['failure_type'])}</h3>
            <span class="badge">{group['count']} 条</span>
          </div>
          <p><b>可能原因：</b>{esc(group['likely_cause'])}</p>
          <p><b>修复建议：</b>{esc(group['suggested_fix'])}</p>
          <table><thead><tr><th>用例</th><th>详情</th><th>失败节点</th><th>失败检查</th></tr></thead>
          <tbody>{examples}</tbody></table>
        </section>"""

    nodes_html = ""
    if report.get("node_findings"):
        rows = "".join(
            f"<tr><td class='mono'>{esc(finding['node'])}</td>"
            f"<td>{finding['failures']}</td>"
            f"<td>{finding['avg_duration_ms']}ms</td>"
            f"<td>{esc(finding.get('last_error') or '')}</td></tr>"
            for finding in report["node_findings"]
        )
        nodes_html = f"""
        <section class="card">
          <div class="row"><h3>失败节点分布</h3>
          <span class="badge">{len(report['node_findings'])} 个节点</span></div>
          <table><thead><tr><th>节点</th><th>失败数</th><th>平均耗时</th><th>最近错误</th></tr></thead>
          <tbody>{rows}</tbody></table>
        </section>"""

    actions_html = "".join(f"<li>{esc(str(a))}</li>" for a in report["actions"])
    traces_html = "".join(
        f"<li class='mono'>{esc(s['case_id'])}："
        f"{esc(' → '.join(s['event_types']))}</li>"
        for s in report.get("trace_samples", [])
    )
    rate = report.get("pass_rate")
    rate_text = f"{rate:.1%}" if isinstance(rate, (int, float)) else "—"

    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>评测分析 · {esc(report['run_id'])}</title>
<style>
:root{{--bg:#0b0f14;--surface:#121820;--surface2:#1a2230;--border:#243040;
--text:#e6edf3;--muted:#8b98a9;--brand:#3ddc97;--amber:#f0b429;--blue:#4aa8ff}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--text);
font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:28px 20px 60px}}
h1{{margin:0 0 6px;font-size:24px}}
.sub{{color:var(--muted);font-size:13px;margin-bottom:20px}}
.kpis{{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:20px}}
.kpi{{background:var(--surface);border:1px solid var(--border);
border-radius:10px;padding:14px 18px;min-width:150px}}
.kpi .v{{font-size:22px;font-weight:700;color:var(--brand)}}
.kpi .k{{color:var(--muted);font-size:12px}}
.card{{background:var(--surface);border:1px solid var(--border);
border-radius:10px;padding:16px 18px;margin-bottom:14px}}
.card h3{{margin:0;font-size:15px}}
.row{{display:flex;align-items:center;justify-content:space-between;gap:12px}}
.badge{{background:var(--surface2);border:1px solid var(--border);
border-radius:999px;padding:2px 10px;color:var(--amber);font-size:12px}}
table{{width:100%;border-collapse:collapse;margin-top:10px;font-size:12px}}
th,td{{text-align:left;padding:7px 8px;border-bottom:1px solid var(--border)}}
th{{color:var(--muted);font-weight:500}}
.mono{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}}
ul{{margin:6px 0 0 18px;padding:0}}
a{{color:var(--blue);text-decoration:none}}
.footer{{color:var(--muted);font-size:12px;margin-top:24px}}
</style></head><body><main>
<h1>评测分析 · {esc(report['suite'])}</h1>
<div class="sub">run {esc(report['run_id'])} · 完成于 {esc(report['finished_at'])}
 · 生成于 {esc(report['generated_at'])}
 · <a href="latest.html">返回评测看板</a></div>
<div class="kpis">
  <div class="kpi"><div class="v">{rate_text}</div><div class="k">通过率</div></div>
  <div class="kpi"><div class="v">{report.get('passed')}/{report.get('total')}</div>
    <div class="k">通过 / 总数</div></div>
  <div class="kpi"><div class="v">{report['failure_count']}</div><div class="k">失败用例</div></div>
</div>
<section class="card"><h3>总体结论</h3><p>{esc(report['summary'])}</p>
{f"<p><b>Agent 分析：</b>{esc(report['llm_insight'])}</p>" if report.get('llm_insight') else ""}</section>
{nodes_html}
{groups_html}
<section class="card"><h3>下一步</h3><ul>{actions_html}</ul></section>
<section class="card"><h3>Trace 采样</h3>
<ul>{traces_html or '<li class="mono">没有可用的 trace</li>'}</ul></section>
<div class="footer">分析模型：{esc(report.get('llm_model') or '规则降级')}</div>
</main></body></html>"""


def write_html(report: dict) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    content = _render_html(report)
    target = REPORTS_DIR / f"analysis_{report['run_id']}.html"
    target.write_text(content, encoding="utf-8")
    (REPORTS_DIR / "analysis_latest.html").write_text(content, encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="评测分析 Agent")
    parser.add_argument("--run", help="run_id")
    parser.add_argument(
        "--latest",
        action="store_true",
        help="分析该 suite 最新一次运行（默认行为）",
    )
    parser.add_argument("--suite", default="regression")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--no-html", action="store_true")
    args = parser.parse_args(argv)

    store.init_db()
    report = analyze(args.run, args.suite, use_llm=not args.no_llm)
    if not args.no_html:
        report["report_path"] = str(write_html(report))
        if not args.json:
            print(f"分析报告: {report['report_path']}")
    print(
        json.dumps(report, ensure_ascii=False, indent=2)
        if args.json
        else format_text(report)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
