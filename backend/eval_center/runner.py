"""三类评测 suite 的统一运行器。

每个 suite 都复用项目里已有的评测脚本（不复制判定逻辑），只做三件事：
1. 计时、收集成本 / token / trace
2. 把结果转换成统一的 CaseResult
3. 汇总指标并写入 SQLite
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from datetime import datetime
from typing import Any

from . import store
from .logging_capture import setup_file_logging
from .metrics import latency_summary, mean, safe_div
from .schema import CaseResult, SuiteResult

# 默认三组对照：纯规则基线 → 纯 LLM 上限 → hybrid（线上落地方案）。
# jev 需要独立的 TYPESAFE_API_KEY，不在默认列表，用 --providers 显式开启。
DEFAULT_PROVIDERS = ("rules", "llm", "hybrid")
logger = logging.getLogger("eval_center.runner")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _check(name: str, passed: bool, detail: str = "") -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


def _pass_rate(passed: int, total: int) -> float:
    return round(safe_div(passed, total), 4)


def _tokens(cost: Any) -> int:
    return int(getattr(cost, "total_tokens", 0) or 0)


def _cost(cost: Any) -> float:
    return float(getattr(cost, "estimated_total_cost_cny", 0.0) or 0.0)


# ===========================================================================
# 1. 端到端回归
# ===========================================================================


def run_regression(
    repeat: int = 1, cases_path: str | None = None
) -> SuiteResult:
    """调用真实 CustomerServiceAgent 跑 cases.yml。"""

    setup_file_logging()
    from agents.customer_service_agent import CustomerServiceAgent
    from api.schemas import ChatRequest
    from evals.runner import _response_next_action, load_eval_cases
    from observability.trace import get_trace_store

    run_id = uuid.uuid4().hex
    started_at = _now()
    started = time.perf_counter()

    agent = CustomerServiceAgent()
    cases = load_eval_cases(cases_path)
    trace_store = get_trace_store()
    logger.info("回归开始: %d 条用例, repeat=%d", len(cases), max(1, repeat))

    results: list[CaseResult] = []
    for case in cases:
        attempts: list[dict[str, Any]] = []
        for index in range(max(1, repeat)):
            session_id = f"evalcenter-{run_id[:8]}-{case.case_id}-{index}"
            attempt_started = time.perf_counter()
            try:
                response = agent.chat(
                    ChatRequest(
                        session_id=session_id,
                        runtime_user_id="eval-driver",
                        user_message=case.user_message,
                        runtime_context=case.runtime_context,
                    )
                )
                latency_ms = (time.perf_counter() - attempt_started) * 1000
                actual_intent = str(response.intent)
                actual_next_action = _response_next_action(response)
                cost = response.cost_summary
                events = trace_store.get(session_id)

                checks = [
                    _check(
                        "intent",
                        actual_intent == case.expected_intent,
                        f"expected={case.expected_intent}, actual={actual_intent}",
                    ),
                    _check(
                        "next_action",
                        not case.expected_next_action
                        or actual_next_action == case.expected_next_action,
                        f"expected={case.expected_next_action}, actual={actual_next_action}",
                    ),
                    _check(
                        "cost_summary",
                        cost is not None,
                        f"tokens={_tokens(cost)}, cost={_cost(cost)}",
                    ),
                    _check("trace_events", len(events) > 0, f"events={len(events)}"),
                ]
                failure_type = next(
                    (check["name"] for check in checks if not check["passed"]), "ok"
                )
                attempts.append(
                    {
                        "passed": failure_type == "ok",
                        "failure_type": failure_type,
                        "latency_ms": round(latency_ms, 2),
                        "tokens": _tokens(cost),
                        "cost_cny": _cost(cost),
                        "session_id": session_id,
                        "actual_intent": actual_intent,
                        "actual_next_action": actual_next_action,
                        "trace_events": len(events),
                        "checks": checks,
                        "detail": next(
                            (c["detail"] for c in checks if not c["passed"]), ""
                        ),
                    }
                )
            except Exception as exc:  # noqa: BLE001 —— 单条异常也是评测结果
                attempts.append(
                    {
                        "passed": False,
                        "failure_type": "runtime_error",
                        "latency_ms": round((time.perf_counter() - attempt_started) * 1000, 2),
                        "tokens": 0,
                        "cost_cny": 0.0,
                        "session_id": session_id,
                        "actual_intent": "error",
                        "actual_next_action": None,
                        "trace_events": len(trace_store.get(session_id)),
                        "checks": [_check("runtime", False, f"{type(exc).__name__}: {exc}")],
                        "detail": f"{type(exc).__name__}: {str(exc)[:200]}",
                    }
                )

        passed_runs = sum(1 for attempt in attempts if attempt["passed"])
        last = attempts[-1]
        if last["passed"]:
            logger.info(
                "回归用例通过: %s intent=%s latency=%.1fms tokens=%d",
                case.case_id,
                last["actual_intent"],
                last["latency_ms"],
                last["tokens"],
            )
        else:
            logger.warning(
                "回归用例失败: %s failure=%s detail=%s",
                case.case_id,
                last["failure_type"],
                last["detail"],
            )
        results.append(
            CaseResult(
                case_id=case.case_id,
                passed=passed_runs == len(attempts),
                latency_ms=mean([attempt["latency_ms"] for attempt in attempts]) or 0.0,
                tokens=int(mean([attempt["tokens"] for attempt in attempts]) or 0),
                cost_cny=round(sum(attempt["cost_cny"] for attempt in attempts), 6),
                failure_type=next(
                    (a["failure_type"] for a in attempts if a["failure_type"] != "ok"),
                    "ok",
                ),
                detail=last["detail"],
                output={
                    "user_message": case.user_message,
                    "expected_intent": case.expected_intent,
                    "expected_next_action": case.expected_next_action,
                    "actual_intent": last["actual_intent"],
                    "actual_next_action": last["actual_next_action"],
                    "session_id": last["session_id"],
                    "trace_events": last["trace_events"],
                },
                checks=last["checks"],
            )
        )

    total = len(results)
    passed = sum(1 for result in results if result.passed)
    errors = sum(1 for result in results if result.failure_type == "runtime_error")
    latencies = [result.latency_ms for result in results]
    metrics = {
        "pass_rate": _pass_rate(passed, total),
        "passed": passed,
        "failed": total - passed,
        "total": total,
        "error_rate": _pass_rate(errors, total),
        **{f"latency.{key}": value for key, value in latency_summary(latencies).items()},
        "avg_tokens": mean([float(result.tokens) for result in results]),
        "total_cost_cny": round(sum(result.cost_cny for result in results), 6),
        "avg_cost_cny": mean([result.cost_cny for result in results]),
        "trace_events_avg": mean(
            [float(result.output.get("trace_events", 0)) for result in results]
        ),
    }
    logger.info(
        "回归完成: 通过率 %.1f%% (%d/%d), P95=%sms, 成本=¥%s",
        metrics["pass_rate"] * 100,
        passed,
        total,
        metrics["latency.p95_ms"],
        metrics["total_cost_cny"],
    )
    return SuiteResult(
        suite="regression",
        run_id=run_id,
        started_at=started_at,
        finished_at=_now(),
        metrics=metrics,
        meta={
            "source": cases_path or "evals/cases.yml",
            "agent": "CustomerServiceAgent",
            "repeat": max(1, repeat),
            "elapsed_s": round(time.perf_counter() - started, 2),
            "model": os.getenv("AGENT_OPENAI_MODEL", "未配置"),
        },
        cases=results,
    )


# ===========================================================================
# 2. 意图 A/B 对照
# ===========================================================================


def run_intent_bakeoff(
    providers: list[str] | None = None,
    model: str | None = None,
    cases_path: str | None = None,
) -> SuiteResult:
    setup_file_logging()
    from evals import intent_bakeoff as bakeoff

    run_id = uuid.uuid4().hex
    started_at = _now()
    started = time.perf_counter()

    version, sha256, cases = bakeoff.load_dataset(cases_path)
    selected = providers or list(DEFAULT_PROVIDERS)
    logger.info(
        "意图 A/B 开始: %d 条样本, providers=%s", len(cases), ",".join(selected)
    )
    runners = {
        "rules": bakeoff.run_rules,
        "hybrid": bakeoff.run_hybrid,
        "llm": bakeoff.run_llm,
        "jev": bakeoff.run_jev,
    }

    provider_metrics: dict[str, Any] = {}
    results: list[CaseResult] = []
    for name in selected:
        if name not in runners:
            raise KeyError(f"未知 provider: {name}")
        runner = runners[name]
        kwargs: dict[str, Any] = {}
        if name in {"hybrid", "llm"} and model:
            kwargs["model"] = model
        report = runner(cases, **kwargs)
        if not report.predictions:
            provider_metrics[name] = {
                "status": report.status,
                "total": 0,
                "accuracy": None,
                "macro_f1": None,
            }
            continue

        computed = bakeoff.compute_metrics(cases, report)
        provider_metrics[name] = {
            "status": report.status,
            "total": computed["total"],
            "valid_total": computed["valid_total"],
            "error_count": computed["error_count"],
            "error_rate": computed["error_rate"],
            "accuracy": computed["accuracy"],
            "accuracy_all": computed["accuracy_all"],
            "macro_f1": computed["macro_f1"],
            "latency": computed["latency"],
        }
        for case in cases:
            prediction = report.predictions.get(case.case_id)
            if prediction is None:
                continue
            passed = not prediction.error and prediction.intent == case.expected_intent
            failure_type = (
                "runtime_error" if prediction.error
                else ("wrong_intent" if not passed else "ok")
            )
            results.append(
                CaseResult(
                    case_id=f"{name}/{case.case_id}",
                    passed=passed,
                    latency_ms=round(prediction.latency_ms, 2),
                    failure_type=failure_type,
                    detail=prediction.error
                    or (
                        ""
                        if passed
                        else f"expected={case.expected_intent}, actual={prediction.intent}"
                    ),
                    output={
                        "provider": name,
                        "user_message": case.user_message,
                        "expected": case.expected_intent,
                        "actual": prediction.intent,
                        "tags": case.tags,
                    },
                    checks=[
                        _check(
                            "intent",
                            passed,
                            f"expected={case.expected_intent}, actual={prediction.intent}",
                        )
                    ],
                )
            )

    metrics = {
        "providers": provider_metrics,
        "dataset": {"version": version, "sha256": sha256, "cases": len(cases)},
    }
    for name, entry in provider_metrics.items():
        if entry.get("total"):
            logger.info(
                "A/B 结果: %s accuracy=%.2f%% macro_f1=%.4f error=%d",
                name,
                (entry.get("accuracy") or 0) * 100,
                entry.get("macro_f1") or 0,
                entry.get("error_count") or 0,
            )
        else:
            logger.warning("A/B 跳过: %s status=%s", name, entry.get("status"))
    return SuiteResult(
        suite="intent_bakeoff",
        run_id=run_id,
        started_at=started_at,
        finished_at=_now(),
        metrics=metrics,
        meta={
            "source": cases_path or "evals/intent_cases.yml",
            "providers": selected,
            "llm_model": model or os.getenv("AGENT_CLASSIFIER_MODEL"),
            "dataset_version": version,
            "dataset_sha256": sha256,
            "elapsed_s": round(time.perf_counter() - started, 2),
        },
        cases=results,
    )


# ===========================================================================
# 3. 检索消融
# ===========================================================================


def run_retrieval_ablation() -> SuiteResult:
    setup_file_logging()
    from evals import retrieval_ablation as ablation

    run_id = uuid.uuid4().hex
    started_at = _now()
    started = time.perf_counter()

    cases = ablation.load_cases()
    logger.info("检索消融开始: %d 条样本, %d 个配置", len(cases), len(ablation.CONFIGS))
    config_metrics: dict[str, Any] = {}
    results: list[CaseResult] = []

    for name, flags in ablation.CONFIGS:
        hit_total = 0
        mrr_total = 0.0
        latencies: list[float] = []
        for case in cases:
            case_started = time.perf_counter()
            hits = ablation.retrieve(case, **flags)
            latencies.append((time.perf_counter() - case_started) * 1000)
            hit_at_2, mrr = ablation.score(hits, case["expected_chunk_ids"])
            hit_total += int(hit_at_2)
            mrr_total += mrr
        count = len(cases)
        hit_at_2 = round(safe_div(hit_total, count), 4)
        mrr_at_8 = round(safe_div(mrr_total, count), 4)
        config_metrics[name] = {
            "hit_at_2": hit_at_2,
            "mrr_at_8": mrr_at_8,
            "cases": count,
            "avg_ms": mean(latencies),
        }
        results.append(
            CaseResult(
                case_id=name,
                passed=hit_at_2 >= 0.5,
                latency_ms=mean(latencies) or 0.0,
                failure_type="ok" if hit_at_2 >= 0.5 else "low_recall",
                detail=f"hit@2={hit_at_2:.2%}, MRR@8={mrr_at_8:.3f}",
                output={
                    "config": name,
                    "flags": flags,
                    "hit_at_2": hit_at_2,
                    "mrr_at_8": mrr_at_8,
                    "cases": count,
                },
                checks=[
                    _check("hit_at_2_ge_50%", hit_at_2 >= 0.5, f"hit@2={hit_at_2}"),
                ],
            )
        )

    metrics = {"configs": config_metrics, "cases": len(cases)}
    logger.info(
        "检索消融完成: full hit@2=%.1f%%, MRR@8=%.3f",
        (config_metrics.get("full", {}).get("hit_at_2") or 0) * 100,
        config_metrics.get("full", {}).get("mrr_at_8") or 0,
    )
    return SuiteResult(
        suite="retrieval_ablation",
        run_id=run_id,
        started_at=started_at,
        finished_at=_now(),
        metrics=metrics,
        meta={
            "source": "rag_ablation_cases.json",
            "configs": [name for name, _ in ablation.CONFIGS],
            "elapsed_s": round(time.perf_counter() - started, 2),
        },
        cases=results,
    )


# ===========================================================================
# 统一入口
# ===========================================================================

RUNNERS = {
    "regression": run_regression,
    "intent_bakeoff": run_intent_bakeoff,
    "retrieval_ablation": run_retrieval_ablation,
}


def run_suite(suite: str, **kwargs: Any) -> SuiteResult:
    if suite not in RUNNERS:
        raise KeyError(f"未注册的 suite: {suite}")
    return RUNNERS[suite](**kwargs)


def run_and_save(suite: str, **kwargs: Any) -> SuiteResult:
    store.init_db()
    result = run_suite(suite, **kwargs)
    store.save_run(result)
    return result
