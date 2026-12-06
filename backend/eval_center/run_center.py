"""评测中台统一 CLI。

用法（在 backend 目录）：

    # 跑全部 suite + 生成看板
    python -m eval_center.run_center --suite all

    # 只跑回归，重复 3 次
    python -m eval_center.run_center --suite regression --repeat 3

    # 只跑 A/B（默认 rules/llm/hybrid 三组；不配 API Key 时 LLM 会自动跳过）
    python -m eval_center.run_center --suite intent_bakeoff --providers rules,llm,hybrid

    # CI：与基线比较，回归就返回非 0
    python -m eval_center.run_center --suite all --gate

    # 刷新基线
    python -m eval_center.run_center --suite all --update-baseline

    # 只重新生成看板
    python -m eval_center.run_center --render-only
"""

from __future__ import annotations

import argparse
import sys

from . import baseline, registry, render_dashboard, runner, store


def _print_result(result) -> None:
    metrics = result.metrics
    print(f"\n=== {result.suite} · {result.run_id[:8]} ===")
    if result.suite == "regression":
        print(
            f"通过率 {metrics.get('pass_rate', 0):.1%}"
            f"（{metrics.get('passed')}/{metrics.get('total')}）"
            f"  P95 {metrics.get('latency.p95_ms')}ms"
            f"  总成本 ¥{metrics.get('total_cost_cny')}"
        )
        for case in result.cases:
            if not case.passed:
                print(f"  ✗ {case.case_id}: {case.failure_type} {case.detail}")
    elif result.suite == "intent_bakeoff":
        for name, entry in (metrics.get("providers") or {}).items():
            if entry.get("total"):
                print(
                    f"  {name:<7} accuracy={entry.get('accuracy'):.2%}"
                    f"  macro_f1={entry.get('macro_f1'):.4f}"
                    f"  p95={entry.get('latency', {}).get('p95_ms')}ms"
                    f"  error={entry.get('error_count')}"
                )
            else:
                print(f"  {name:<7} 未执行（{entry.get('status')}）")
    elif result.suite == "retrieval_ablation":
        for name, entry in (metrics.get("configs") or {}).items():
            print(
                f"  {name:<14} hit@2={entry.get('hit_at_2'):.1%}"
                f"  MRR@8={entry.get('mrr_at_8'):.3f}"
            )


def _default_gate(suite: str, metrics: dict) -> list[str]:
    """没有基线时的兜底红线，避免「跑完就是绿」。"""

    problems: list[str] = []
    if suite == "regression":
        if (metrics.get("pass_rate") or 0) < 0.9:
            problems.append(
                f"regression 通过率 {metrics.get('pass_rate', 0):.1%} < 默认红线 90%"
            )
        if (metrics.get("error_rate") or 0) > 0.05:
            problems.append(
                f"regression 运行异常率 {metrics.get('error_rate', 0):.1%} > 5%"
            )
    elif suite == "intent_bakeoff":
        hybrid = (metrics.get("providers") or {}).get("hybrid") or {}
        if hybrid.get("total") and (hybrid.get("accuracy") or 0) < 0.9:
            problems.append(
                f"intent_bakeoff hybrid accuracy {hybrid.get('accuracy', 0):.2%} < 90%"
            )
    elif suite == "retrieval_ablation":
        full = (metrics.get("configs") or {}).get("full") or {}
        if (full.get("hit_at_2") or 0) < 0.5:
            problems.append(
                f"retrieval_ablation full hit@2 {full.get('hit_at_2', 0):.1%} < 50%"
            )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="司机卡券退款 Agent 评测中台")
    parser.add_argument(
        "--suite",
        default="all",
        help="regression / intent_bakeoff / retrieval_ablation / all",
    )
    parser.add_argument("--repeat", type=int, default=1, help="回归重复次数")
    parser.add_argument(
        "--providers", default="rules,llm,hybrid", help="A/B provider，逗号分隔"
    )
    parser.add_argument("--model", default=None, help="A/B 使用的分类模型")
    parser.add_argument("--cases", default=None, help="回归用例文件（默认 evals/cases.yml）")
    parser.add_argument("--gate", action="store_true", help="指标不达标返回非 0")
    parser.add_argument(
        "--update-baseline", action="store_true", help="把本轮结果写成新基线"
    )
    parser.add_argument("--render-only", action="store_true", help="只重新生成看板")
    parser.add_argument("--no-render", action="store_true", help="跑完不生成看板")
    parser.add_argument("--output", default=None, help="看板 HTML 输出路径")
    parser.add_argument("--analyze", action="store_true", help="跑完后分析失败用例")
    parser.add_argument("--analyze-run", default=None, help="只分析指定 run_id 后退出")
    args = parser.parse_args(argv)

    store.init_db()

    if args.analyze_run:
        from . import analysis_agent

        report = analysis_agent.analyze(args.analyze_run, use_llm=True)
        print(f"分析报告: {analysis_agent.write_html(report)}")
        print(analysis_agent.format_text(report))
        return 0

    if args.render_only:
        path = render_dashboard.render(args.output)
        print(f"看板已生成: {path}")
        return 0

    if args.suite == "all":
        suites = registry.list_suites()
    else:
        suites = [item.strip() for item in args.suite.split(",") if item.strip()]
        unknown = [name for name in suites if name not in registry.list_suites()]
        if unknown:
            parser.error(f"未知 suite: {unknown}")

    results = []
    for suite in suites:
        kwargs = {}
        if suite == "regression":
            kwargs = {"repeat": max(1, args.repeat), "cases_path": args.cases}
        elif suite == "intent_bakeoff":
            kwargs = {
                "providers": [
                    item.strip() for item in args.providers.split(",") if item.strip()
                ],
                "model": args.model,
            }
        result = runner.run_and_save(suite, **kwargs)
        _print_result(result)
        results.append(result)
        if args.analyze:
            from . import analysis_agent

            report = analysis_agent.analyze(result.run_id, use_llm=True)
            print(f"分析报告: {analysis_agent.write_html(report)}")
            print(analysis_agent.format_text(report))

    problems: list[str] = []
    for result in results:
        problems.extend(baseline.check_gate(result.suite, result.metrics))
        problems.extend(_default_gate(result.suite, result.metrics))

    if args.update_baseline:
        existing = baseline.load()
        for result in results:
            existing[result.suite] = result.metrics
        path = baseline.save(existing)
        print(f"\n基线已更新: {path}")

    if not args.no_render:
        path = render_dashboard.render(args.output)
        print(f"看板已生成: {path}")

    if args.gate:
        if problems:
            print("\n门禁未通过：")
            for problem in problems:
                print(f"  - {problem}")
            return 1
        print("\n门禁通过。")
    elif problems:
        print("\n注意（未开启 --gate，仅提示）：")
        for problem in problems:
            print(f"  - {problem}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
