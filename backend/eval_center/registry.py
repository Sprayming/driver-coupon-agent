"""评测 suite 注册表。新增评测类型时只在这里登记。"""

from __future__ import annotations

SUITE_SPECS = {
    "regression": {
        "title": "端到端回归",
        "description": "跑 cases.yml，校验意图、下一步动作、成本与 Trace 是否齐全",
        "source": "evals/cases.yml + evals/runner.py",
        "category": "regression",
    },
    "intent_bakeoff": {
        "title": "意图 A/B 对照",
        "description": "同一份考卷对比 rules / hybrid / LLM / Jev 的准确率、F1、延迟",
        "source": "evals/intent_cases.yml + evals/intent_bakeoff.py",
        "category": "ab_test",
    },
    "retrieval_ablation": {
        "title": "检索消融",
        "description": "逐项关闭改写/关键词/BM25/重排，观察 hit@2 与 MRR@8 变化",
        "source": "rag_ablation_cases.json + evals/retrieval_ablation.py",
        "category": "ablation",
    },
}


def list_suites() -> list[str]:
    return list(SUITE_SPECS)


def get_spec(suite: str) -> dict:
    if suite not in SUITE_SPECS:
        raise KeyError(f"未注册的 suite: {suite}")
    return dict(SUITE_SPECS[suite])
