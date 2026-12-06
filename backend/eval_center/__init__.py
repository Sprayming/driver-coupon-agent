"""司机卡券退款 Agent 评测中台。

三个 suite：
- regression：cases.yml 端到端回归（意图 + 下一步动作）
- intent_bakeoff：规则 / hybrid / LLM / Jev 意图 A/B 对照
- retrieval_ablation：检索链路消融（hit@2 / MRR@8）

所有结果落盘 SQLite，可生成零依赖 HTML 看板。
"""
