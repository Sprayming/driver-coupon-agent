"""跨项目 Agent 评测目录（静态拓扑）。

这里只描述「有哪些项目、每个项目有哪些 Agent、Agent 的真实节点、能力、
适合哪种评测」，不读取运行结果。动态状态由 collectors.py 填充。

目录以工作区实际存在的 6 个项目为准：
- driver-coupon-refund-agent（客服总控 + 退款审批工作流）
- ride-nl2sql-python（6 个 NL2SQL / 分析 / 报告 Agent）
- ride-nl2sql-java（NL2SQL 工作流）
- training-agent（RAG 问答 Agent）
- ride-data-platform（指标数据平台，非 Agent）
- ai-data-eval-gate（评测平台本身，非 Agent）
"""

from __future__ import annotations


def _node(node_id: str, name: str, level: int, kind: str = "step", desc: str = "") -> dict:
    return {"id": node_id, "name": name, "level": level, "kind": kind, "desc": desc}


DRIVER_AGENTS = [
    {
        "id": "customer_service",
        "name": "客服总控 Agent",
        "role": "总控 / 路由",
        "entry": "backend/agents/customer_service_agent.py",
        "capability": "意图识别、RAG 问答、工具事实查询、澄清、退款分流",
        "nodes": [
            _node("intent", "意图识别", 0, "entry", "classify_intent"),
            _node("security", "提示词安全", 1, "branch", "prompt_security_blocked"),
            _node("clarify", "澄清补参", 1, "branch", "tool_clarification_*"),
            _node("plan", "路由规划", 1, "step", "TaskPlanner → route_plan_built"),
            _node("rag", "RAG 检索", 2, "branch", "rag_retrieval / rag_hybrid_retrieved"),
            _node("tool", "工具事实查询", 2, "branch", "tool_started/finished, mcp_binding"),
            _node("refund_workflow", "退款审批分流", 2, "branch", "refund_workflow"),
            _node("answer", "回答生成", 3, "step", "model_answer_generated / final_answer_generated"),
            _node("cost", "成本记录", 4, "step", "cost_recorded"),
        ],
        "regression_suite": "evals/cases.yml",
        "ab": {
            "needed": True,
            "dimension": "意图分类方案",
            "variants": ["rules", "hybrid", "llm", "jev"],
            "reason": "同一句话由不同分类器决定走 RAG / 工具 / 退款，方案差异直接影响分流正确率",
            "implemented": True,
        },
        "ablation": {
            "dimension": "检索链路通道",
            "variants": ["full", "rag_fusion", "no_rewrite", "no_keyword", "no_bm25", "no_rerank", "vector_only"],
        },
    },
    {
        "id": "refund_approval",
        "name": "退款审批工作流 Agent",
        "role": "高风险受控流程",
        "entry": "backend/workflows/after_sale_graph.py",
        "capability": "退款资格判断、人工审批挂起与恢复",
        "nodes": [
            _node("assess_eligibility", "资格评估", 0, "step", "assess_refund_boundary"),
            _node("pause_for_human_approval", "暂停待人工审批", 1, "branch", "LangGraph interrupt"),
        ],
        "regression_suite": "evals/cases.yml（next_action=route_to_controlled_workflow）",
        "ab": {
            "needed": False,
            "dimension": "策略回归，不是 A/B",
            "variants": [],
            "reason": "资格规则与审批策略是确定性政策，没有可替换的模型候选；应做策略用例回归与阈值回归",
            "implemented": False,
        },
        "ablation": None,
    },
]

RIDE_AGENTS = [
    {
        "id": "nl2sql_semantic",
        "name": "受控语义 NL2SQL",
        "role": "语义解析",
        "entry": "app/agent（受控语义模型）",
        "capability": "自然语言 → 受控语义计划 → SQL",
        "nodes": [
            _node("semantic_parse", "语义解析", 0),
            _node("plan_validation", "计划校验", 1),
            _node("sql_execute", "SQL 执行", 2),
        ],
        "regression_suite": "eval/nl2sql/evaluation_set.json",
        "ab": {
            "needed": True,
            "dimension": "gold SQL vs 语义计划",
            "variants": ["gold_only", "semantic"],
            "reason": "同一题既可用 gold SQL 验数据库语义，也可用语义计划验模型理解；两者失败含义不同",
            "implemented": True,
        },
        "ablation": None,
    },
    {
        "id": "single_agent",
        "name": "单 Agent 问数链路",
        "role": "端到端",
        "entry": "app/agent/orchestrator.py",
        "capability": "校验 → SQL 生成 → 执行 → 解读 → 建议",
        "nodes": [
            _node("validate_question", "输入校验", 0),
            _node("generate_sql", "SQL 生成", 1),
            _node("execute_sql", "SQL 执行", 2),
            _node("interpret", "结果解读", 3),
            _node("recommend", "建议生成", 4),
        ],
        "regression_suite": "eval/datasets/single_agent.json",
        "ab": {
            "needed": True,
            "dimension": "链路实现：single vs multi vs sql",
            "variants": ["single_agent", "multi_agent", "sql_agent"],
            "reason": "三条链路覆盖不同复杂度，必须同题对比通过率、延迟和成本，才知道该把流量给谁",
            "implemented": True,
        },
        "ablation": None,
    },
    {
        "id": "multi_agent",
        "name": "多 Agent 编排",
        "role": "编排",
        "entry": "app/agent/orchestrator.py",
        "capability": "SQL → 分析 → 报告 串联",
        "nodes": [
            _node("sql_agent", "SQL Agent", 0),
            _node("analysis_agent", "分析 Agent", 1),
            _node("report_agent", "报告 Agent", 2),
        ],
        "regression_suite": "eval/datasets/multi_agent.json",
        "ab": {
            "needed": True,
            "dimension": "链路实现：single vs multi vs sql",
            "variants": ["single_agent", "multi_agent", "sql_agent"],
            "reason": "多 Agent 成本最高，需要用同题对比证明它比单 Agent 多带来的分析/报告价值",
            "implemented": True,
        },
        "ablation": None,
    },
    {
        "id": "sql_agent",
        "name": "SQL Agent",
        "role": "单体能力",
        "entry": "app/agent/agents.py::SQLAgent",
        "capability": "查询策略 → SQL 生成 / 优化 → 执行 / 采样",
        "nodes": [
            _node("analyze_strategy", "查询策略", 0),
            _node("generate_sql", "SQL 生成", 1),
            _node("optimize_sql", "SQL 优化", 2),
            _node("execute_sql", "SQL 执行", 3),
            _node("sample", "结果采样", 4),
        ],
        "regression_suite": "eval/datasets/sql_agent.json",
        "ab": {
            "needed": True,
            "dimension": "链路实现：single vs multi vs sql",
            "variants": ["single_agent", "multi_agent", "sql_agent"],
            "reason": "需要确认 SQL 单体是否已经足够，避免多 Agent 白付编排成本",
            "implemented": True,
        },
        "ablation": None,
    },
    {
        "id": "analysis_agent",
        "name": "Analysis Agent",
        "role": "单体能力",
        "entry": "app/agent/agents.py::AnalysisAgent",
        "capability": "选分析方法 → 执行分析 → 深度分析 → 洞察",
        "nodes": [
            _node("load_data", "读取结果", 0),
            _node("select_method", "选择方法", 1),
            _node("perform_analysis", "执行分析", 2),
            _node("deep_analysis", "深度分析", 3),
            _node("insights", "生成洞察", 4),
        ],
        "regression_suite": "eval/datasets/analysis_agent.json",
        "ab": {
            "needed": False,
            "dimension": "单体能力回归",
            "variants": [],
            "reason": "分析方法是确定性规则 + 模型补强，没有并行候选实现；应做方法与质量回归",
            "implemented": False,
        },
        "ablation": None,
    },
    {
        "id": "report_agent",
        "name": "Report Agent",
        "role": "单体能力",
        "entry": "app/agent/agents.py::ReportAgent",
        "capability": "确定重点 → 建议 → 排序 → 摘要 → 格式化",
        "nodes": [
            _node("determine_focus", "确定重点", 0),
            _node("recommendations", "生成建议", 1),
            _node("prioritize", "建议排序", 2),
            _node("summary", "生成摘要", 3),
            _node("format", "格式化输出", 4),
        ],
        "regression_suite": "eval/datasets/report_agent.json",
        "ab": {
            "needed": False,
            "dimension": "单体能力回归",
            "variants": [],
            "reason": "报告结构固定，重点是内容完整性与排序正确；应做结构与内容回归",
            "implemented": False,
        },
        "ablation": None,
    },
]

JAVA_AGENTS = [
    {
        "id": "nl2sql_workflow",
        "name": "Java NL2SQL 工作流",
        "role": "编排",
        "entry": "src/main/java/course/text2sql/Workflow.java",
        "capability": "计划 → 计划校验 → 人工反馈 → SQL 执行",
        "nodes": [
            _node("planner", "计划生成", 0),
            _node("plan_validation", "计划校验", 1),
            _node("human_feedback", "人工反馈", 2, "branch"),
            _node("sql_execute", "SQL 执行", 3),
        ],
        "regression_suite": "eval/nl2sql/evaluation_set.json",
        "ab": {
            "needed": True,
            "dimension": "gold SQL vs 端到端模型计划",
            "variants": ["gold_only", "e2e"],
            "reason": "gold_only 只验数据库与语义模型；e2e 才验模型计划质量，两者必须分开看",
            "implemented": True,
        },
        "ablation": None,
    },
]

TRAINING_AGENTS = [
    {
        "id": "rag_qa",
        "name": "RAG 问答 Agent",
        "role": "检索增强问答",
        "entry": "app/observability/tracker.py::trace_pipeline",
        "capability": "查询改写 → 混合检索 → 生成回答",
        "nodes": [
            _node("query_rewrite", "查询改写", 0),
            _node("retrieve", "混合检索", 1, "branch", "dense + BM25"),
            _node("generate", "生成回答", 2),
        ],
        "regression_suite": "tests/golden_test_set.json（RAGAS）",
        "ab": {
            "needed": True,
            "dimension": "检索配置",
            "variants": ["dense_only", "dense_bm25", "full_hybrid"],
            "reason": "三套检索配置直接影响 faithfulness / context_precision，必须同题对比",
            "implemented": True,
        },
        "ablation": {
            "dimension": "检索配置消融",
            "variants": ["dense_only", "dense_bm25", "full_hybrid"],
        },
    },
]

PROJECTS = [
    {
        "id": "driver-coupon-refund-agent",
        "name": "driver-coupon-refund-agent",
        "kind": "agent",
        "path": "driver-coupon-refund-agent",
        "runnable": True,
        "note": "司机卡券退款/售后 AI 审批助手，本机可直接跑真实 Agent。",
        "agents": DRIVER_AGENTS,
    },
    {
        "id": "ride-nl2sql-python",
        "name": "ride-nl2sql-python",
        "kind": "agent",
        "path": "ride-nl2sql-python",
        "runnable": True,
        "note": "Python NL2SQL / 分析 / 报告多 Agent；单 Agent 与多 Agent 需要 --live。",
        "agents": RIDE_AGENTS,
    },
    {
        "id": "ride-nl2sql-java",
        "name": "ride-nl2sql-java",
        "kind": "agent",
        "path": "ride-nl2sql-java",
        "runnable": False,
        "note": "Java NL2SQL 工作流；已接入 NodeTrace 节点级落盘，服务未启动时读取既有评测产物。",
        "agents": JAVA_AGENTS,
    },
    {
        "id": "training-agent",
        "name": "training-agent",
        "kind": "agent",
        "path": "training-agent",
        "runnable": False,
        "note": "RAG 知识库问答 Agent；TraceContext 已把 query_rewrite / retrieve / generate 写入 trace_json。",
        "agents": TRAINING_AGENTS,
    },
    {
        "id": "ride-data-platform",
        "name": "ride-data-platform",
        "kind": "data",
        "path": "ride-data-platform",
        "runnable": True,
        "note": "指标数据平台，不是 Agent；为 NL2SQL / 看板 / Agent 提供统一指标口径。",
        "agents": [
            {
                "id": "data_quality",
                "name": "数据质量巡检",
                "role": "数据平台 / 质量门禁",
                "entry": "agent/quality_watch.py",
                "capability": "质量规则、阻断项、已知基线、分区新鲜度",
                "nodes": [
                    _node("rules", "质量规则执行", 0, "step", "meta_dq_result 27 条规则"),
                    _node("blocking", "阻断项", 1, "branch", "block_failed"),
                    _node("baseline", "已知基线", 1, "branch", "baseline_failures"),
                    _node("freshness", "分区新鲜度", 2, "step", "MAX(dt)"),
                ],
                "regression_suite": "dashboard/reports/quality_latest.json",
                "ab": {},
            }
        ],
    },
    {
        "id": "ai-data-eval-gate",
        "name": "ai-data-eval-gate",
        "kind": "platform",
        "path": "ai-data-eval-gate",
        "runnable": True,
        "note": "跨项目评测框架本身，负责命令 + 产物 + 基线与门禁。",
        "agents": [
            {
                "id": "selfcheck",
                "name": "评测中台自检",
                "role": "评测平台 / 元评测",
                "entry": "evalgate/cli.py",
                "capability": "套件注册、产物新鲜度、指标完整性、基线与门禁",
                "nodes": [
                    _node("suites", "套件注册", 0, "step", "suites.yaml"),
                    _node("artifacts", "产物新鲜度", 1, "step", "reports/*.json"),
                    _node("metrics", "指标完整性", 2, "step", "required_metrics"),
                    _node("baseline", "基线与门禁", 3, "step", "baselines/"),
                ],
                "regression_suite": "suites.yaml",
                "ab": {},
            }
        ],
    },
]


def list_projects() -> list[dict]:
    return PROJECTS


def get_project(project_id: str) -> dict:
    for project in PROJECTS:
        if project["id"] == project_id:
            return project
    raise KeyError(f"未注册的项目: {project_id}")
