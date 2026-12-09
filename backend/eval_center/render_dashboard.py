"""跨项目、按 Agent 分类的零依赖评测看板。

页面结构：
- 左侧：6 个项目（Agent 项目 / 数据平台 / 评测平台）
- 项目页：Agent 卡片 + 选中 Agent 的真实节点图 + 回归 / A/B / Trace
- A/B 规划矩阵：每个 Agent 是否需要 A/B、比什么、是否已实现
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .collectors import build_payload

REPORTS_DIR = Path(__file__).resolve().parent / "reports"


_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>跨项目 Agent 评测中台</title>
<style>
:root{
  --bg:#0b0e14; --surface:#141922; --surface-2:#1b2230; --border:#273042;
  --text:#e6e9ef; --muted:#8b95a7; --brand:#3ddc97; --blue:#5b9dff;
  --amber:#f0b429; --red:#ff6b6b; --purple:#b48cff; --cyan:#4dd0e1;
  --radius:10px; --mono:ui-monospace,SFMono-Regular,Menlo,monospace;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);
  font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif}
header{position:sticky;top:0;z-index:20;background:rgba(11,14,20,.95);
  border-bottom:1px solid var(--border);backdrop-filter:blur(8px)}
.header-inner{max-width:1500px;margin:0 auto;padding:14px 22px;display:flex;
  align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
h1{font-size:17px;margin:0;font-weight:650}
.sub{color:var(--muted);font-size:12px}
.topnav{display:flex;gap:6px}
.topnav button{background:var(--surface);border:1px solid var(--border);color:var(--muted);
  padding:7px 12px;border-radius:7px;font-size:12px;cursor:pointer}
.topnav button.active{color:var(--brand);border-color:rgba(61,220,151,.45)}
.layout{max-width:1500px;margin:0 auto;display:grid;grid-template-columns:230px 1fr;gap:0;min-height:calc(100vh - 62px)}
aside{border-right:1px solid var(--border);padding:16px 10px}
.side-title{color:var(--muted);font-size:11px;letter-spacing:.08em;text-transform:uppercase;
  padding:0 10px;margin:8px 0 6px}
.proj-item{display:flex;align-items:center;justify-content:space-between;gap:8px;
  padding:9px 10px;border-radius:7px;cursor:pointer;font-size:13px;color:var(--muted)}
.proj-item:hover{background:var(--surface);color:var(--text)}
.proj-item.active{background:var(--surface-2);color:var(--text)}
.proj-item .name{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.badge{font-size:10px;padding:1px 6px;border-radius:999px;background:var(--surface-2);color:var(--muted)}
main{padding:20px 22px 60px;min-width:0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:13px;margin-bottom:18px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:14px 15px}
.card .label{color:var(--muted);font-size:12px;margin-bottom:6px}
.card .value{font-size:24px;font-weight:650;letter-spacing:-.5px}
.card .foot{color:var(--muted);font-size:12px;margin-top:4px}
.card.ok .value{color:var(--brand)} .card.warn .value{color:var(--amber)} .card.bad .value{color:var(--red)}
.panel{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);
  padding:17px;margin-bottom:16px}
.panel h2{font-size:15px;margin:0 0 3px;font-weight:600}
.panel .hint{color:var(--muted);font-size:12px;margin:0 0 13px}
.panel h3{font-size:13px;margin:16px 0 8px;font-weight:600}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:8px 9px;border-bottom:1px solid var(--border);vertical-align:top}
th{color:var(--muted);font-weight:500;font-size:12px}
tbody tr:hover{background:var(--surface-2)}
tbody tr:last-child td{border-bottom:none}
.pill{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;white-space:nowrap}
.pill.pass{background:rgba(61,220,151,.14);color:var(--brand)}
.pill.warn{background:rgba(240,180,41,.14);color:var(--amber)}
.pill.fail{background:rgba(255,107,107,.14);color:var(--red)}
.pill.na{background:rgba(139,149,167,.16);color:var(--muted)}
.pill.info{background:rgba(91,157,255,.14);color:var(--blue)}
.ev{display:inline-block;padding:1px 7px;border-radius:999px;font-size:10.5px;font-weight:600;white-space:nowrap}
.ev.trace{background:rgba(61,220,151,.14);color:var(--brand)}
.ev.artifact{background:rgba(240,180,41,.14);color:var(--amber)}
.ev.static{background:rgba(139,149,167,.16);color:var(--muted)}
.mono{font-family:var(--mono);font-size:12px}
.muted{color:var(--muted)}
.num{text-align:right;font-variant-numeric:tabular-nums}
.grid-projects{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px}
.proj-card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);
  padding:16px;cursor:pointer;transition:border-color .15s}
.proj-card:hover{border-color:rgba(91,157,255,.5)}
.proj-card .head{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px}
.proj-card .title{font-weight:650;font-size:14px}
.proj-card .note{color:var(--muted);font-size:12px;min-height:34px}
.agent-list{margin-top:10px;display:flex;flex-direction:column;gap:5px}
.agent-line{display:flex;align-items:center;justify-content:space-between;gap:8px;
  padding:5px 7px;border-radius:6px;background:var(--surface-2);font-size:12px}
.dot{display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:6px}
.dot.ok{background:var(--brand)} .dot.warn{background:var(--amber)} .dot.fail{background:var(--red)}
.dot.skipped,.dot.not_run,.dot.not_reached{background:#5a6478}
.agent-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:13px;margin-bottom:16px}
.agent-card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);
  padding:14px;cursor:pointer}
.agent-card.active{border-color:var(--blue);box-shadow:0 0 0 1px rgba(91,157,255,.35) inset}
.agent-card .name{font-weight:650;font-size:14px}
.agent-card .role{color:var(--muted);font-size:12px;margin:2px 0 8px}
.agent-card .stat{display:flex;gap:14px;font-size:12px;color:var(--muted);margin-top:8px}
.agent-card .stat b{color:var(--text);font-weight:600}
.graph{display:flex;flex-direction:column;gap:0;padding:8px 0 4px;overflow-x:auto}
.level{display:flex;gap:10px;align-items:stretch;flex-wrap:wrap}
.level-arrow{color:var(--muted);font-size:15px;padding:4px 0 4px 22px;line-height:1}
.node{min-width:150px;max-width:240px;background:var(--surface-2);border:1px solid var(--border);
  border-radius:8px;padding:9px 11px;cursor:pointer;position:relative}
.node:hover{border-color:var(--blue)}
.node.branch{border-style:dashed}
.node.ok{border-left:3px solid var(--brand)}
.node.warn{border-left:3px solid var(--amber)}
.node.fail{border-left:3px solid var(--red)}
.node.not_reached,.node.not_run{border-left:3px solid #5a6478;opacity:.62}
.node.skipped{border-left:3px solid #5a6478;opacity:.62}
.node .nname{font-size:12.5px;font-weight:600}
.node .nid{font-family:var(--mono);font-size:10.5px;color:var(--muted);margin-top:2px}
.node .nmeta{font-size:11px;color:var(--muted);margin-top:5px}
.node .ntag{position:absolute;top:7px;right:8px;font-size:9.5px;color:var(--muted);
  background:var(--surface);border:1px solid var(--border);border-radius:999px;padding:0 5px}
.node-detail{margin-top:10px;padding:10px 12px;background:var(--surface-2);border-radius:7px;
  font-size:12px;color:var(--muted)}
.tabs{display:flex;gap:2px;border-bottom:1px solid var(--border);margin:14px 0 12px;flex-wrap:wrap}
.tabs button{background:none;border:none;color:var(--muted);padding:8px 12px;font-size:12.5px;
  border-bottom:2px solid transparent;cursor:pointer}
.tabs button.active{color:var(--brand);border-bottom-color:var(--brand);font-weight:600}
.waterfall{display:flex;flex-direction:column;gap:1px}
.wf-row{display:grid;grid-template-columns:220px 1fr 90px;gap:10px;align-items:center;padding:4px 6px;border-radius:5px}
.wf-row:hover{background:var(--surface-2)}
.wf-name{font-family:var(--mono);font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.wf-track{position:relative;height:13px;background:var(--surface-2);border-radius:3px;overflow:hidden}
.wf-bar{position:absolute;top:0;height:100%;background:var(--blue);border-radius:3px;min-width:2px}
.wf-time{font-family:var(--mono);font-size:11px;color:var(--muted);text-align:right}
.ev-data{margin:1px 0 7px 6px;padding:7px 9px;background:#0a0d13;border-radius:6px;
  font-family:var(--mono);font-size:11px;color:var(--muted);white-space:pre-wrap;word-break:break-all}
select{background:var(--surface-2);color:var(--text);border:1px solid var(--border);
  border-radius:6px;padding:7px 10px;font-size:12px;max-width:100%}
.bars{display:flex;flex-direction:column;gap:10px}
.bar-row{display:grid;grid-template-columns:150px 1fr 82px;gap:10px;align-items:center}
.bar-label{font-size:12px;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.bar-track{background:var(--surface-2);border-radius:4px;height:18px;overflow:hidden}
.bar-fill{height:100%;border-radius:4px;background:var(--blue)}
.bar-fill.brand{background:var(--brand)} .bar-fill.purple{background:var(--purple)}
.bar-val{font-size:12px;text-align:right;font-variant-numeric:tabular-nums}
.empty{color:var(--muted);padding:22px;text-align:center;font-size:13px}
.kv{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}
.kv span{background:var(--surface-2);border-radius:6px;padding:4px 8px;font-size:11.5px;color:var(--muted)}
.kv b{color:var(--text);font-weight:600}
@media(max-width:900px){.layout{grid-template-columns:1fr}aside{display:none}}
</style>
</head>
<body>
<header>
  <div class="header-inner">
    <div>
      <h1>跨项目 Agent 评测中台</h1>
      <div class="sub" id="subtitle"></div>
    </div>
    <div class="topnav">
      <button data-action="overview" class="active">项目总览</button>
      <button data-action="ab">A/B 规划矩阵</button>
      <a href="analysis_latest.html" target="_blank"
         style="color:#8ec5ff;text-decoration:none;font-size:12px;padding:7px 12px;
                border:1px solid rgba(255,255,255,.15);border-radius:6px;white-space:nowrap">
        失败分析报告
      </a>
    </div>
  </div>
</header>
<div class="layout">
  <aside id="sidebar"></aside>
  <main id="main"></main>
</div>
<script>
const DATA = __DATA__;
const $ = (s) => document.querySelector(s);
const esc = (v) => String(v == null ? "" : v).replace(/[&<>"']/g, c => ({
  "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pct = (v, d=1) => (v == null || isNaN(v)) ? "—" : (Number(v)*100).toFixed(d) + "%";
const num = (v, d=2) => (v == null || isNaN(v)) ? "—" : Number(v).toFixed(d);
const ms = (v) => (v == null || isNaN(v)) ? "—" : (v >= 1000 ? (v/1000).toFixed(2)+" s" : Math.round(v)+" ms");
const money = (v) => (v == null) ? "—" : "¥" + Number(v).toFixed(4);

const STATUS = {
  ok: ["正常","pass"], warn: ["有风险","warn"], fail: ["失败","fail"],
  skipped: ["跳过","na"], not_run: ["未运行","na"], not_reached: ["未触达","na"]
};
const KIND = { agent: "Agent 项目", data: "数据平台", platform: "评测平台" };
const EVIDENCE = { trace: ["实测","trace"], check: ["实测","trace"], artifact: ["产物推断","artifact"], static: ["静态","static"] };
const state = { view: "overview", project: null, agent: null, tab: "regression", node: null };

function statusPill(status){
  const [label, cls] = STATUS[status] || [status, "na"];
  return `<span class="pill ${cls}">${esc(label)}</span>`;
}
function evidenceBadge(level, note){
  const [label, cls] = EVIDENCE[level] || [level || "—", "static"];
  return `<span class="ev ${cls}" title="${esc(note || "")}">${esc(label)}</span>`;
}
function projectOf(id){ return DATA.projects.find(p => p.id === id); }
function agentOf(project, id){ return (project.agents || []).find(a => a.id === id); }

function renderSidebar(){
  const groups = [["Agent 项目", DATA.projects.filter(p => p.kind === "agent")],
                  ["数据平台", DATA.projects.filter(p => p.kind === "data")],
                  ["评测平台", DATA.projects.filter(p => p.kind === "platform")]];
  $("#sidebar").innerHTML = groups.map(([title, list]) => `
    <div class="side-title">${title}</div>
    ${list.map(p => `
      <div class="proj-item ${state.project === p.id ? "active" : ""}" data-action="project" data-project="${esc(p.id)}">
        <span class="name">${esc(p.name)}</span>
        <span class="badge">${p.agents.length || KIND[p.kind]}</span>
      </div>`).join("")}
  `).join("");
}

function renderOverview(){
  const totals = { ok:0, warn:0, fail:0, skipped:0, not_run:0 };
  DATA.projects.forEach(p => Object.keys(totals).forEach(k => totals[k] += (p.summary[k] || 0)));
  $("#main").innerHTML = `
    <div class="cards">
      <div class="card ok"><div class="label">Agent 项目</div><div class="value">${DATA.projects.filter(p=>p.kind==="agent").length}</div><div class="foot">共 ${DATA.projects.reduce((n,p)=>n+p.agents.length,0)} 个 Agent</div></div>
      <div class="card ok"><div class="label">状态正常</div><div class="value">${totals.ok}</div><div class="foot">有可用评测产物且达标</div></div>
      <div class="card warn"><div class="label">有风险 / 未运行</div><div class="value">${totals.warn + totals.not_run}</div><div class="foot">${totals.warn} 有风险 · ${totals.not_run} 未运行 · ${totals.skipped} 跳过</div></div>
      <div class="card bad"><div class="label">失败</div><div class="value">${totals.fail}</div><div class="foot">需要优先定位的 Agent</div></div>
    </div>
    <div class="panel">
      <h2>所有项目与 Agent 运行状态</h2>
      <p class="hint">点击项目卡片进入 Agent 节点图。证据级别：${evidenceBadge("trace")} 节点级真实落盘 · ${evidenceBadge("check")} 规则/契约实测 · ${evidenceBadge("artifact")} 由评测产物推断 · ${evidenceBadge("static")} 仅静态拓扑。</p>
      <div class="grid-projects">
        ${DATA.projects.map(p => `
          <div class="proj-card" data-action="project" data-project="${esc(p.id)}">
            <div class="head">
              <span class="title">${esc(p.name)}</span>
              <span class="pill info">${KIND[p.kind] || p.kind}</span>
            </div>
            <div class="note">${esc(p.note)}</div>
            <div class="agent-list">
              ${(p.agents || []).length ? p.agents.map(a => `
                <div class="agent-line">
                  <span><span class="dot ${a.status}"></span>${esc(a.name)} ${evidenceBadge(a.evidence, a.evidence_note)}</span>
                  <span class="muted">${esc(a.status_text)}</span>
                </div>`).join("") : `<div class="agent-line"><span class="muted">${esc((p.summary && p.summary.status_text) || p.source || "非 Agent 项目")}</span></div>`}
            </div>
            <div class="kv">
              <span>产物 <b>${esc(p.source || "—")}</b></span>
              ${p.agents && p.agents.length ? `<span>实测 <b>${((p.summary.evidence || {}).trace || 0) + ((p.summary.evidence || {}).check || 0)}</b> · 推断 <b>${(p.summary.evidence || {}).artifact || 0}</b> · 静态 <b>${(p.summary.evidence || {}).static || 0}</b></span>` : ""}
            </div>
          </div>`).join("")}
      </div>
    </div>`;
}

function renderProject(){
  const project = projectOf(state.project);
  if (!project) { state.view = "overview"; return renderOverview(); }
  if (!project.agents.length) {
    $("#main").innerHTML = `
      <div class="panel">
        <h2>${esc(project.name)}</h2>
        <p class="hint">${esc(project.note)}</p>
        <div class="kv"><span>类型 <b>${KIND[project.kind]}</b></span><span>产物 <b>${esc(project.source)}</b></span></div>
        <p class="hint" style="margin-top:14px">评测平台本身没有业务执行节点；这里展示它的自检项（套件注册 / 产物新鲜度 / 指标完整性 / 基线与门禁）。</p>
      </div>`;
    return;
  }
  if (!state.agent || !agentOf(project, state.agent)) state.agent = project.agents[0].id;
  const agent = agentOf(project, state.agent);
  $("#main").innerHTML = `
    <div class="panel">
      <h2>${esc(project.name)}</h2>
      <p class="hint">${esc(project.note)}　产物：<span class="mono">${esc(project.source)}</span></p>
      <div class="kv">
        <span>Agent <b>${project.agents.length}</b></span>
        <span>正常 <b>${project.summary.ok}</b></span>
        <span>风险 <b>${project.summary.warn}</b></span>
        <span>失败 <b>${project.summary.fail}</b></span>
        <span>跳过 / 未跑 <b>${project.summary.skipped + project.summary.not_run}</b></span>
        <span>实测 / 推断 / 静态 <b>${((project.summary.evidence || {}).trace || 0) + ((project.summary.evidence || {}).check || 0)} / ${(project.summary.evidence || {}).artifact || 0} / ${(project.summary.evidence || {}).static || 0}</b></span>
        ${project.summary.badcases_total != null ? `<span>失败样本 <b>${project.summary.badcases_pending || 0} 待审 / ${project.summary.badcases_total} 总</b></span>` : ""}
      </div>
    </div>
    <div class="agent-cards">
      ${project.agents.map(a => `
        <div class="agent-card ${a.id === state.agent ? "active" : ""}" data-action="agent" data-agent="${esc(a.id)}">
          <div class="name"><span class="dot ${a.status}"></span>${esc(a.name)} ${evidenceBadge(a.evidence, a.evidence_note)}</div>
          <div class="role">${esc(a.role)} · ${esc(a.entry)}</div>
          <div>${statusPill(a.status)} <span class="muted small">${esc(a.status_text)}</span></div>
          <div class="stat">
            <span>通过率 <b>${pct((a.metrics || {}).pass_rate)}</b></span>
            <span>用例 <b>${(a.metrics || {}).total ?? "—"}</b></span>
            <span>节点 <b>${a.nodes.length}</b></span>
          </div>
        </div>`).join("")}
    </div>
    ${renderBadcases(project)}
    ${renderFallbacks(project)}
    <div id="agent-detail"></div>`;
  renderAgentDetail(project, agent);
}

function renderFallbacks(project){
  if(!Array.isArray(project.fallbacks)) return "";
  const rows = project.fallbacks;
  const badge = (status) => status === "failed" ? '<span class="pill fail">失败</span>'
    : status === "gap" ? '<span class="pill warn">缺口</span>'
    : status === "baseline" ? '<span class="pill warn">已知基线</span>'
    : '<span class="pill pass">正常</span>';
  return `<div class="panel" style="margin-bottom:16px">
    <h3 style="margin-top:0">失败集与 Fallback</h3>
    <p class="hint">平台类项目没有 LLM 失败样本池；这里展示失败/已知基线项和对应回退动作。</p>
    ${rows.length ? `<table><thead><tr><th>对象</th><th>状态</th><th>回退动作</th><th>来源</th></tr></thead>
      <tbody>${rows.map(r => `<tr>
        <td class="mono small">${esc(r.item)}</td>
        <td>${badge(r.status)}</td>
        <td class="muted small">${esc(r.action || "—")}</td>
        <td class="mono small">${esc(r.source || "—")}</td>
      </tr>`).join("")}</tbody></table>` : '<div class="empty">当前无失败项，无需 fallback</div>'}
  </div>`;
}

function renderBadcases(project){
  const rows = project.badcases || [];
  if (!rows.length) return "";
  const pending = rows.filter(c => c.status === "pending").length;
  return `<div class="panel" style="margin-bottom:16px">
    <h3 style="margin-top:0">失败样本池 <span class="muted small">${pending} 条待审核 / 共 ${rows.length} 条（最多展示 50）</span></h3>
    <p class="hint">来源：线上 trace 自动扫描 + 用户反馈回填。审核后执行 <span class="mono">python -m eval_center.badcases promote --id N --intent X --action Y</span> 写入 evals/online_cases.yml，下次回归自动带上。</p>
    <table><thead><tr><th>ID</th><th>问题</th><th>失败类型</th><th>节点</th><th>来源</th><th>状态</th><th>已提升</th></tr></thead>
    <tbody>${rows.map(c => `<tr>
      <td class="mono">${c.id}</td>
      <td>${esc(c.question)}</td>
      <td><span class="pill warn">${esc(c.failure_type)}</span></td>
      <td class="mono small">${esc(c.node || "—")}</td>
      <td class="muted small">${esc(c.source || "—")}</td>
      <td>${c.status === "promoted" ? '<span class="pill pass">已提升</span>'
        : c.status === "dismissed" ? '<span class="pill na">已忽略</span>'
        : '<span class="pill warn">待审核</span>'}</td>
      <td class="mono small">${esc(c.promoted_case_id || "—")}</td>
    </tr>`).join("")}</tbody></table>
  </div>`;
}

function renderAgentDetail(project, agent){
  const metrics = agent.metrics || {};
  const metricChips = Object.entries(metrics)
    .filter(([k, v]) => v != null && !["passed","total","cost_source","token_source"].includes(k))
    .map(([k, v]) => `<span>${esc(metricLabel(k))} <b>${metricValue(k, v)}</b></span>`).join("");
  const costNote = metrics.cost_source === "actual_cost_summary" ? "token × 内部单价（估算）"
    : metrics.cost_source === "no_model_call" ? "无模型调用"
    : metrics.cost_source ? "token × 配置单价（估算）" : "—";
  const tokenNote = metrics.token_source === "model_usage" ? "平台 usage（真实）"
    : metrics.token_source === "local_estimate" ? "本地字符估算"
    : metrics.token_source === "no_model_call" ? "无模型调用"
    : metrics.token_source === "no_usage" ? "有调用但未返回 usage"
    : metrics.token_source === "not_run" ? "未运行"
    : metrics.token_source ? "平台 usage 优先，缺失时本地估算" : "—";

  $("#agent-detail").innerHTML = `
    <div class="panel">
      <h2>${esc(agent.name)} · 节点拓扑 ${evidenceBadge(agent.evidence, agent.evidence_note)}</h2>
      <p class="hint">${esc(agent.capability)}　入口：<span class="mono">${esc(agent.entry)}</span><br>证据来源：${esc(agent.evidence_note || "—")}</p>
      <div class="kv">${metricChips || '<span>暂无指标</span>'}<span>Token 口径 <b>${esc(tokenNote)}</b></span><span>金额口径 <b>${esc(costNote)}</b></span></div>
      <div class="graph">${renderGraph(agent)}</div>
      <div class="node-detail" id="node-detail">点击任意节点查看事件数与失败数。</div>
      <div class="tabs">
        ${tabButton("regression", "回归用例")}
        ${tabButton("ab", "A/B / 消融")}
        ${tabButton("trace", "Trace 链路")}
        ${tabButton("about", "评测说明")}
      </div>
      <div id="agent-tab"></div>
    </div>`;
  renderAgentTab(agent);
}

function metricLabel(key){
  return ({
    pass_rate: "通过率", p95_ms: "P95 延迟", avg_tokens: "平均 token",
    total_cost_cny: "总成本", trace_events: "Trace 事件",
    gold_pass_rate: "gold 通过率", semantic_coverage: "语义覆盖率",
    faithfulness: "faithfulness", answer_relevancy: "answer_relevancy",
    context_precision: "context_precision", context_recall: "context_recall",
    execution_accuracy: "执行准确率", trace_samples: "带 trace 样本",
    total_tokens: "总 token", avg_tokens: "平均 token",
    prompt_tokens: "输入 token", completion_tokens: "输出 token",
    total_cost_cny: "总成本", avg_cost_cny: "平均成本", token_samples: "有 token 样本"
  })[key] || key;
}
function metricValue(key, value){
  if (key.includes("rate") || key.includes("coverage") || key.includes("relevancy") || key.includes("precision") || key.includes("recall") || key === "faithfulness") return pct(value);
  if (key.includes("cost")) return money(value);
  if (key.includes("token") || key.endsWith("_samples")) return num(value, 0);
  if (key.includes("ms")) return ms(value);
  return num(value, 1);
}

function renderGraph(agent){
  const levels = {};
  agent.nodes.forEach(n => { (levels[n.level] = levels[n.level] || []).push(n); });
  const keys = Object.keys(levels).map(Number).sort((a,b)=>a-b);
  return keys.map((level, i) => `
    ${i > 0 ? '<div class="level-arrow">↓</div>' : ''}
    <div class="level">
      ${levels[level].map(n => `
        <div class="node ${n.status} ${n.kind === "branch" ? "branch" : ""}" data-action="node" data-node="${esc(n.id)}">
          ${n.kind === "branch" ? '<span class="ntag">分支</span>' : ''}
          <div class="nname">${esc(n.name)}</div>
          <div class="nid">${esc(n.id)}</div>
          <div class="nmeta">${n.events ? n.events + " 事件" : "无事件"}${n.failures ? " · " + n.failures + " 失败" : ""} · ${esc(((EVIDENCE[n.evidence || agent.evidence] || ["—"])[0]))}</div>
        </div>`).join("")}
    </div>`).join("");
}

function tabButton(tab, label){
  return `<button class="${state.tab === tab ? "active" : ""}" data-action="tab" data-tab="${tab}">${label}</button>`;
}

function renderAgentTab(agent){
  const box = $("#agent-tab");
  if (state.tab === "regression") {
    const rows = agent.regression || [];
    box.innerHTML = rows.length ? `
      <table><thead><tr><th>用例</th><th>结果</th><th>失败类型</th><th>说明</th><th class="num">延迟</th><th class="num">Token</th><th class="num">成本</th></tr></thead>
      <tbody>${rows.map(r => `<tr>
        <td class="mono">${esc(r.case_id)}</td>
        <td>${r.passed ? '<span class="pill pass">PASS</span>' : '<span class="pill fail">FAIL</span>'}</td>
        <td>${r.passed ? '<span class="muted">—</span>' : `<span class="pill warn">${esc(r.failure_type)}</span>`}</td>
        <td class="muted small">${esc(r.detail || "")}</td>
        <td class="num">${ms(r.latency_ms)}</td>
        <td class="num">${r.tokens || "—"}</td>
        <td class="num">${r.cost_cny == null ? "—" : money(r.cost_cny)}</td>
      </tr>`).join("")}</tbody></table>` :
      `<div class="empty">该 Agent 暂无回归用例${agent.status === "skipped" ? "（当前被跳过）" : ""}</div>`;
    return;
  }
  if (state.tab === "ab") {
    const ab = agent.ab_rows || [];
    const abRows = ab.length ? ab.map(r => `<tr>
        <td><strong>${esc(r.name)}</strong></td>
        <td class="num">${pct(r.accuracy)}</td>
        <td class="num">${r.macro_f1 == null ? "—" : num(r.macro_f1, 3)}</td>
        <td class="num">${r.p95_ms == null ? "—" : ms(r.p95_ms)}</td>
        <td class="muted small">${esc(r.note || "")}</td>
      </tr>`).join("") : `<tr><td colspan="5" class="empty">该 Agent 未配置 A/B 或无产物</td></tr>`;
    const abl = agent.ablation_rows || [];
    const ablRows = abl.length ? abl.map(r => `<tr>
        <td><strong>${esc(r.name)}</strong></td>
        <td class="num">${pct(r.hit_at_2)}</td>
        <td class="num">${num(r.mrr_at_8, 3)}</td>
        <td class="num">${ms(r.avg_ms)}</td>
      </tr>`).join("") : "";
    box.innerHTML = `
      <h3>A/B 对照</h3>
      <p class="hint">${esc((agent.ab || {}).dimension || "无")} · ${esc((agent.ab || {}).reason || "")}</p>
      <table><thead><tr><th>方案</th><th class="num">准确率</th><th class="num">macro-F1</th><th class="num">P95</th><th>备注</th></tr></thead>
      <tbody>${abRows}</tbody></table>
      ${abl.length ? `<h3>消融对照</h3><table><thead><tr><th>配置</th><th class="num">hit@2</th><th class="num">MRR@8</th><th class="num">平均耗时</th></tr></thead><tbody>${ablRows}</tbody></table>` : ""}`;
    return;
  }
  if (state.tab === "trace") {
    const trace = agent.trace || {};
    if (trace.level === "node" && trace.sessions && trace.sessions.length) {
      box.innerHTML = `
        <p class="hint">${esc(trace.note)}</p>
        <div style="margin-bottom:12px"><select id="trace-session">
          ${trace.sessions.map(s => `<option value="${esc(s.session_id)}">${esc(s.case_id)} · ${s.events} 事件 · ${s.passed ? "PASS" : "FAIL"}</option>`).join("")}
        </select></div>
        <div class="waterfall" id="waterfall"></div>`;
      renderWaterfall(trace.sessions[0].session_id, trace.events || {});
      const select = $("#trace-session");
      if (select) select.addEventListener("change", () => renderWaterfall(select.value, trace.events || {}));
    } else if (trace.level === "node") {
      box.innerHTML = `<p class="hint">${esc(trace.note)}</p>${renderNodeTraceTable(agent)}`;
    } else {
      box.innerHTML = `<div class="empty">${esc(trace.note || "暂无节点级 trace")}<br><span class="muted small">Trace 级别：${esc(trace.level || "none")} · 证据：${esc(agent.evidence_text || "—")}</span></div>`;
    }
    return;
  }
  box.innerHTML = `
    <div class="kv">
      <span>成熟度 <b>${statusPill(agent.status).replace(/<[^>]+>/g, "")}</b></span>
      <span>回归套件 <b>${esc(agent.regression_suite)}</b></span>
      <span>A/B 维度 <b>${esc((agent.ab || {}).dimension || "不适用")}</b></span>
    </div>
    <p class="hint" style="margin-top:12px">${esc((agent.ab || {}).reason || "")}</p>
    <p class="hint">${esc((agent.trace || {}).note || "")}</p>`;
}

function renderNodeTraceTable(agent){
  const rows = agent.nodes || [];
  if (!rows.length) return '<div class="empty">没有节点数据</div>';
  return `<table><thead><tr><th>节点</th><th>状态</th><th class="num">执行次数</th><th class="num">失败</th><th class="num">累计耗时</th><th>证据</th></tr></thead>
    <tbody>${rows.map(n => `<tr>
      <td><strong>${esc(n.name)}</strong><div class="mono muted small">${esc(n.id)}</div></td>
      <td>${statusPill(n.status)}</td>
      <td class="num">${n.events || 0}</td>
      <td class="num">${n.failures || 0}</td>
      <td class="num">${n.duration_ms == null ? "—" : ms(n.duration_ms)}</td>
      <td>${evidenceBadge(n.evidence || agent.evidence, n.desc || "")}</td>
    </tr>`).join("")}</tbody></table>`;
}

function renderWaterfall(sessionId, eventsMap){
  const events = eventsMap[sessionId] || [];
  const box = $("#waterfall");
  if (!box) return;
  if (!events.length) { box.innerHTML = '<div class="empty">该会话没有 trace 事件</div>'; return; }
  const times = events.map(e => new Date(e.timestamp).getTime());
  const start = Math.min(...times);
  const gaps = times.map((t, i) => i === 0 ? 0 : Math.max(0, t - times[i-1]));
  const maxGap = Math.max(...gaps, 1);
  const total = Math.max(...times) - start;
  box.innerHTML = events.map((e, i) => {
    const width = gaps[i] === 0 ? 2 : Math.max(2, (gaps[i] / maxGap) * 100);
    const offset = ((times[i] - start) / Math.max(total, 1)) * 100;
    const raw = JSON.stringify(e.data || {});
    const data = raw.length > 260 ? raw.slice(0, 260) + "…" : raw;
    return `<div class="wf-row">
      <div class="wf-name" title="${esc(e.event_type)}">${esc(e.event_type)}</div>
      <div class="wf-track"><div class="wf-bar" style="left:${offset}%;width:${Math.min(width, 100-offset)}%"></div></div>
      <div class="wf-time">${i === 0 ? "0" : gaps[i] + " ms"}</div>
    </div><div class="ev-data">${esc(data)}</div>`;
  }).join("");
}

function renderABResult(result){
  if(!result) return '<span class="muted">—</span>';
  if(Array.isArray(result)){
    return result.map(item => `<div><strong>${esc(item.variant)}</strong> ${esc(item.summary)}</div>`).join("");
  }
  return Object.entries(result).map(([name, item]) => {
    const rate = item.pass_rate == null ? "—" : (item.pass_rate * 100).toFixed(0) + "%";
    const latency = item.avg_latency_ms == null ? "—" : Math.round(item.avg_latency_ms) + "ms";
    const tokens = item.avg_tokens == null ? "—" : Math.round(item.avg_tokens) + "tok";
    return `<div><strong>${esc(name)}</strong> ${rate} · ${latency} · ${tokens}</div>`;
  }).join("");
}

function renderAB(){
  const rows = DATA.ab_matrix || [];
  $("#main").innerHTML = `
    <div class="panel">
      <h2>A/B 规划矩阵</h2>
      <p class="hint">不是所有 Agent 都需要 A/B：有并行候选实现才做 A/B；确定性策略做回归；单体能力做质量回归。</p>
      <table>
        <thead><tr><th>项目 / Agent</th><th>能力</th><th>需要 A/B</th><th>对比维度</th><th>候选</th><th>原因</th><th>结果（同题 A/B）</th><th>状态</th></tr></thead>
        <tbody>${rows.map(r => `<tr>
          <td><strong>${esc(r.agent)}</strong><div class="muted small">${esc(r.project)}</div></td>
          <td class="small">${esc(r.capability)}</td>
          <td>${r.needed ? '<span class="pill info">需要</span>' : '<span class="pill na">不需要</span>'}</td>
          <td>${esc(r.dimension)}</td>
          <td class="mono small">${esc((r.variants || []).join(" / ") || "—")}</td>
          <td class="muted small">${esc(r.reason)}</td>
          <td class="small">${renderABResult(r.result)}</td>
          <td>${r.status === "已实现" ? '<span class="pill pass">已实现</span>' : r.status === "不建议" ? '<span class="pill na">不建议</span>' : '<span class="pill warn">待补齐</span>'}</td>
        </tr>`).join("")}</tbody>
      </table>
    </div>`;
}

function render(){
  $("#subtitle").textContent = `数据源：各项目最新评测产物 · 生成于 ${DATA.generated_at} · 只读看板`;
  renderSidebar();
  document.querySelectorAll(".topnav button").forEach(b => {
    b.classList.toggle("active", b.dataset.action === state.view);
  });
  if (state.view === "overview") renderOverview();
  else if (state.view === "ab") renderAB();
  else renderProject();
}

document.addEventListener("click", (event) => {
  const el = event.target.closest("[data-action]");
  if (!el) return;
  const action = el.dataset.action;
  if (action === "overview") { state.view = "overview"; state.project = null; }
  else if (action === "ab") { state.view = "ab"; }
  else if (action === "project") {
    state.view = "project";
    state.project = el.dataset.project;
    state.agent = null;
    state.tab = "regression";
    state.node = null;
  } else if (action === "agent") {
    state.agent = el.dataset.agent;
    state.tab = "regression";
    state.node = null;
  } else if (action === "tab") {
    state.tab = el.dataset.tab;
  } else if (action === "node") {
    const project = projectOf(state.project);
    const agent = project && agentOf(project, state.agent);
    const node = agent && agent.nodes.find(n => n.id === el.dataset.node);
    if (node) {
      $("#node-detail").innerHTML = `<strong>${esc(node.name)}</strong> · <span class="mono">${esc(node.id)}</span> · ${statusPill(node.status)} ${evidenceBadge(node.evidence || agent.evidence, agent.evidence_note)} · 事件 ${node.events} · 失败 ${node.failures}${node.duration_ms != null ? " · 累计 " + ms(node.duration_ms) : ""}<div style="margin-top:5px">${esc((node.desc || "") + (node.kind === "branch" ? "（分支节点）" : ""))}</div>`;
      return;
    }
  }
  render();
});

render();
</script>
</body>
</html>
"""


def render(output: Path | str | None = None, payload: dict[str, Any] | None = None) -> Path:
    data = payload if payload is not None else build_payload()
    target = Path(output) if output is not None else REPORTS_DIR / "latest.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(data, ensure_ascii=False, default=str).replace("</", "<\\/")
    html = _TEMPLATE.replace("__DATA__", encoded)
    target.write_text(html, encoding="utf-8")
    (target.parent / "index.html").write_text(html, encoding="utf-8")
    return target


if __name__ == "__main__":
    print(render())
