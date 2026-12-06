"""全链路 Trace 存储 + 事件标准化。

和 observability/trace.py 对齐：
- TraceStore：按 session_id 存储本轮所有事件（意图识别 / 工具调用 / RAG 检索 / 模型调用 / 成本）
- TraceEventNormalizer：把不同来源的事件标准化成统一结构（递归脱敏 + 分类）
- 查询接口：get_trace / list_traces

本课次演化：
- trace-store：TraceStore + TraceEventNormalizer
- final-rehearsal：终态全链路 Trace

被谁调用：agents/customer_service_agent.py chat()（每个阶段都 add）、api/routes.py /trace 端点
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


TRACE_SCHEMA_VERSION = "trace_v1"

# Trace 落盘位置：默认与评测中台共用一个 SQLite 文件，便于看板按 session 回放。
# 可用 AGENT_TRACE_DB_PATH 单独覆盖；测试可用 ":memory:" 关闭持久化。
_TRACE_DDL = """
CREATE TABLE IF NOT EXISTS trace_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    event_type  TEXT NOT NULL,
    timestamp   TEXT NOT NULL,
    data_json   TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_trace_session ON trace_events(session_id, id);
"""


def trace_db_path() -> Path:
    raw = os.getenv("AGENT_TRACE_DB_PATH") or os.getenv("AGENT_EVAL_DB_PATH")
    if raw:
        return Path(raw)
    return Path(__file__).resolve().parents[1] / "data" / "eval_center.db"


@dataclass
class TraceEvent:
    """单个 Trace 事件。"""
    event_type: str  # intent / tool_call / rag_retrieval / model_call / cost / security / clarification
    timestamp: str
    data: dict[str, Any] = field(default_factory=dict)
    session_id: str = ""


class TraceEventNormalizer:
    """事件标准化器——把不同来源的事件统一成 TraceEvent。

    核心能力：
    1. 递归脱敏：driverId / bankAccount / phone 等敏感字段替换成 ***
    2. 分类：根据 event_type 决定保留哪些字段
    3. 截断：超长字符串截断到 500 字符
    """

    SENSITIVE_KEYS = {"driverid", "bankaccount", "phone", "mobile", "idcard", "password", "token"}

    def normalize(self, event_type: str, data: dict[str, Any], session_id: str = "") -> TraceEvent:
        """标准化事件。"""
        sanitized = self._sanitize(data)
        return TraceEvent(
            event_type=event_type,
            timestamp=datetime.now().isoformat(),
            data=sanitized,
            session_id=session_id,
        )

    def _sanitize(self, data: Any) -> Any:
        """递归脱敏 + 截断。"""
        if isinstance(data, dict):
            result = {}
            for key, value in data.items():
                if key.lower() in self.SENSITIVE_KEYS:
                    result[key] = "***"
                else:
                    result[key] = self._sanitize(value)
            return result
        if isinstance(data, list):
            return [self._sanitize(item) for item in data[:20]]  # 列表最多 20 条
        if isinstance(data, str) and len(data) > 500:
            return data[:500] + "...[truncated]"
        return data


class TraceStore:
    """全链路 Trace 存储。

    内存缓存 + SQLite 落盘：进程重启后仍能按 session_id 回放。
    落盘失败不影响业务（观测层不能把主链路拖垮）。
    """

    def __init__(self, db_path: str | Path | None = None, persist: bool = True) -> None:
        self._traces: dict[str, list[TraceEvent]] = {}
        self._lock = threading.Lock()
        self._db_lock = threading.Lock()
        self._normalizer = TraceEventNormalizer()
        self._persist = persist and str(db_path) != ":memory:"
        self._db_path = Path(db_path) if db_path is not None else trace_db_path()
        if self._persist:
            self._ensure_table()

    # —— 落盘辅助 ——

    def _ensure_table(self) -> None:
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(str(self._db_path), timeout=10)
            try:
                connection.executescript(_TRACE_DDL)
                connection.commit()
            finally:
                connection.close()
        except Exception:  # noqa: BLE001 —— 观测层降级，不影响主链路
            pass

    def _write(self, event: TraceEvent) -> None:
        if not self._persist:
            return
        try:
            with self._db_lock:
                connection = sqlite3.connect(str(self._db_path), timeout=10)
                try:
                    connection.execute(
                        "INSERT INTO trace_events(session_id, event_type, timestamp, data_json)"
                        " VALUES (?, ?, ?, ?)",
                        (
                            event.session_id,
                            event.event_type,
                            event.timestamp,
                            json.dumps(event.data, ensure_ascii=False, default=str),
                        ),
                    )
                    connection.commit()
                finally:
                    connection.close()
        except Exception:  # noqa: BLE001
            pass

    def add(self, session_id: str, event_type: str, data: dict[str, Any]) -> None:
        """添加一个 Trace 事件。"""
        event = self._normalizer.normalize(event_type, data, session_id)
        with self._lock:
            self._traces.setdefault(session_id, []).append(event)
        self._write(event)

    def get(self, session_id: str) -> list[dict[str, Any]]:
        """获取某个会话的所有 Trace 事件（内存优先，重启后回落到 SQLite）。"""
        with self._lock:
            if session_id in self._traces:
                return [
                    {"event_type": e.event_type, "timestamp": e.timestamp, "data": e.data}
                    for e in self._traces[session_id]
                ]
        if not self._persist:
            return []
        try:
            connection = sqlite3.connect(str(self._db_path), timeout=10)
            try:
                rows = connection.execute(
                    "SELECT event_type, timestamp, data_json FROM trace_events"
                    " WHERE session_id = ? ORDER BY id",
                    (session_id,),
                ).fetchall()
            finally:
                connection.close()
        except Exception:  # noqa: BLE001
            return []
        return [
            {
                "event_type": row[0],
                "timestamp": row[1],
                "data": json.loads(row[2] or "{}"),
            }
            for row in rows
        ]

    def list_sessions(self, limit: int = 50) -> list[str]:
        """列出最近的会话 ID（内存 + 落盘去重）。"""
        with self._lock:
            memory_sessions = list(self._traces.keys())
        disk_sessions: list[str] = []
        if self._persist:
            try:
                connection = sqlite3.connect(str(self._db_path), timeout=10)
                try:
                    rows = connection.execute(
                        "SELECT session_id, MAX(id) AS last_id FROM trace_events"
                        " GROUP BY session_id ORDER BY last_id DESC LIMIT ?",
                        (limit,),
                    ).fetchall()
                finally:
                    connection.close()
                disk_sessions = [row[0] for row in reversed(rows)]
            except Exception:  # noqa: BLE001
                disk_sessions = []
        merged: list[str] = []
        for session in [*disk_sessions, *memory_sessions]:
            if session not in merged:
                merged.append(session)
        return merged[-limit:]

    def clear(self, session_id: str | None = None) -> None:
        """清空某个会话或全部 Trace（内存 + 落盘）。"""
        with self._lock:
            if session_id:
                self._traces.pop(session_id, None)
            else:
                self._traces.clear()
        if not self._persist:
            return
        try:
            with self._db_lock:
                connection = sqlite3.connect(str(self._db_path), timeout=10)
                try:
                    if session_id:
                        connection.execute(
                            "DELETE FROM trace_events WHERE session_id = ?", (session_id,)
                        )
                    else:
                        connection.execute("DELETE FROM trace_events")
                    connection.commit()
                finally:
                    connection.close()
        except Exception:  # noqa: BLE001
            pass


# 模块级单例
_trace_store: TraceStore | None = None


def get_trace_store() -> TraceStore:
    """获取 TraceStore 单例。"""
    global _trace_store
    if _trace_store is None:
        _trace_store = TraceStore()
    return _trace_store


def record_trace_events(
    session_id: str, events: tuple[tuple[str, dict[str, Any]], ...]
) -> None:
    """把模块返回的公开 trace 事件统一写入 TraceStore（同款入口）。"""

    trace_store = get_trace_store()
    for event_type, payload in events:
        trace_store.add(session_id, event_type, payload)


def public_trace_summary(
    session_id: str, *, include_hidden_cot_flag: bool = True
) -> dict[str, Any]:
    """生成响应里的公开 trace 摘要，不暴露隐藏推理或敏感原文。"""

    summary: dict[str, Any] = {
        "schema_version": TRACE_SCHEMA_VERSION,
        "event_count": len(get_trace_store().get(session_id)),
        "public_trace_only": True,
    }
    if include_hidden_cot_flag:
        summary["hidden_cot_exposed"] = False
    return summary
