"""评测中台 SQLite 存储。

为什么落盘：原来的 TraceStore 是纯内存 dict，进程重启即丢；评测跑分也没有历史，
无法回答「这次比上次好还是差」。这里用单个 SQLite 文件承载：

- eval_runs / eval_case_results：回归、A/B、消融的每次运行
- trace_events：线上与评测共用的全链路事件（observability/trace.py 写入）
- log_entries：运行日志（eval_center/logging_capture.py 写入）
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = Path(
    os.getenv("AGENT_EVAL_DB_PATH", str(BACKEND_DIR / "data" / "eval_center.db"))
)

_DDL = """
CREATE TABLE IF NOT EXISTS eval_runs (
    run_id       TEXT PRIMARY KEY,
    suite        TEXT NOT NULL,
    started_at   TEXT NOT NULL,
    finished_at  TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    meta_json    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_eval_runs_suite ON eval_runs(suite, finished_at DESC);

CREATE TABLE IF NOT EXISTS eval_case_results (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       TEXT NOT NULL,
    case_id      TEXT NOT NULL,
    passed       INTEGER NOT NULL,
    latency_ms   REAL NOT NULL DEFAULT 0,
    tokens       INTEGER NOT NULL DEFAULT 0,
    cost_cny     REAL NOT NULL DEFAULT 0,
    failure_type TEXT NOT NULL DEFAULT 'ok',
    detail       TEXT NOT NULL DEFAULT '',
    output_json  TEXT NOT NULL DEFAULT '{}',
    checks_json  TEXT NOT NULL DEFAULT '[]',
    steps_json   TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_case_results_run ON eval_case_results(run_id);

CREATE TABLE IF NOT EXISTS trace_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    event_type  TEXT NOT NULL,
    timestamp   TEXT NOT NULL,
    data_json   TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_trace_session ON trace_events(session_id, id);

CREATE TABLE IF NOT EXISTS log_entries (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      TEXT NOT NULL,
    level   TEXT NOT NULL,
    logger  TEXT NOT NULL,
    message TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_log_ts ON log_entries(ts DESC);

CREATE TABLE IF NOT EXISTS bad_cases (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    fingerprint          TEXT NOT NULL UNIQUE,
    session_id           TEXT NOT NULL DEFAULT '',
    case_id              TEXT NOT NULL DEFAULT '',
    question             TEXT NOT NULL DEFAULT '',
    failure_type         TEXT NOT NULL DEFAULT 'unknown',
    node                 TEXT NOT NULL DEFAULT '',
    detail               TEXT NOT NULL DEFAULT '',
    expected_intent      TEXT NOT NULL DEFAULT '',
    expected_next_action TEXT NOT NULL DEFAULT '',
    runtime_context_json TEXT NOT NULL DEFAULT '{}',
    source               TEXT NOT NULL DEFAULT 'trace_scan',
    status               TEXT NOT NULL DEFAULT 'pending',
    promoted_case_id     TEXT NOT NULL DEFAULT '',
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_bad_cases_status ON bad_cases(status, created_at DESC);
"""


def db_path() -> Path:
    """当前数据库路径；测试可以用 AGENT_EVAL_DB_PATH 覆盖。"""

    raw = os.getenv("AGENT_EVAL_DB_PATH")
    return Path(raw) if raw else DEFAULT_DB_PATH


def connect(path: Path | str | None = None) -> sqlite3.Connection:
    target = Path(path) if path is not None else db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(target), timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode = WAL")
    return connection


def init_db(path: Path | str | None = None) -> Path:
    """幂等建表。trace.py / logging_capture.py 不依赖本函数，自己也会建表。"""

    target = Path(path) if path is not None else db_path()
    connection = connect(target)
    try:
        connection.executescript(_DDL)
        # 旧库兼容：eval_case_results 后加的 steps_json 列。
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(eval_case_results)")
        }
        if "steps_json" not in columns:
            connection.execute(
                "ALTER TABLE eval_case_results ADD COLUMN steps_json TEXT NOT NULL DEFAULT '[]'"
            )
        connection.commit()
    finally:
        connection.close()
    return target


def save_run(result, path: Path | str | None = None) -> None:
    """写入一次 suite 运行（含全部用例）。"""

    data = result.to_dict() if hasattr(result, "to_dict") else result
    connection = connect(path)
    try:
        connection.execute(
            "INSERT OR REPLACE INTO eval_runs"
            "(run_id, suite, started_at, finished_at, metrics_json, meta_json)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                data["run_id"],
                data["suite"],
                data["started_at"],
                data["finished_at"],
                json.dumps(data["metrics"], ensure_ascii=False, default=str),
                json.dumps(data["meta"], ensure_ascii=False, default=str),
            ),
        )
        connection.executemany(
            "INSERT INTO eval_case_results"
            "(run_id, case_id, passed, latency_ms, tokens, cost_cny,"
            " failure_type, detail, output_json, checks_json, steps_json)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    data["run_id"],
                    case["case_id"],
                    1 if case["passed"] else 0,
                    float(case.get("latency_ms") or 0),
                    int(case.get("tokens") or 0),
                    float(case.get("cost_cny") or 0),
                    case.get("failure_type") or "ok",
                    case.get("detail") or "",
                    json.dumps(case.get("output") or {}, ensure_ascii=False, default=str),
                    json.dumps(case.get("checks") or [], ensure_ascii=False, default=str),
                    json.dumps(case.get("steps") or [], ensure_ascii=False, default=str),
                )
                for case in data["cases"]
            ],
        )
        connection.commit()
    finally:
        connection.close()


def _row_to_run(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "run_id": row["run_id"],
        "suite": row["suite"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "metrics": json.loads(row["metrics_json"] or "{}"),
        "meta": json.loads(row["meta_json"] or "{}"),
    }


def latest_run(suite: str, path: Path | str | None = None) -> dict[str, Any] | None:
    connection = connect(path)
    try:
        row = connection.execute(
            "SELECT * FROM eval_runs WHERE suite = ?"
            " ORDER BY finished_at DESC, rowid DESC LIMIT 1",
            (suite,),
        ).fetchone()
    finally:
        connection.close()
    return _row_to_run(row) if row else None


def get_run(run_id: str, path: Path | str | None = None) -> dict[str, Any] | None:
    connection = connect(path)
    try:
        row = connection.execute(
            "SELECT * FROM eval_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
    finally:
        connection.close()
    return _row_to_run(row) if row else None


def list_cases(run_id: str, path: Path | str | None = None) -> list[dict[str, Any]]:
    connection = connect(path)
    try:
        rows = connection.execute(
            "SELECT * FROM eval_case_results WHERE run_id = ? ORDER BY id",
            (run_id,),
        ).fetchall()
    finally:
        connection.close()
    return [
        {
            "case_id": row["case_id"],
            "passed": bool(row["passed"]),
            "latency_ms": row["latency_ms"],
            "tokens": row["tokens"],
            "cost_cny": row["cost_cny"],
            "failure_type": row["failure_type"],
            "detail": row["detail"],
            "output": json.loads(row["output_json"] or "{}"),
            "checks": json.loads(row["checks_json"] or "[]"),
            "steps": json.loads(row["steps_json"] or "[]"),
        }
        for row in rows
    ]


def history(
    suite: str, limit: int = 20, path: Path | str | None = None
) -> list[dict[str, Any]]:
    """某 suite 的历史运行，按时间正序返回，便于画趋势。"""

    connection = connect(path)
    try:
        rows = connection.execute(
            "SELECT * FROM eval_runs WHERE suite = ?"
            " ORDER BY finished_at DESC, rowid DESC LIMIT ?",
            (suite, limit),
        ).fetchall()
    finally:
        connection.close()
    return list(reversed([_row_to_run(row) for row in rows]))


def list_trace_sessions(
    limit: int = 30, path: Path | str | None = None
) -> list[dict[str, Any]]:
    """列出有 trace 的 session 及事件数，最近的在前。"""

    connection = connect(path)
    try:
        rows = connection.execute(
            "SELECT session_id, COUNT(*) AS events, MAX(timestamp) AS last_ts"
            " FROM trace_events GROUP BY session_id ORDER BY last_ts DESC LIMIT ?",
            (limit,),
        ).fetchall()
    finally:
        connection.close()
    return [dict(row) for row in rows]


def get_trace_events(
    session_id: str, path: Path | str | None = None
) -> list[dict[str, Any]]:
    connection = connect(path)
    try:
        rows = connection.execute(
            "SELECT event_type, timestamp, data_json FROM trace_events"
            " WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
    finally:
        connection.close()
    return [
        {
            "event_type": row["event_type"],
            "timestamp": row["timestamp"],
            "data": json.loads(row["data_json"] or "{}"),
        }
        for row in rows
    ]


def get_logs(
    limit: int = 300, level: str | None = None, path: Path | str | None = None
) -> list[dict[str, Any]]:
    connection = connect(path)
    try:
        if level:
            rows = connection.execute(
                "SELECT ts, level, logger, message FROM log_entries"
                " WHERE level = ? ORDER BY id DESC LIMIT ?",
                (level, limit),
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT ts, level, logger, message FROM log_entries"
                " ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
    finally:
        connection.close()
    return [dict(row) for row in reversed(rows)]


def _bad_case_fingerprint(case: dict[str, Any]) -> str:
    raw = f"{case.get('question', '')}|{case.get('failure_type', '')}|{case.get('node', '')}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def upsert_bad_case(case: dict[str, Any], path: Path | str | None = None) -> int:
    """写入/更新失败样本池；同一问题 + 失败类型 + 节点只保留一条。"""
    init_db(path)
    fingerprint = str(case.get("fingerprint") or _bad_case_fingerprint(case))
    now = datetime.now().isoformat(timespec="seconds")
    connection = connect(path)
    try:
        connection.execute(
            """
            INSERT INTO bad_cases
            (fingerprint, session_id, case_id, question, failure_type, node, detail,
             expected_intent, expected_next_action, runtime_context_json, source,
             status, promoted_case_id, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(fingerprint) DO UPDATE SET
                question=excluded.question,
                failure_type=excluded.failure_type,
                node=excluded.node,
                detail=excluded.detail,
                expected_intent=CASE WHEN bad_cases.expected_intent=''
                    THEN excluded.expected_intent ELSE bad_cases.expected_intent END,
                expected_next_action=CASE WHEN bad_cases.expected_next_action=''
                    THEN excluded.expected_next_action ELSE bad_cases.expected_next_action END,
                runtime_context_json=excluded.runtime_context_json,
                updated_at=excluded.updated_at
            """,
            (
                fingerprint,
                str(case.get("session_id") or ""),
                str(case.get("case_id") or ""),
                str(case.get("question") or ""),
                str(case.get("failure_type") or "unknown"),
                str(case.get("node") or ""),
                str(case.get("detail") or ""),
                str(case.get("expected_intent") or ""),
                str(case.get("expected_next_action") or ""),
                json.dumps(case.get("runtime_context") or {}, ensure_ascii=False, default=str),
                str(case.get("source") or "trace_scan"),
                str(case.get("status") or "pending"),
                str(case.get("promoted_case_id") or ""),
                now,
                now,
            ),
        )
        connection.commit()
        row = connection.execute(
            "SELECT id FROM bad_cases WHERE fingerprint = ?", (fingerprint,)
        ).fetchone()
        return int(row["id"]) if row else -1
    finally:
        connection.close()


def _row_to_bad_case(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "fingerprint": row["fingerprint"],
        "session_id": row["session_id"],
        "case_id": row["case_id"],
        "question": row["question"],
        "failure_type": row["failure_type"],
        "node": row["node"],
        "detail": row["detail"],
        "expected_intent": row["expected_intent"],
        "expected_next_action": row["expected_next_action"],
        "runtime_context": json.loads(row["runtime_context_json"] or "{}"),
        "source": row["source"],
        "status": row["status"],
        "promoted_case_id": row["promoted_case_id"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def list_bad_cases(
    status: str | None = None, limit: int = 100, path: Path | str | None = None
) -> list[dict[str, Any]]:
    """列出失败样本池，默认最新在前。"""
    init_db(path)
    connection = connect(path)
    try:
        if status:
            rows = connection.execute(
                "SELECT * FROM bad_cases WHERE status = ? ORDER BY id DESC LIMIT ?",
                (status, limit),
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT * FROM bad_cases ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
    finally:
        connection.close()
    return [_row_to_bad_case(row) for row in rows]


def get_bad_case(case_pk: int, path: Path | str | None = None) -> dict[str, Any] | None:
    init_db(path)
    connection = connect(path)
    try:
        row = connection.execute(
            "SELECT * FROM bad_cases WHERE id = ?", (case_pk,)
        ).fetchone()
    finally:
        connection.close()
    return _row_to_bad_case(row) if row else None


def mark_bad_case_promoted(
    case_pk: int, promoted_case_id: str, path: Path | str | None = None
) -> None:
    """标记样本已提升为回归用例，避免重复 promote。"""
    connection = connect(path)
    try:
        connection.execute(
            "UPDATE bad_cases SET status='promoted', promoted_case_id=?, updated_at=? WHERE id=?",
            (promoted_case_id, datetime.now().isoformat(timespec="seconds"), case_pk),
        )
        connection.commit()
    finally:
        connection.close()


def mark_bad_case_dismissed(case_pk: int, path: Path | str | None = None) -> None:
    """人工审核后忽略该样本（例如正常的 off-topic 提问）。"""
    connection = connect(path)
    try:
        connection.execute(
            "UPDATE bad_cases SET status='dismissed', updated_at=? WHERE id=?",
            (datetime.now().isoformat(timespec="seconds"), case_pk),
        )
        connection.commit()
    finally:
        connection.close()


def clear_suite(suite: str, path: Path | str | None = None) -> None:
    """清空某 suite 的运行记录（调试用）。"""

    connection = connect(path)
    try:
        ids = [
            row["run_id"]
            for row in connection.execute(
                "SELECT run_id FROM eval_runs WHERE suite = ?", (suite,)
            ).fetchall()
        ]
        if ids:
            placeholders = ",".join("?" for _ in ids)
            connection.execute(
                f"DELETE FROM eval_case_results WHERE run_id IN ({placeholders})", ids
            )
            connection.execute(
                f"DELETE FROM eval_runs WHERE run_id IN ({placeholders})", ids
            )
        connection.commit()
    finally:
        connection.close()
