"""运行日志采集：落文件 + 落 SQLite，供评测看板展示。

项目原来只有 `logging.getLogger(__name__)`，没有 handler，日志实际只打到 stderr，
进程退出就没了。评测中台需要回答「这次回归失败时，Agent 内部发生了什么」，
所以这里挂两个 handler：

- RotatingFileHandler：backend/logs/agent.log，需要翻全文时用
- SQLiteLogHandler：写 eval_center.db 的 log_entries，看板直接读
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import store

BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_LOG_DIR = BACKEND_DIR / "logs"

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"

# 只采集本项目的业务日志（INFO）；第三方库只保留 WARNING 及以上，避免 embedding
# 的进度条把有效信息淹掉。
_SCOPE_PREFIXES = (
    "agents",
    "api",
    "config",
    "cost",
    "degradation",
    "eval_center",
    "evals",
    "feedback",
    "hooks",
    "models",
    "observability",
    "planner",
    "policies",
    "rag",
    "safety",
    "services",
    "state",
    "store",
    "tools",
    "workflows",
)

_LOG_DDL = """
CREATE TABLE IF NOT EXISTS log_entries (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      TEXT NOT NULL,
    level   TEXT NOT NULL,
    logger  TEXT NOT NULL,
    message TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_log_ts ON log_entries(ts DESC);
"""


class _ScopeFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        if record.levelno >= logging.WARNING:
            return True
        name = record.name
        return any(name == prefix or name.startswith(prefix + ".") for prefix in _SCOPE_PREFIXES)


class SQLiteLogHandler(logging.Handler):
    """把日志写进 eval_center.db；写入失败要静默，不能反过来拖垮业务。"""

    def __init__(self, db_path: Path | str | None = None) -> None:
        super().__init__()
        self.db_path = Path(db_path) if db_path is not None else store.db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.db_path), timeout=10)
        try:
            connection.executescript(_LOG_DDL)
            connection.commit()
        finally:
            connection.close()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            connection = sqlite3.connect(str(self.db_path), timeout=10)
            try:
                connection.execute(
                    "INSERT INTO log_entries(ts, level, logger, message) VALUES (?, ?, ?, ?)",
                    (
                        datetime.now().isoformat(timespec="milliseconds"),
                        record.levelname,
                        record.name,
                        self.format(record),
                    ),
                )
                connection.commit()
            finally:
                connection.close()
        except Exception:  # noqa: BLE001
            pass


def setup_file_logging(
    log_dir: Path | str | None = None, db_path: Path | str | None = None
) -> Path:
    """幂等挂载日志 handler，返回日志文件路径。"""

    target_dir = Path(log_dir) if log_dir is not None else DEFAULT_LOG_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    log_file = target_dir / "agent.log"

    root = logging.getLogger()
    if getattr(root, "_driver_eval_logging", False):
        return log_file

    formatter = logging.Formatter(_LOG_FORMAT)

    file_handler = RotatingFileHandler(
        log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    file_handler.addFilter(_ScopeFilter())

    sqlite_handler = SQLiteLogHandler(db_path)
    sqlite_handler.setFormatter(formatter)
    sqlite_handler.addFilter(_ScopeFilter())

    root.setLevel(logging.INFO)
    root.addHandler(file_handler)
    root.addHandler(sqlite_handler)
    root._driver_eval_logging = True  # type: ignore[attr-defined]
    return log_file


def tail_file(limit: int = 200, log_dir: Path | str | None = None) -> list[str]:
    """读取日志文件末尾，供看板展示原始行。"""

    target_dir = Path(log_dir) if log_dir is not None else DEFAULT_LOG_DIR
    log_file = target_dir / "agent.log"
    if not log_file.exists():
        return []
    try:
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return lines[-limit:]
