"""司机域：运力业务后端事实服务（FastAPI，端口 8082）。

只读数据中台真实库，不再返回手写 Mock 数据：
  - 卡券列表 / 核销记录 / 收入：默认直连中台 MySQL，连不上时回退中台 SQLite 快照（ods_coupon_driver）
  - 活动完成度 / 活动资格 / 单量 / 退款：中台暂未提供对应事实，接口返回 503
    （源表 refund_amount 全为 0，没有退款流水）

安全边界保持不变：
  - Dependency 验 X-Agent-Service-Token，缺失/错配 → 403
  - 每个端点从 Header 读 X-Agent-Driver-Id（身份委托），必须和 URL 里的 driver_id 匹配
  - 身份委托下查不到 → 404（和越权统一口径，Agent 侧保守判 user_matched=False）

配置：
  DRIVER_FACT_DB_URL  中台 MySQL 连接串，默认 mysql://nl2sql_ro@127.0.0.1:3306/ride_platform
  DRIVER_FACT_DB      中台 SQLite 快照路径，默认 ../../ride-data-platform/data/ride_platform.db（MySQL 不可用时兜底）

启动：  uvicorn driver_service_mock:app --host 0.0.0.0 --port 8082
"""

from __future__ import annotations

import os
import re
import sqlite3
from datetime import date, timedelta
from pathlib import Path as FilePath
from typing import Any
from urllib.parse import unquote, urlparse

from fastapi import Depends, FastAPI, Header, HTTPException, Path, Query, Request
from pydantic import BaseModel

try:
    import pymysql
    from pymysql.cursors import DictCursor
except ImportError:  # pragma: no cover
    pymysql = None
    DictCursor = None


# ── 配置 ──
EXPECTED_SERVICE_TOKEN = os.getenv(
    "AGENT_DRIVER_SERVICE_TOKEN",
    os.getenv("AGENT_SERVICE_AUTH_TOKEN", "driver-coupon-debug-agent"),
)

BACKEND_DIR = FilePath(__file__).resolve().parent
DEFAULT_FACT_DB = BACKEND_DIR.parent.parent / "ride-data-platform" / "data" / "ride_platform.db"
# 默认直连数据中台 MySQL（只读账号）；显式设 DRIVER_FACT_DB_URL="" 时回退 SQLite 快照。
DEFAULT_FACT_DB_URL = "mysql://nl2sql_ro:nl2sql_ro123@127.0.0.1:3306/ride_platform"
FACT_DB = FilePath(os.getenv("DRIVER_FACT_DB", str(DEFAULT_FACT_DB)))
FACT_DB_URL = os.getenv("DRIVER_FACT_DB_URL", DEFAULT_FACT_DB_URL).strip()
_FACT_SOURCE = "mysql" if FACT_DB_URL else "sqlite"


def _mysql_cfg() -> dict:
    u = urlparse(FACT_DB_URL)
    return {
        "host": u.hostname or "127.0.0.1",
        "port": u.port or 3306,
        "user": unquote(u.username or "root"),
        "password": unquote(u.password or ""),
        "database": (u.path or "/ride_platform").lstrip("/"),
    }


def _db_enabled() -> bool:
    return bool(FACT_DB_URL) or FACT_DB.is_file()


def _fetch(sql: str, params: tuple = ()) -> list | None:
    """只读查询；默认走中台 MySQL，连接失败时回退 SQLite 快照。库不可用返回 None。"""
    global _FACT_SOURCE
    if FACT_DB_URL and pymysql is not None:
        try:
            conn = pymysql.connect(
                **_mysql_cfg(), charset="utf8mb4", autocommit=True,
                cursorclass=DictCursor, connect_timeout=3, read_timeout=5,
            )
            try:
                with conn.cursor() as cur:
                    cur.execute(sql.replace("%", "%%").replace("?", "%s"), params or ())
                    rows = list(cur.fetchall())
                    _FACT_SOURCE = "mysql"
                    return rows
            finally:
                conn.close()
        except pymysql.Error:
            pass  # 中台 MySQL 不可用时回退本地快照，保证只读查询仍可用

    if not FACT_DB.is_file():
        return None
    try:
        conn = sqlite3.connect(f"file:{FACT_DB}?mode=ro", uri=True, timeout=3)
        try:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(sql, params).fetchall()
            _FACT_SOURCE = "sqlite"
            return rows
        finally:
            conn.close()
    except sqlite3.Error:
        return None


def _require_db() -> None:
    if not _db_enabled():
        raise HTTPException(status_code=503, detail="UNAVAILABLE: fact database not found")


def _business_today() -> str | None:
    """以中台最新数据日期作为业务今天，避免真实数据被当前日期判成全部过期。"""
    rows = _fetch("SELECT MAX(dt) AS dt FROM ods_coupon_driver")
    return rows[0]["dt"] if rows and rows[0]["dt"] else None


# ── 统一响应 ──
class ApiResponse(BaseModel):
    success: bool
    data: Any | None = None
    error: str | None = None


# ── 安全依赖 ──
def verify_service_token(
    x_agent_service_token: str | None = Header(default=None, alias="X-Agent-Service-Token"),
) -> None:
    """全局验 Agent 服务身份头。缺失或错配 → 403。"""
    if not x_agent_service_token or x_agent_service_token.strip() != EXPECTED_SERVICE_TOKEN:
        raise HTTPException(status_code=403, detail="FORBIDDEN: invalid or missing X-Agent-Service-Token")


def resolve_delegated_driver(
    request: Request,
    header_driver_id: str | None = Header(default=None, alias="X-Agent-Driver-Id"),
) -> str:
    """身份委托校验：Header 里的 driver_id 必须和 URL 里的 driver_id 一致（如果 URL 里有的话）。"""
    if not header_driver_id:
        raise HTTPException(status_code=404, detail="NOT_FOUND: missing X-Agent-Driver-Id")
    url_driver_id = request.path_params.get("driver_id")
    if url_driver_id and header_driver_id.strip() != url_driver_id:
        raise HTTPException(status_code=404, detail="NOT_FOUND: driver not found or not delegated")
    return header_driver_id.strip()


# ── 真实库事实：卡券 / 核销 / 收入 ──
_COUPON_ID_RE = re.compile(r"^CP-(\d{4}-\d{2}-\d{2})-(.+)$")
COUPON_STATUS_TEXT = {
    "unused": "未使用",
    "verified": "已核销",
    "expired": "已过期",
    "refunded": "已退款",
}


def _driver_exists(driver_id: str) -> bool | None:
    rows = _fetch("SELECT 1 FROM ods_coupon_driver WHERE driver_id = ? LIMIT 1", (driver_id,))
    return None if rows is None else bool(rows)


def _db_coupons(driver_id: str, status: str | None = None) -> list[dict[str, Any]] | None:
    """按司机从真实券明细生成卡券列表；库不可用返回 None。"""
    today = _business_today()
    rows = _fetch(
        """
        SELECT dt, product_id,
               MAX(product_name)                AS product_name,
               MIN(card_start)                  AS card_start,
               MAX(card_end)                    AS card_end,
               ROUND(SUM(buy_amount), 2)        AS buy_amount,
               ROUND(SUM(redeem_orders), 2)     AS redeem_orders,
               ROUND(SUM(refund_amount), 2)     AS refund_amount
        FROM ods_coupon_driver
        WHERE driver_id = ?
        GROUP BY dt, product_id
        ORDER BY dt DESC, product_id
        """,
        (driver_id,),
    )
    if rows is None:
        return None

    coupons: list[dict[str, Any]] = []
    for r in rows:
        if (r["refund_amount"] or 0) > 0:
            state = "refunded"
        elif (r["redeem_orders"] or 0) > 0:
            state = "verified"
        elif r["card_end"] and today and r["card_end"] < today:
            state = "expired"
        else:
            state = "unused"
        coupon = {
            "driverId": driver_id,
            "couponId": f"CP-{r['dt']}-{r['product_id']}",
            "name": r["product_name"] or "卡券",
            "status": state,
            "statusText": COUPON_STATUS_TEXT[state],
            "price": r["buy_amount"] or 0,
            "validFrom": r["card_start"],
            "validTo": r["card_end"],
        }
        if state == "verified":
            coupon["verifiedAt"] = r["dt"]
        coupons.append(coupon)

    if status:
        coupons = [c for c in coupons if c["status"] == status]
    # 对话场景只展示最近 10 张，避免一次返回上百条
    return coupons[:10]


def _db_verification(coupon_id: str, driver_id: str) -> dict[str, Any] | None:
    """卡券号格式 CP-{购买日}-{商品ID}；查不到返回 None。"""
    match = _COUPON_ID_RE.match(coupon_id)
    if not match:
        return None
    dt, product_id = match.group(1), match.group(2)
    rows = _fetch(
        """
        SELECT MAX(product_name)             AS product_name,
               ROUND(SUM(redeem_orders), 2)  AS redeem_orders,
               ROUND(SUM(redeem_amount), 2)  AS redeem_amount
        FROM ods_coupon_driver
        WHERE driver_id = ? AND dt = ? AND product_id = ?
        """,
        (driver_id, dt, product_id),
    )
    if not rows or rows[0]["product_name"] is None:
        return None

    verified = (rows[0]["redeem_orders"] or 0) > 0
    fact: dict[str, Any] = {
        "couponId": coupon_id,
        "couponName": rows[0]["product_name"],
        "driverId": driver_id,
        "verified": verified,
    }
    if verified:
        # 源表没有订单号，只保留核销日期与金额，避免编造
        fact["verifiedAt"] = dt
        fact["amount"] = rows[0]["redeem_amount"] or 0
    return fact


def _range_bounds(time_range: str) -> tuple[str, str] | None:
    today = _business_today()
    if not today:
        return None
    end = date.fromisoformat(today)
    if "今日" in time_range:
        start = end
    elif "本周" in time_range:
        start = end - timedelta(days=6)
    else:
        start = end.replace(day=1)
    return start.isoformat(), end.isoformat()


def _db_income(driver_id: str, time_range: str) -> dict[str, Any] | None:
    """司机总收入取司机日事实，卡券贡献取券明细；库不可用或无数据返回 None。"""
    bounds = _range_bounds(time_range)
    if not bounds:
        return None
    rows = _fetch(
        """
        SELECT ROUND(SUM(gmv), 2)              AS total_income,
               COALESCE(SUM(completed_orders), 0) AS orders
        FROM ads_driver_day
        WHERE driver_id = ? AND dt BETWEEN ? AND ?
        """,
        (driver_id, bounds[0], bounds[1]),
    )
    if not rows or rows[0]["total_income"] is None:
        return None

    coupon_rows = _fetch(
        """
        SELECT COALESCE(ROUND(SUM(redeem_amount), 2), 0) AS coupon_income
        FROM ods_coupon_driver
        WHERE driver_id = ? AND dt BETWEEN ? AND ?
        """,
        (driver_id, bounds[0], bounds[1]),
    )
    total = rows[0]["total_income"] or 0
    coupon = (coupon_rows[0]["coupon_income"] if coupon_rows else 0) or 0
    return {
        "driverId": driver_id,
        "timeRange": time_range,
        "totalIncome": total,
        "couponIncome": coupon,
        "couponIncomePercent": round(coupon * 100.0 / total, 1) if total else 0,
        "orders": int(rows[0]["orders"] or 0),
        "ordersScope": "all",
    }


# ── App ──
app = FastAPI(title="Driver Service Facts", version="0.2")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "driver-service-facts",
        "fact_source": _FACT_SOURCE,
        "fact_db": FACT_DB_URL or str(FACT_DB),
        "db_enabled": _db_enabled(),
    }


def _not_available(fact: str) -> None:
    raise HTTPException(status_code=503, detail=f"NOT_AVAILABLE: data platform has no {fact}")


# 1. 活动完成度：中台暂无司机活动事实
@app.get(
    "/api/activities/{activity_id}/driver/{driver_id}",
    dependencies=[Depends(verify_service_token)],
    response_model=ApiResponse,
)
def get_activity_progress(
    activity_id: str = Path(...),
    driver_id: str = Path(...),
    delegated: str = Depends(resolve_delegated_driver),
) -> ApiResponse:
    _not_available("driver activity progress")


# 2. 司机单量：司机日事实（城市日校准后的合成明细）
@app.get(
    "/api/drivers/{driver_id}/orders",
    dependencies=[Depends(verify_service_token)],
    response_model=ApiResponse,
)
def get_driver_orders(
    driver_id: str = Path(...),
    range: str = Query(default="今日", description="今日 / 本周 / 本月"),
    delegated: str = Depends(resolve_delegated_driver),
) -> ApiResponse:
    _require_db()
    bounds = _range_bounds(range)
    if not bounds:
        raise HTTPException(status_code=503, detail="NO_DATA: business date not found")
    rows = _fetch(
        """
        SELECT COALESCE(SUM(completed_orders), 0) AS total_orders,
               COUNT(*) AS days
        FROM ads_driver_day
        WHERE driver_id = ? AND dt BETWEEN ? AND ?
        """,
        (driver_id, bounds[0], bounds[1]),
    )
    if not rows or not rows[0]["days"]:
        raise HTTPException(status_code=503, detail=f"NO_DATA: orders not found for {driver_id} ({range})")
    return ApiResponse(success=True, data={
        "driverId": driver_id,
        "timeRange": range,
        "totalOrders": int(rows[0]["total_orders"] or 0),
        "days": int(rows[0]["days"] or 0),
        "dataSource": "synthetic_calibrated",
    })


# 3. 活动资格：中台暂无活动与违规事实
@app.get(
    "/api/activities/{activity_id}/qualification/{driver_id}",
    dependencies=[Depends(verify_service_token)],
    response_model=ApiResponse,
)
def get_activity_qualification(
    activity_id: str = Path(...),
    driver_id: str = Path(...),
    delegated: str = Depends(resolve_delegated_driver),
) -> ApiResponse:
    _not_available("driver activity qualification")


# 4. 退款：源表 refund_amount 全为 0，没有退款流水
@app.get(
    "/api/drivers/{driver_id}/refunds",
    dependencies=[Depends(verify_service_token)],
    response_model=ApiResponse,
)
def get_driver_refunds(
    driver_id: str = Path(...),
    order_id: str | None = Query(default=None, description="指定订单号时返回单条，不传返回最近三条"),
    delegated: str = Depends(resolve_delegated_driver),
) -> ApiResponse:
    _not_available("driver refund records")


# 5. 卡券列表：真实券明细
@app.get(
    "/api/drivers/{driver_id}/coupons",
    dependencies=[Depends(verify_service_token)],
    response_model=ApiResponse,
)
def get_driver_coupons(
    driver_id: str = Path(...),
    status: str | None = Query(default=None, description="unused / verified / expired"),
    delegated: str = Depends(resolve_delegated_driver),
) -> ApiResponse:
    _require_db()
    exists = _driver_exists(driver_id)
    if exists is None:
        raise HTTPException(status_code=503, detail="UNAVAILABLE: fact database error")
    if not exists:
        raise HTTPException(status_code=404, detail=f"Driver {driver_id} not found")
    coupons = _db_coupons(driver_id, status) or []
    return ApiResponse(success=True, data=coupons)


# 6. 核销记录：按券号反查真实券明细
@app.get(
    "/api/coupons/{coupon_id}/verification",
    dependencies=[Depends(verify_service_token)],
    response_model=ApiResponse,
)
def get_coupon_verification(
    coupon_id: str = Path(...),
    delegated: str = Depends(resolve_delegated_driver),
) -> ApiResponse:
    _require_db()
    fact = _db_verification(coupon_id, delegated)
    if fact is None:
        raise HTTPException(status_code=503, detail=f"NO_DATA: verification not found for {coupon_id}")
    return ApiResponse(success=True, data=fact)


# 7. 收入统计：真实券明细汇总
@app.get(
    "/api/drivers/{driver_id}/income",
    dependencies=[Depends(verify_service_token)],
    response_model=ApiResponse,
)
def get_driver_income(
    driver_id: str = Path(...),
    range: str = Query(default="本月", description="今日 / 本周 / 本月"),
    delegated: str = Depends(resolve_delegated_driver),
) -> ApiResponse:
    _require_db()
    fact = _db_income(driver_id, range)
    if fact is None:
        raise HTTPException(status_code=503, detail=f"NO_DATA: income not found for {driver_id} ({range})")
    return ApiResponse(success=True, data=fact)
