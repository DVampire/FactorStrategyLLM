import sqlite3
from datetime import datetime, timezone, timedelta
from typing import List, Optional

from src.logger import logger
from src.api.binance.types import Database


# ======================================================================
# 持仓量 (Open Interest)
# ======================================================================

class OpenInterestDatabase(Database):
    """历史持仓量存储。数据源: GET /futures/data/openInterestHist (5m 粒度)。"""

    def create_table(self, conn: sqlite3.Connection):
        conn.execute("""
            CREATE TABLE IF NOT EXISTS open_interest (
                symbol                  TEXT NOT NULL,
                timestamp               TEXT NOT NULL,
                sum_open_interest       REAL NOT NULL,
                sum_open_interest_value REAL DEFAULT 0,
                PRIMARY KEY (symbol, timestamp)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_oi_symbol_ts
            ON open_interest (symbol, timestamp DESC)
        """)

    def upsert(self, symbol: str, records: List[dict]):
        """写入持仓量记录。"""
        if not records:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO open_interest
                    (symbol, timestamp, sum_open_interest, sum_open_interest_value)
                VALUES (:symbol, :timestamp, :sum_open_interest, :sum_open_interest_value)
                """,
                [
                    {
                        "symbol": symbol,
                        "timestamp": r["timestamp"],
                        "sum_open_interest": float(r["sum_open_interest"]),
                        "sum_open_interest_value": float(r.get("sum_open_interest_value", 0)),
                    }
                    for r in records
                ],
            )
            conn.commit()

    def get_at(self, symbol: str, timestamp: str) -> Optional[dict]:
        """返回 <= timestamp 的最近一条 OI 快照。"""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT sum_open_interest, sum_open_interest_value FROM open_interest "
                "WHERE symbol = ? AND timestamp <= ? ORDER BY timestamp DESC LIMIT 1",
                (symbol.upper(), timestamp),
            )
            row = cur.fetchone()
            if row is None:
                return None
            return {"sum_open_interest": float(row[0]), "sum_open_interest_value": float(row[1])}

    def attach(self, symbol: str, bars: List[dict]):
        """Backward-fill: 对每个 bar 附加最近的 OI。"""
        self._backward_fill(
            bars, symbol,
            sql="SELECT timestamp, sum_open_interest, sum_open_interest_value "
                "FROM open_interest WHERE symbol = ? AND timestamp <= ? "
                "ORDER BY timestamp ASC",
            fields=["open_interest", "open_interest_value"],
        )

    def download(self, symbol: str, start: datetime, end: datetime,
                 period: str = "5m") -> int:
        """下载历史持仓量。"""
        sym = symbol.upper()
        logger.info("[OpenInterest] 下载 %s (%s)", sym, period)

        raw = self._download_futures_hist(
            "/futures/data/openInterestHist", sym, start, end, period=period,
        )
        if not raw:
            return 0

        records = [
            {
                "timestamp": self._ts_ms_to_str(int(item["timestamp"])),
                "sum_open_interest": float(item["sumOpenInterest"]),
                "sum_open_interest_value": float(item.get("sumOpenInterestValue", 0)),
            }
            for item in raw
        ]
        self.upsert(sym, records)
        logger.info("[OpenInterest] %s: 已保存 %d 条", sym, len(records))
        return len(records)

    # ------------------------------------------------------------------
    # 采集器接口（REST 轮询，无 WS 流）
    # ------------------------------------------------------------------

    POLL_INTERVAL = 60

    def poll(self, symbols: List[str]):
        for symbol in symbols:
            sym = symbol.upper()
            url = f"https://fapi.binance.com/fapi/v1/openInterest?symbol={sym}"
            data = self._rest_get(url)
            if not data:
                continue
            ts_ms = int(data.get("time", 0))
            if ts_ms == 0:
                continue
            ts_ms = (ts_ms // 60_000) * 60_000  # 截断到分钟边界，对齐 1m bar
            oi_qty = float(data.get("openInterest", 0))
            oi_value = self._estimate_oi_value(sym, oi_qty)
            record = {
                "timestamp": self._ts_ms_to_str(ts_ms),
                "sum_open_interest": oi_qty,
                "sum_open_interest_value": oi_value,
            }
            self.upsert(sym, [record])
            logger.debug("[OI-Poll] %s: %.2f (≈$%.0f)", sym, oi_qty, oi_value)

    def _estimate_oi_value(self, symbol: str, oi_qty: float) -> float:
        """用 mark price 估算 OI 的美元价值。优先从本地 basis 表取，避免额外 REST 请求。"""
        mark_price = self._get_local_mark_price(symbol)
        if mark_price and mark_price > 0:
            return round(oi_qty * mark_price, 2)

        url = f"https://fapi.binance.com/fapi/v1/premiumIndex?symbol={symbol}"
        try:
            data = self._http_get(url, timeout=5, retries=1, backoff=1.0)
            if not data:
                return 0.0
            mark_price = float(data.get("markPrice", 0))
            return round(oi_qty * mark_price, 2) if mark_price else 0.0
        except Exception:
            return 0.0

    def _get_local_mark_price(self, symbol: str) -> Optional[float]:
        """从 basis 表取最新的 mark price (contract_price)。"""
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT contract_price FROM basis "
                    "WHERE symbol = ? ORDER BY timestamp DESC LIMIT 1",
                    (symbol.upper(),),
                ).fetchone()
                return float(row[0]) if row else None
        except Exception:
            return None

    def backfill(self, symbols: List[str]):
        """启动时回填最近 3 天的 OI 历史（REST API 限最多 30 天）。"""
        now = datetime.now(tz=timezone.utc)
        start = now - timedelta(days=3)
        for symbol in symbols:
            sym = symbol.upper()
            try:
                n = self.download(sym, start, now)
                if n:
                    logger.info("[OpenInterest] %s: 回填 %d 条", sym, n)
            except Exception as e:
                logger.error("[OpenInterest] %s 回填失败: %s", sym, e)
