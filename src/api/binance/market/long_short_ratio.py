import sqlite3
from datetime import datetime
from typing import List

from src.logger import logger
from src.api.binance.types import Database


# ======================================================================
# 多空比 (Long/Short Ratio)
# ======================================================================

class LongShortRatioDatabase(Database):
    """多空比存储。三种类型合并在一张表，用 type 字段区分:
    - global_account: 全市场多空账户比
    - top_account:    大户多空账户比
    - top_position:   大户多空持仓比
    """

    _ENDPOINTS = {
        "global_account": "/futures/data/globalLongShortAccountRatio",
        "top_account":    "/futures/data/topLongShortAccountRatio",
        "top_position":   "/futures/data/topLongShortPositionRatio",
    }

    def create_table(self, conn: sqlite3.Connection):
        conn.execute("""
            CREATE TABLE IF NOT EXISTS long_short_ratio (
                symbol           TEXT NOT NULL,
                timestamp        TEXT NOT NULL,
                type             TEXT NOT NULL,
                long_short_ratio REAL NOT NULL,
                long_account     REAL DEFAULT 0,
                short_account    REAL DEFAULT 0,
                PRIMARY KEY (symbol, timestamp, type)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_ls_symbol_ts
            ON long_short_ratio (symbol, type, timestamp DESC)
        """)

    def upsert(self, symbol: str, records: List[dict]):
        """写入多空比记录。"""
        if not records:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO long_short_ratio
                    (symbol, timestamp, type, long_short_ratio, long_account, short_account)
                VALUES (:symbol, :timestamp, :type, :long_short_ratio, :long_account, :short_account)
                """,
                [
                    {
                        "symbol": symbol,
                        "timestamp": r["timestamp"],
                        "type": r["type"],
                        "long_short_ratio": float(r["long_short_ratio"]),
                        "long_account": float(r.get("long_account", 0)),
                        "short_account": float(r.get("short_account", 0)),
                    }
                    for r in records
                ],
            )
            conn.commit()

    def attach(self, symbol: str, bars: List[dict]):
        """Backward-fill: 全市场多空账户比 (global_account)。"""
        self._backward_fill(
            bars, symbol,
            sql="SELECT timestamp, long_short_ratio, long_account, short_account "
                "FROM long_short_ratio "
                "WHERE symbol = ? AND type = 'global_account' AND timestamp <= ? "
                "ORDER BY timestamp ASC",
            fields=["long_short_ratio", "long_account", "short_account"],
        )

    def download(self, symbol: str, start: datetime, end: datetime,
                 period: str = "5m") -> int:
        """下载全部 3 种多空比。"""
        sym = symbol.upper()
        logger.info("[LongShortRatio] 下载 %s (%s)", sym, period)
        total = 0

        for ls_type, endpoint in self._ENDPOINTS.items():
            raw = self._download_futures_hist(endpoint, sym, start, end, period=period)
            if not raw:
                continue

            records = [
                {
                    "timestamp": self._ts_ms_to_str(int(item["timestamp"])),
                    "type": ls_type,
                    "long_short_ratio": float(item["longShortRatio"]),
                    "long_account": float(item.get("longAccount", 0)),
                    "short_account": float(item.get("shortAccount", 0)),
                }
                for item in raw
            ]
            self.upsert(sym, records)
            total += len(records)

        logger.info("[LongShortRatio] %s: 已保存 %d 条", sym, total)
        return total

    # ------------------------------------------------------------------
    # 采集器接口（REST 轮询，无 WS 流）
    # ------------------------------------------------------------------

    POLL_INTERVAL = 300

    def poll(self, symbols: List[str]):
        for symbol in symbols:
            sym = symbol.upper()
            for ls_type, endpoint in self._ENDPOINTS.items():
                url = (
                    f"https://fapi.binance.com{endpoint}"
                    f"?symbol={sym}&period=5m&limit=1"
                )
                raw = self._rest_get(url)
                if not raw or not isinstance(raw, list) or len(raw) == 0:
                    continue
                item = raw[-1]
                record = {
                    "timestamp": self._ts_ms_to_str(int(item["timestamp"])),
                    "type": ls_type,
                    "long_short_ratio": float(item["longShortRatio"]),
                    "long_account": float(item.get("longAccount", 0)),
                    "short_account": float(item.get("shortAccount", 0)),
                }
                self.upsert(sym, [record])
            logger.debug("[LS-Poll] %s: 已更新", sym)
