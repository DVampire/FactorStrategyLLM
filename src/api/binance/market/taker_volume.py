import sqlite3
from datetime import datetime
from typing import List

from src.logger import logger
from src.api.binance.types import Database


# ======================================================================
# 主动买卖量 (Taker Buy/Sell Volume)
# ======================================================================

class TakerVolumeDatabase(Database):
    """主动买卖量存储。数据源: GET /futures/data/takerlongshortRatio。"""

    def create_table(self, conn: sqlite3.Connection):
        conn.execute("""
            CREATE TABLE IF NOT EXISTS taker_volume (
                symbol         TEXT NOT NULL,
                timestamp      TEXT NOT NULL,
                buy_sell_ratio REAL NOT NULL,
                buy_vol        REAL DEFAULT 0,
                sell_vol       REAL DEFAULT 0,
                PRIMARY KEY (symbol, timestamp)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_taker_symbol_ts
            ON taker_volume (symbol, timestamp DESC)
        """)

    def upsert(self, symbol: str, records: List[dict]):
        """写入主动买卖量记录。"""
        if not records:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO taker_volume
                    (symbol, timestamp, buy_sell_ratio, buy_vol, sell_vol)
                VALUES (:symbol, :timestamp, :buy_sell_ratio, :buy_vol, :sell_vol)
                """,
                [
                    {
                        "symbol": symbol,
                        "timestamp": r["timestamp"],
                        "buy_sell_ratio": float(r["buy_sell_ratio"]),
                        "buy_vol": float(r.get("buy_vol", 0)),
                        "sell_vol": float(r.get("sell_vol", 0)),
                    }
                    for r in records
                ],
            )
            conn.commit()

    def attach(self, symbol: str, bars: List[dict]):
        """Backward-fill: 附加主动买卖量比。"""
        self._backward_fill(
            bars, symbol,
            sql="SELECT timestamp, buy_sell_ratio, buy_vol, sell_vol "
                "FROM taker_volume WHERE symbol = ? AND timestamp <= ? "
                "ORDER BY timestamp ASC",
            fields=["taker_buy_sell_ratio", "taker_buy_vol", "taker_sell_vol"],
        )

    def download(self, symbol: str, start: datetime, end: datetime,
                 period: str = "5m") -> int:
        """下载主动买卖量。"""
        sym = symbol.upper()
        logger.info("[TakerVolume] 下载 %s (%s)", sym, period)

        raw = self._download_futures_hist(
            "/futures/data/takerlongshortRatio", sym, start, end, period=period,
        )
        if not raw:
            return 0

        records = [
            {
                "timestamp": self._ts_ms_to_str(int(item["timestamp"])),
                "buy_sell_ratio": float(item["buySellRatio"]),
                "buy_vol": float(item.get("buyVol", 0)),
                "sell_vol": float(item.get("sellVol", 0)),
            }
            for item in raw
        ]
        self.upsert(sym, records)
        logger.info("[TakerVolume] %s: 已保存 %d 条", sym, len(records))
        return len(records)

    # ------------------------------------------------------------------
    # 采集器接口（REST 轮询，无 WS 流）
    # ------------------------------------------------------------------

    POLL_INTERVAL = 300

    def poll(self, symbols: List[str]):
        for symbol in symbols:
            sym = symbol.upper()
            url = (
                f"https://fapi.binance.com/futures/data/takerlongshortRatio"
                f"?symbol={sym}&period=5m&limit=1"
            )
            raw = self._rest_get(url)
            if not raw or not isinstance(raw, list) or len(raw) == 0:
                continue
            item = raw[-1]
            record = {
                "timestamp": self._ts_ms_to_str(int(item["timestamp"])),
                "buy_sell_ratio": float(item["buySellRatio"]),
                "buy_vol": float(item.get("buyVol", 0)),
                "sell_vol": float(item.get("sellVol", 0)),
            }
            self.upsert(sym, [record])
            logger.debug("[Taker-Poll] %s: ratio=%.4f", sym, record["buy_sell_ratio"])
