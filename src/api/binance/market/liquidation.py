import sqlite3
import urllib.request
import json as _json
from datetime import datetime
from typing import List, Optional

from src.logger import logger
from src.api.binance.types import Database


# ======================================================================
# 爆仓订单 (Liquidation Orders)
# ======================================================================

class LiquidationDatabase(Database):
    """全市场爆仓订单存储。

    历史 REST 接口 /fapi/v1/allForceOrders 已被 Binance 废弃。
    download() 不再请求 REST，爆仓数据仅通过 WS !forceOrder@arr 实时采集。
    """

    def __init__(self, connect, api_key: Optional[str] = None):
        super().__init__(connect)

    def create_table(self, conn: sqlite3.Connection):
        conn.execute("""
            CREATE TABLE IF NOT EXISTS liquidations (
                symbol          TEXT NOT NULL,
                timestamp       TEXT NOT NULL,
                side            TEXT NOT NULL,
                order_type      TEXT DEFAULT '',
                time_in_force   TEXT DEFAULT '',
                quantity        REAL NOT NULL,
                price           REAL NOT NULL,
                avg_price       REAL DEFAULT 0,
                status          TEXT DEFAULT '',
                PRIMARY KEY (symbol, timestamp, side, price)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_liq_symbol_ts
            ON liquidations (symbol, timestamp DESC)
        """)

    def upsert(self, symbol: str, records: List[dict]):
        """写入爆仓订单记录。"""
        if not records:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO liquidations
                    (symbol, timestamp, side, order_type, time_in_force,
                     quantity, price, avg_price, status)
                VALUES (:symbol, :timestamp, :side, :order_type, :time_in_force,
                        :quantity, :price, :avg_price, :status)
                """,
                [
                    {
                        "symbol": symbol,
                        "timestamp": r["timestamp"],
                        "side": r["side"],
                        "order_type": r.get("order_type", ""),
                        "time_in_force": r.get("time_in_force", ""),
                        "quantity": float(r["quantity"]),
                        "price": float(r["price"]),
                        "avg_price": float(r.get("avg_price", 0)),
                        "status": r.get("status", ""),
                    }
                    for r in records
                ],
            )
            conn.commit()

    def attach(self, symbol: str, bars: List[dict]):
        """对每个 bar 统计该分钟内的爆仓量（多头爆仓量 + 空头爆仓量）。"""
        if not bars:
            return
        sym = symbol.upper()
        start_ts = bars[0]["timestamp"]
        end_ts = bars[-1]["timestamp"]

        with self._connect() as conn:
            cur = conn.execute(
                "SELECT timestamp, side, quantity, price FROM liquidations "
                "WHERE symbol = ? AND timestamp >= ? AND timestamp <= ? "
                "ORDER BY timestamp ASC",
                (sym, start_ts, end_ts),
            )
            rows = cur.fetchall()

        # 按分钟聚合爆仓量 (USDT notional)
        liq_map: dict = {}  # ts_minute -> {long_liq_usd, short_liq_usd}
        for ts, side, qty, price in rows:
            minute = ts[:16] + ":00"  # 截断到分钟
            entry = liq_map.setdefault(minute, {"long": 0.0, "short": 0.0})
            notional = float(qty) * float(price)
            if side == "SELL":  # 多头被强平 → SELL
                entry["long"] += notional
            else:
                entry["short"] += notional

        for bar in bars:
            ts = bar["timestamp"]
            entry = liq_map.get(ts)
            if entry:
                bar["liq_long_usd"] = round(entry["long"], 2)
                bar["liq_short_usd"] = round(entry["short"], 2)
            else:
                bar["liq_long_usd"] = 0.0
                bar["liq_short_usd"] = 0.0

    def download(self, symbol: str, start: datetime, end: datetime,
                 **kwargs) -> int:
        """REST /fapi/v1/allForceOrders 已被 Binance 废弃，爆仓数据仅通过 WS 实时采集。"""
        logger.info("[Liquidation] REST 接口已废弃，跳过下载（实盘通过 WS 实时采集）")
        return 0

    # ------------------------------------------------------------------
    # 采集器接口
    # ------------------------------------------------------------------

    WS_TYPE = "futures"

    def streams(self, symbols: List[str]) -> List[str]:
        return [f"{s.lower()}@forceOrder" for s in symbols]

    def handle_ws(self, data: dict):
        """处理 Futures forceOrder WS 推送（公共流，无需 API Key）。"""
        if data.get("e") != "forceOrder":
            return
        order = data.get("o", {})
        sym = order.get("s", "").upper()
        if not sym:
            return
        record = {
            "timestamp": self._ts_ms_to_str(int(order.get("T", data.get("E", 0)))),
            "side": order.get("S", ""),
            "order_type": order.get("o", ""),
            "time_in_force": order.get("f", ""),
            "quantity": float(order.get("q", 0)),
            "price": float(order.get("p", 0)),
            "avg_price": float(order.get("ap", 0)),
            "status": order.get("X", ""),
        }
        self.upsert(sym, [record])
        logger.debug("[WS-Liq] %s %s qty=%.4f price=%.2f",
                      sym, record["side"], record["quantity"], record["price"])
