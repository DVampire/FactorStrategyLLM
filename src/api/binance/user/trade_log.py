"""策略行为记录表（trade_log）。"""

import sqlite3
from typing import List, Optional

from src.api.binance.types import Database


class TradeLogDatabase(Database):
    """策略行为记录存储：每次信号触发（BUY/SELL/HOLD/CLOSE）记一条。"""

    _COLS = [
        "timestamp", "symbol", "signal", "mark_price", "strategy_name",
        "quantity", "order_id", "note",
    ]

    def create_table(self, conn: sqlite3.Connection):
        conn.execute("""
            CREATE TABLE IF NOT EXISTS trade_log (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp       TEXT    NOT NULL,
                symbol          TEXT    NOT NULL,
                signal          TEXT    NOT NULL DEFAULT 'HOLD',
                mark_price      REAL    DEFAULT 0,
                strategy_name   TEXT    DEFAULT '',
                quantity        REAL    DEFAULT 0,
                order_id        INTEGER,
                note            TEXT    DEFAULT ''
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_trade_log_symbol_ts
            ON trade_log (symbol, timestamp DESC)
        """)

    def insert(self, record: dict) -> int:
        """插入一条策略行为记录，返回自增 id。"""
        return self._generic_insert("trade_log", self._COLS, record)

    # ------------------------------------------------------------------
    # enrich 接口
    # ------------------------------------------------------------------

    def attach(self, symbol: str, bars: List[dict]):
        """对每个 bar 附加该时间点的策略行为记录列表。"""
        if not bars:
            return
        sym = symbol.upper()
        start_ts = bars[0]["timestamp"]
        end_ts = bars[-1]["timestamp"]

        with self._connect() as conn:
            cur = conn.execute(
                "SELECT * FROM trade_log "
                "WHERE symbol = ? AND timestamp >= ? AND timestamp <= ? "
                "ORDER BY timestamp ASC",
                (sym, start_ts, end_ts),
            )
            cols = [d[0] for d in cur.description]
            rows = [dict(zip(cols, row)) for row in cur.fetchall()]

        log_map: dict = {}
        for r in rows:
            ts = r.get("timestamp")
            if ts:
                log_map.setdefault(ts, []).append(r)

        for bar in bars:
            bar["trade_logs"] = log_map.get(bar["timestamp"], [])

    def query(
        self,
        symbol: Optional[str] = None,
        signal: Optional[str] = None,
        strategy_name: Optional[str] = None,
        limit: int = 500,
        offset: int = 0,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> List[dict]:
        """查询策略行为记录。"""
        clauses: List[str] = []
        params: list = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol)
        if signal:
            clauses.append("signal = ?")
            params.append(signal)
        if strategy_name:
            clauses.append("strategy_name = ?")
            params.append(strategy_name)
        if start:
            clauses.append("timestamp >= ?")
            params.append(start)
        if end:
            clauses.append("timestamp <= ?")
            params.append(end)
        where = self._build_where(clauses)
        params += [limit, offset]
        with self._connect() as conn:
            cur = conn.execute(
                f"SELECT * FROM trade_log {where} ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                params,
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
