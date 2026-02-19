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
