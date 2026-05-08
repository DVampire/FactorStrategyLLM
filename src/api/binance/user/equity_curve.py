"""权益曲线表 — 存储 + User Data Stream ACCOUNT_UPDATE 余额推送。"""

import sqlite3
from typing import List, Optional

from src.logger import logger
from src.api.binance.types import Database


class EquityCurveDatabase(Database):
    """权益曲线存储 + WebSocket 实时采集。

    WS 事件: ACCOUNT_UPDATE → a.B[] (余额变化)
    每次余额更新自动写入一条权益快照。
    """

    WS_TYPE = "futures"

    _COLS = [
        "timestamp", "symbol", "balance_usdt", "equity",
        "initial_equity", "return_pct", "unrealized_pnl",
    ]

    def create_table(self, conn: sqlite3.Connection):
        conn.execute("""
            CREATE TABLE IF NOT EXISTS equity_curve (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp       TEXT    NOT NULL,
                symbol          TEXT    NOT NULL DEFAULT '',
                balance_usdt    REAL    DEFAULT 0,
                equity          REAL    DEFAULT 0,
                initial_equity  REAL    DEFAULT 0,
                return_pct      REAL    DEFAULT 0,
                unrealized_pnl  REAL    DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_equity_curve_symbol_ts
            ON equity_curve (symbol, timestamp ASC)
        """)

    def insert(self, record: dict) -> int:
        """插入一条权益曲线数据点，返回自增 id。"""
        return self._generic_insert("equity_curve", self._COLS, record)

    def query(
        self,
        symbol: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        max_points: int = 2000,
    ) -> List[dict]:
        """查询权益曲线，自动降采样至 max_points 个数据点。"""
        clauses: List[str] = []
        params: list = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol)
        if start:
            clauses.append("timestamp >= ?")
            params.append(start)
        if end:
            clauses.append("timestamp <= ?")
            params.append(end)
        where = self._build_where(clauses)

        with self._connect() as conn:
            total = conn.execute(
                f"SELECT COUNT(*) FROM equity_curve {where}", params
            ).fetchone()[0]
            if total == 0:
                return []

            step = max(1, total // max_points)
            cur = conn.execute(
                f"""
                SELECT timestamp, symbol, balance_usdt, equity, initial_equity,
                       return_pct, unrealized_pnl
                FROM equity_curve {where}
                ORDER BY timestamp ASC
                """,
                params,
            )
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()

        return [
            dict(zip(cols, row))
            for i, row in enumerate(rows)
            if i == 0 or i == len(rows) - 1 or i % step == 0
        ]

    def get_current(self) -> Optional[dict]:
        """返回最新的权益快照（供实时状态查询）。"""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT timestamp, symbol, balance_usdt, equity, initial_equity, "
                "return_pct, unrealized_pnl "
                "FROM equity_curve ORDER BY timestamp DESC LIMIT 1",
            )
            row = cur.fetchone()
            if not row:
                return None
            cols = [d[0] for d in cur.description]
            return dict(zip(cols, row))

    # ------------------------------------------------------------------
    # 采集器接口 — ACCOUNT_UPDATE 余额部分
    # ------------------------------------------------------------------

    def handle_ws(self, data: dict):
        """处理 ACCOUNT_UPDATE 事件，提取 USDT 余额写入权益快照。"""
        if data.get("e") != "ACCOUNT_UPDATE":
            return
        ts = self._ts_ms_to_str(data.get("E", 0))
        for b in data.get("a", {}).get("B", []):
            asset = b.get("a", "")
            if asset != "USDT":
                continue
            balance = float(b.get("wb", 0))
            cross_wallet = float(b.get("cw", 0))
            # unrealized PnL across all positions (sum from P[] array)
            unrealized = sum(
                float(p.get("up", 0))
                for p in data.get("a", {}).get("P", [])
            )
            equity = balance + unrealized
            record = {
                "timestamp": ts,
                "symbol": "",
                "balance_usdt": balance,
                "equity": equity,
                "unrealized_pnl": unrealized,
            }
            self.insert(record)
            logger.debug("[WS-Equity] USDT balance=%.4f equity=%.4f unrealized=%.4f",
                         balance, equity, unrealized)
