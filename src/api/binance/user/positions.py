"""仓位快照表 — 存储 + User Data Stream ACCOUNT_UPDATE 实时推送。"""

import sqlite3
from datetime import datetime, timezone
from typing import List, Optional

from src.logger import logger
from src.api.binance.types import Database


class PositionsDatabase(Database):
    """仓位快照存储 + WebSocket 实时采集。

    WS 事件: ACCOUNT_UPDATE → a.P[] (仓位变化)
    每次收到仓位更新自动写入 DB。
    """

    WS_TYPE = "futures"

    _COLS = [
        "timestamp", "symbol", "size", "entry_price", "break_even_price",
        "mark_price", "liq_price", "margin_ratio", "margin",
        "pnl", "pnl_roi_pct", "est_funding_fee",
        "take_profit", "stop_loss", "leverage", "margin_type",
    ]

    def create_table(self, conn: sqlite3.Connection):
        conn.execute("""
            CREATE TABLE IF NOT EXISTS positions (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp       TEXT    NOT NULL,
                symbol          TEXT    NOT NULL,
                size            REAL    NOT NULL,
                entry_price     REAL    DEFAULT 0,
                break_even_price REAL   DEFAULT 0,
                mark_price      REAL    DEFAULT 0,
                liq_price       REAL    DEFAULT 0,
                margin_ratio    REAL    DEFAULT 0,
                margin          REAL    DEFAULT 0,
                pnl             REAL    DEFAULT 0,
                pnl_roi_pct     REAL    DEFAULT 0,
                est_funding_fee REAL    DEFAULT 0,
                take_profit     REAL,
                stop_loss       REAL,
                leverage        INTEGER DEFAULT 1,
                margin_type     TEXT    DEFAULT 'CROSSED'
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_positions_symbol_ts
            ON positions (symbol, timestamp DESC)
        """)

    def insert(self, record: dict) -> int:
        """插入一条仓位快照，返回自增 id。"""
        return self._generic_insert("positions", self._COLS, record)

    def query(
        self,
        symbol: Optional[str] = None,
        limit: int = 240,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> List[dict]:
        """查询仓位快照历史。"""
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
        params += [limit]
        with self._connect() as conn:
            cur = conn.execute(
                f"SELECT * FROM positions {where} ORDER BY timestamp DESC LIMIT ?",
                params,
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def get_current(self, symbol: Optional[str] = None) -> List[dict]:
        """返回每个 symbol 最新的仓位快照（仅非零仓位，供实时状态查询）。"""
        sym_clause = "AND symbol = ?" if symbol else ""
        sym_params = [symbol.upper()] if symbol else []
        with self._connect() as conn:
            cur = conn.execute(
                f"""
                SELECT p.*
                FROM positions p
                INNER JOIN (
                    SELECT symbol, MAX(timestamp) AS max_ts
                    FROM positions
                    WHERE size != 0 {sym_clause}
                    GROUP BY symbol
                ) latest ON p.symbol = latest.symbol AND p.timestamp = latest.max_ts
                WHERE p.size != 0
                ORDER BY p.symbol
                """,
                sym_params,
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # enrich 接口
    # ------------------------------------------------------------------

    def attach(self, symbol: str, bars: List[dict]):
        """Backward-fill: 对每个 bar 附加最近的仓位快照。"""
        if not bars:
            return
        sym = symbol.upper()
        end_ts = bars[-1]["timestamp"]

        with self._connect() as conn:
            cur = conn.execute(
                "SELECT * FROM positions "
                "WHERE symbol = ? AND timestamp <= ? "
                "ORDER BY timestamp ASC",
                (sym, end_ts),
            )
            cols = [d[0] for d in cur.description]
            records = [dict(zip(cols, row)) for row in cur.fetchall()]

        if not records:
            for bar in bars:
                bar["position"] = None
            return

        idx = 0
        n = len(records)
        last_pos: Optional[dict] = None
        for bar in bars:
            ts = bar["timestamp"]
            while idx < n - 1 and records[idx + 1]["timestamp"] <= ts:
                idx += 1
            if records[idx]["timestamp"] <= ts:
                last_pos = records[idx]
            bar["position"] = dict(last_pos) if last_pos else None

    # ------------------------------------------------------------------
    # 采集器接口 — ACCOUNT_UPDATE 仓位部分
    # ------------------------------------------------------------------

    def handle_ws(self, data: dict):
        """处理 ACCOUNT_UPDATE 事件，提取仓位变化写入 DB。"""
        if data.get("e") != "ACCOUNT_UPDATE":
            return
        ts = self._ts_ms_to_str(data.get("E", 0))
        for p in data.get("a", {}).get("P", []):
            sym = p.get("s", "")
            if not sym:
                continue
            record = {
                "timestamp": ts,
                "symbol": sym,
                "size": float(p.get("pa", 0)),
                "entry_price": float(p.get("ep", 0)),
                "pnl": float(p.get("up", 0)),
                "margin_type": p.get("mt", "ISOLATED"),
                "leverage": 1,
            }
            self.insert(record)
            logger.debug("[WS-Position] %s size=%.4f entry=%.2f pnl=%.4f",
                         sym, record["size"], record["entry_price"], record["pnl"])
