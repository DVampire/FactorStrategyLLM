"""LLM 路由决策表。"""

import sqlite3
from datetime import datetime, timezone
from typing import List, Optional

from src.api.binance.types import Database


class StrategyDecisionsDatabase(Database):
    """策略决策存储：记录每次 LLM 路由选择的策略、信号、评分等。"""

    _COLS = [
        "timestamp", "symbol", "selected_strategy",
        "signal", "price", "current_pos", "equity", "atr",
        "leverage", "quantity", "notional", "take_profit", "stop_loss",
        "score", "hold_bars", "cooldown", "consecutive_losses",
        "status", "note", "reasoning",
        # JSON string of per-bar factor snapshot (for backtest analysis)
        "factors_json",
        # factor_analysis_html 已迁移到 latest_state 表（UPSERT），不再写入此处
        "agent_active_strategy", "agent_reasoning",
        "agent_hold_bars_remaining", "agent_period_pnl_pct",
        "agent_period_trades", "agent_pending_switch",
    ]

    def create_table(self, conn: sqlite3.Connection):
        conn.execute("""
            CREATE TABLE IF NOT EXISTS strategy_decisions (
                id                    INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp             TEXT    NOT NULL,
                symbol                TEXT    DEFAULT '',
                selected_strategy     TEXT    NOT NULL DEFAULT '',
                signal                TEXT    DEFAULT '',
                price                 REAL    DEFAULT 0,
                current_pos           REAL    DEFAULT 0,
                equity                REAL    DEFAULT 0,
                atr                   REAL    DEFAULT 0,
                leverage              INTEGER DEFAULT 1,
                quantity              REAL    DEFAULT 0,
                notional              REAL    DEFAULT 0,
                take_profit           REAL,
                stop_loss             REAL,
                score                 REAL    DEFAULT 0,
                hold_bars             INTEGER DEFAULT 0,
                cooldown              INTEGER DEFAULT 0,
                consecutive_losses    INTEGER DEFAULT 0,
                status                TEXT    DEFAULT '',
                note                  TEXT    DEFAULT '',
                reasoning             TEXT    DEFAULT '',
                factors_json          TEXT    DEFAULT '',
                factor_analysis_html  TEXT    DEFAULT '',
                agent_active_strategy TEXT    DEFAULT '',
                agent_reasoning       TEXT    DEFAULT '',
                agent_hold_bars_remaining INTEGER DEFAULT 0,
                agent_period_pnl_pct  REAL    DEFAULT 0,
                agent_period_trades   INTEGER DEFAULT 0,
                agent_pending_switch  INTEGER DEFAULT 0
            )
        """)
        # For existing DBs, add missing columns safely.
        try:
            cur = conn.execute("PRAGMA table_info(strategy_decisions)")
            existing = {row[1] for row in cur.fetchall()}  # row[1] = name
            if "factors_json" not in existing:
                conn.execute("ALTER TABLE strategy_decisions ADD COLUMN factors_json TEXT DEFAULT ''")
            if "factor_analysis_html" not in existing:
                conn.execute("ALTER TABLE strategy_decisions ADD COLUMN factor_analysis_html TEXT DEFAULT ''")
        except Exception:
            # Best-effort: schema migration should not break runtime.
            pass
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_strategy_decisions_ts
            ON strategy_decisions (timestamp DESC)
        """)

    def insert(self, record: dict) -> int:
        """插入一条策略决策记录，返回自增 id。"""
        r = dict(record)
        if "timestamp" not in r:
            r["timestamp"] = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        return self._generic_insert("strategy_decisions", self._COLS, r)

    def query(
        self,
        symbol: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> List[dict]:
        """查询 LLM 路由决策记录。"""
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
        params += [limit, offset]
        with self._connect() as conn:
            cur = conn.execute(
                f"SELECT * FROM strategy_decisions {where} "
                f"ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                params,
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # enrich 接口
    # ------------------------------------------------------------------

    def attach(self, symbol: str, bars: List[dict]):
        """Backward-fill: 对每个 bar 附加最近的策略决策。"""
        if not bars:
            return
        sym = symbol.upper()
        end_ts = bars[-1]["timestamp"]

        clauses = ["timestamp <= ?"]
        params: list = [end_ts]
        if sym:
            clauses.append("symbol = ?")
            params.append(sym)
        where = self._build_where(clauses)

        with self._connect() as conn:
            cur = conn.execute(
                f"SELECT * FROM strategy_decisions {where} "
                "ORDER BY timestamp ASC",
                params,
            )
            cols = [d[0] for d in cur.description]
            records = [dict(zip(cols, row)) for row in cur.fetchall()]

        if not records:
            for bar in bars:
                bar["decision"] = None
            return

        idx = 0
        n = len(records)
        last_dec: Optional[dict] = None
        for bar in bars:
            ts = bar["timestamp"]
            while idx < n - 1 and records[idx + 1]["timestamp"] <= ts:
                idx += 1
            if records[idx]["timestamp"] <= ts:
                last_dec = records[idx]
            bar["decision"] = dict(last_dec) if last_dec else None

    def cleanup(self, keep_count: int = 5000):
        """清理旧的策略决策记录，只保留最近 keep_count 条。"""
        with self._connect() as conn:
            conn.execute(
                """
                DELETE FROM strategy_decisions
                WHERE id NOT IN (
                    SELECT id FROM strategy_decisions ORDER BY id DESC LIMIT ?
                )
                """,
                (keep_count,),
            )
            conn.commit()
