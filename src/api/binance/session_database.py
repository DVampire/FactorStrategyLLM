"""
Binance API - Per-session database layer

Each session gets its own SQLite file with:
1. trade_log          - 策略行为表
2. positions          - 仓位快照表
3. strategy_decisions - LLM 路由决策
4. executed_trades    - 成交记录
"""

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.api.binance.database import OHLCVDatabase


class SessionDatabase:
    """Per-session SQLite storage for trade logs, positions, decisions, and trades."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._local = threading.local()
        with self._connect() as conn:
            self._create_tables(conn)
            conn.commit()

    # ------------------------------------------------------------------
    # Connection management (same pattern as OHLCVDatabase)
    # ------------------------------------------------------------------

    @contextmanager
    def _connect(self):
        """Get a thread-local SQLite connection."""
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._local.conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield self._local.conn
        except Exception:
            self._local.conn.rollback()
            raise

    # ------------------------------------------------------------------
    # Table creation
    # ------------------------------------------------------------------

    def _create_tables(self, conn: sqlite3.Connection):
        # ===== 1. trade_log =====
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

        # ===== 2. positions =====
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

        # ===== 3. strategy_decisions =====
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
                agent_active_strategy TEXT    DEFAULT '',
                agent_reasoning       TEXT    DEFAULT '',
                agent_hold_bars_remaining INTEGER DEFAULT 0,
                agent_period_pnl_pct  REAL    DEFAULT 0,
                agent_period_trades   INTEGER DEFAULT 0,
                agent_pending_switch  INTEGER DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_strategy_decisions_ts
            ON strategy_decisions (timestamp DESC)
        """)

        # ===== 4. executed_trades =====
        conn.execute("""
            CREATE TABLE IF NOT EXISTS executed_trades (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp       TEXT    NOT NULL,
                symbol          TEXT    NOT NULL,
                side            TEXT    NOT NULL,
                signal          TEXT    DEFAULT '',
                order_type      TEXT    DEFAULT 'MARKET',
                quantity        REAL    NOT NULL,
                price           REAL    DEFAULT 0,
                leverage        INTEGER DEFAULT 1,
                notional        REAL    DEFAULT 0,
                take_profit     REAL,
                stop_loss       REAL,
                position_before REAL    DEFAULT 0,
                position_after  REAL    DEFAULT 0,
                entry_price     REAL,
                exit_price      REAL,
                realized_pnl    REAL,
                pnl_pct         REAL,
                fee             REAL    DEFAULT 0,
                strategy_name   TEXT    DEFAULT '',
                order_id        INTEGER,
                status          TEXT    DEFAULT '',
                note            TEXT    DEFAULT ''
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_executed_trades_symbol_ts
            ON executed_trades (symbol, timestamp DESC)
        """)

    # ==================================================================
    # 1. trade_log
    # ==================================================================

    _TRADE_LOG_COLS = [
        "timestamp", "symbol", "signal", "mark_price", "strategy_name",
        "quantity", "order_id", "note",
    ]

    def insert_trade_log(self, record: dict) -> int:
        """插入一条策略行为记录（BUY/SELL/HOLD/CLOSE），返回自增 id。"""
        cols = [c for c in self._TRADE_LOG_COLS if c in record]
        placeholders = ", ".join(f":{c}" for c in cols)
        col_names = ", ".join(cols)
        with self._connect() as conn:
            cur = conn.execute(
                f"INSERT INTO trade_log ({col_names}) VALUES ({placeholders})",
                {c: record[c] for c in cols},
            )
            conn.commit()
            return cur.lastrowid  # type: ignore[return-value]

    def query_trade_logs(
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
        params: List = []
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
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params += [limit, offset]
        with self._connect() as conn:
            cur = conn.execute(
                f"SELECT * FROM trade_log {where} ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                params,
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    # ==================================================================
    # 2. positions
    # ==================================================================

    _POSITION_COLS = [
        "timestamp", "symbol", "size", "entry_price", "break_even_price",
        "mark_price", "liq_price", "margin_ratio", "margin",
        "pnl", "pnl_roi_pct", "est_funding_fee",
        "take_profit", "stop_loss", "leverage", "margin_type",
    ]

    def insert_position(self, record: dict) -> int:
        """插入一条仓位快照，返回自增 id。"""
        cols = [c for c in self._POSITION_COLS if c in record]
        placeholders = ", ".join(f":{c}" for c in cols)
        col_names = ", ".join(cols)
        with self._connect() as conn:
            cur = conn.execute(
                f"INSERT INTO positions ({col_names}) VALUES ({placeholders})",
                {c: record[c] for c in cols},
            )
            conn.commit()
            return cur.lastrowid  # type: ignore[return-value]

    def query_positions(
        self,
        symbol: Optional[str] = None,
        limit: int = 240,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> List[dict]:
        """查询仓位快照历史。"""
        clauses: List[str] = []
        params: List = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol)
        if start:
            clauses.append("timestamp >= ?")
            params.append(start)
        if end:
            clauses.append("timestamp <= ?")
            params.append(end)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params += [limit]
        with self._connect() as conn:
            cur = conn.execute(
                f"SELECT * FROM positions {where} ORDER BY timestamp DESC LIMIT ?",
                params,
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    # ==================================================================
    # 3. strategy_decisions
    # ==================================================================

    _DECISION_COLS = [
        "timestamp", "symbol", "selected_strategy",
        "signal", "price", "current_pos", "equity", "atr",
        "leverage", "quantity", "notional", "take_profit", "stop_loss",
        "score", "hold_bars", "cooldown", "consecutive_losses",
        "status", "note", "reasoning",
        "agent_active_strategy", "agent_reasoning",
        "agent_hold_bars_remaining", "agent_period_pnl_pct",
        "agent_period_trades", "agent_pending_switch",
    ]

    def insert_decision(self, record: dict) -> int:
        """插入一条策略决策记录，返回自增 id。"""
        r = dict(record)
        if "timestamp" not in r:
            r["timestamp"] = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        cols = [c for c in self._DECISION_COLS if c in r]
        placeholders = ", ".join(f":{c}" for c in cols)
        col_names = ", ".join(cols)
        with self._connect() as conn:
            cur = conn.execute(
                f"INSERT INTO strategy_decisions ({col_names}) VALUES ({placeholders})",
                {c: r[c] for c in cols},
            )
            conn.commit()
            return cur.lastrowid  # type: ignore[return-value]

    def query_decisions(
        self,
        symbol: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> List[dict]:
        """查询 LLM 路由决策记录。"""
        clauses: List[str] = []
        params: List = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol)
        if start:
            clauses.append("timestamp >= ?")
            params.append(start)
        if end:
            clauses.append("timestamp <= ?")
            params.append(end)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params += [limit, offset]
        with self._connect() as conn:
            cur = conn.execute(
                f"SELECT * FROM strategy_decisions {where} ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                params,
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def cleanup_old_decisions(self, keep_count: int = 5000):
        """清理旧的策略决策记录。"""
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

    # ==================================================================
    # 4. executed_trades
    # ==================================================================

    _EXECUTED_TRADE_COLS = [
        "timestamp", "symbol", "side", "signal", "order_type",
        "quantity", "price", "leverage", "notional",
        "take_profit", "stop_loss",
        "position_before", "position_after",
        "entry_price", "exit_price", "realized_pnl", "pnl_pct", "fee",
        "strategy_name", "order_id", "status", "note",
    ]

    def insert_trade(self, record: dict) -> int:
        """插入一条成交记录，返回自增 id。"""
        cols = [c for c in self._EXECUTED_TRADE_COLS if c in record]
        placeholders = ", ".join(f":{c}" for c in cols)
        col_names = ", ".join(cols)
        with self._connect() as conn:
            cur = conn.execute(
                f"INSERT INTO executed_trades ({col_names}) VALUES ({placeholders})",
                {c: record[c] for c in cols},
            )
            conn.commit()
            return cur.lastrowid  # type: ignore[return-value]

    def query_trades(
        self,
        symbol: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
        start: Optional[str] = None,
        end: Optional[str] = None,
        strategy_name: Optional[str] = None,
        signal: Optional[str] = None,
    ) -> List[dict]:
        """查询成交记录。"""
        clauses: List[str] = []
        params: List = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol)
        if start:
            clauses.append("timestamp >= ?")
            params.append(start)
        if end:
            clauses.append("timestamp <= ?")
            params.append(end)
        if strategy_name:
            clauses.append("strategy_name = ?")
            params.append(strategy_name)
        if signal:
            clauses.append("signal = ?")
            params.append(signal)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._connect() as conn:
            cur = conn.execute(
                f"""
                SELECT id, {', '.join(self._EXECUTED_TRADE_COLS)}
                FROM executed_trades
                {where}
                ORDER BY timestamp DESC
                LIMIT ? OFFSET ?
                """,
                (*params, limit, offset),
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def count_trades(
        self,
        symbol: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        strategy_name: Optional[str] = None,
    ) -> int:
        """返回满足条件的成交记录总数。"""
        clauses: List[str] = []
        params: List = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol)
        if start:
            clauses.append("timestamp >= ?")
            params.append(start)
        if end:
            clauses.append("timestamp <= ?")
            params.append(end)
        if strategy_name:
            clauses.append("strategy_name = ?")
            params.append(strategy_name)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._connect() as conn:
            cur = conn.execute(
                f"SELECT COUNT(*) FROM executed_trades {where}", params
            )
            return cur.fetchone()[0]

    def get_trade_stats(
        self,
        symbol: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        strategy_name: Optional[str] = None,
    ) -> dict:
        """汇总成交统计：胜率、盈亏、最大单笔盈亏等。"""
        clauses: List[str] = []
        params: List = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol)
        if start:
            clauses.append("timestamp >= ?")
            params.append(start)
        if end:
            clauses.append("timestamp <= ?")
            params.append(end)
        if strategy_name:
            clauses.append("strategy_name = ?")
            params.append(strategy_name)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._connect() as conn:
            cur = conn.execute(
                f"SELECT COUNT(*) FROM executed_trades {where}", params,
            )
            total = cur.fetchone()[0]

            cur = conn.execute(
                f"SELECT COUNT(*) FROM executed_trades {where} {'AND' if where else 'WHERE'} side = 'BUY'",
                params,
            )
            buy_count = cur.fetchone()[0]

            cur = conn.execute(
                f"SELECT COUNT(*) FROM executed_trades {where} {'AND' if where else 'WHERE'} side = 'SELL'",
                params,
            )
            sell_count = cur.fetchone()[0]

            cur = conn.execute(
                f"SELECT COUNT(*) FROM executed_trades {where} {'AND' if where else 'WHERE'} signal = 'CLOSE'",
                params,
            )
            close_count = cur.fetchone()[0]

            pnl_where = f"{where} {'AND' if where else 'WHERE'} realized_pnl IS NOT NULL"
            cur = conn.execute(
                f"SELECT COALESCE(SUM(realized_pnl), 0) FROM executed_trades {pnl_where}",
                params,
            )
            total_pnl = cur.fetchone()[0]

            cur = conn.execute(
                f"SELECT COUNT(*) FROM executed_trades {pnl_where} AND realized_pnl > 0",
                params,
            )
            win_count = cur.fetchone()[0]

            cur = conn.execute(
                f"SELECT COUNT(*) FROM executed_trades {pnl_where} AND realized_pnl < 0",
                params,
            )
            loss_count = cur.fetchone()[0]

            pnl_trades = win_count + loss_count
            win_rate = (win_count / pnl_trades * 100) if pnl_trades > 0 else 0.0
            avg_pnl = (total_pnl / pnl_trades) if pnl_trades > 0 else 0.0

            cur = conn.execute(
                f"SELECT COALESCE(MAX(realized_pnl), 0) FROM executed_trades {pnl_where}",
                params,
            )
            max_win = cur.fetchone()[0]

            cur = conn.execute(
                f"SELECT COALESCE(MIN(realized_pnl), 0) FROM executed_trades {pnl_where}",
                params,
            )
            max_loss = cur.fetchone()[0]

            cur = conn.execute(
                f"SELECT COALESCE(SUM(fee), 0) FROM executed_trades {where}",
                params,
            )
            total_fee = cur.fetchone()[0]

            return {
                "total_trades": total,
                "buy_count": buy_count,
                "sell_count": sell_count,
                "close_count": close_count,
                "total_pnl": round(total_pnl, 4),
                "win_count": win_count,
                "loss_count": loss_count,
                "win_rate": round(win_rate, 2),
                "avg_pnl": round(avg_pnl, 4),
                "max_win": round(max_win, 4),
                "max_loss": round(max_loss, 4),
                "total_fee": round(total_fee, 4),
                "net_pnl": round(total_pnl - total_fee, 4),
            }

    # ==================================================================
    # Dashboard 聚合查询
    # ==================================================================

    def get_dashboard_performance(
        self,
        symbol: Optional[str] = None,
        window_minutes: int = 60,
    ) -> dict:
        """为 dashboard 返回 session DB 中的聚合数据: equity_curve + signals + positions.

        positions 返回每个 symbol 最新一条快照，供 Positions 面板使用。
        """
        cutoff = (
            datetime.now(tz=timezone.utc) - timedelta(minutes=window_minutes)
        ).strftime("%Y-%m-%d %H:%M:%S")

        sym_clause = "AND symbol = ?" if symbol else ""
        sym_params: list = [symbol] if symbol else []

        with self._connect() as conn:
            # ── 1. Equity curve: 每个时间点的总未实现盈亏（按 timestamp 聚合） ──
            equity_curve: list = []
            cur = conn.execute(
                f"""
                SELECT timestamp,
                       SUM(pnl)         AS total_pnl,
                       AVG(pnl_roi_pct) AS avg_roi
                FROM positions
                WHERE timestamp >= ? {sym_clause}
                GROUP BY timestamp
                ORDER BY timestamp ASC
                """,
                [cutoff] + sym_params,
            )
            for ts, total_pnl, avg_roi in cur.fetchall():
                equity_curve.append({
                    "timestamp": ts,
                    "equity": round(float(total_pnl or 0), 4),
                    "return_pct": round(float(avg_roi or 0), 4),
                })

            # ── 2. Signals: trade_log + executed_trades ──
            cur = conn.execute(
                f"""
                SELECT timestamp, symbol, signal, mark_price, strategy_name, quantity
                FROM trade_log
                WHERE timestamp >= ? {sym_clause}
                  AND signal != 'HOLD' AND signal != ''
                ORDER BY timestamp ASC
                """,
                [cutoff] + sym_params,
            )
            log_cols = [d[0] for d in cur.description]
            signals_from_log = [dict(zip(log_cols, row)) for row in cur.fetchall()]

            cur = conn.execute(
                f"""
                SELECT timestamp, symbol, side, signal, quantity, price,
                       leverage, notional, take_profit, stop_loss,
                       realized_pnl, pnl_pct, fee, strategy_name
                FROM executed_trades
                WHERE timestamp >= ? {sym_clause}
                ORDER BY timestamp ASC
                """,
                [cutoff] + sym_params,
            )
            trade_cols = [d[0] for d in cur.description]
            executed = [dict(zip(trade_cols, row)) for row in cur.fetchall()]

            merged_signals: list = []
            for t in executed:
                merged_signals.append({
                    "timestamp": t["timestamp"],
                    "symbol": t.get("symbol", ""),
                    "signal": t.get("signal") or t.get("side", ""),
                    "price": t.get("price", 0),
                    "quantity": t.get("quantity", 0),
                    "leverage": t.get("leverage", 1),
                    "notional": t.get("notional", 0),
                    "take_profit": t.get("take_profit"),
                    "stop_loss": t.get("stop_loss"),
                    "realized_pnl": t.get("realized_pnl"),
                    "pnl_pct": t.get("pnl_pct"),
                    "fee": t.get("fee"),
                    "strategy_name": t.get("strategy_name", ""),
                    "agent_active_strategy": "",
                    "status": "EXECUTED",
                    "source": "executed_trades",
                })
            for s in signals_from_log:
                s_ts = s["timestamp"]
                matched = False
                for x in merged_signals:
                    try:
                        diff = abs(
                            (datetime.strptime(x["timestamp"], "%Y-%m-%d %H:%M:%S") -
                             datetime.strptime(s_ts, "%Y-%m-%d %H:%M:%S")).total_seconds()
                        )
                        if diff <= 120:
                            matched = True
                            break
                    except Exception:
                        pass
                if not matched:
                    merged_signals.append({
                        "timestamp": s["timestamp"],
                        "symbol": s.get("symbol", ""),
                        "signal": s.get("signal", ""),
                        "price": s.get("mark_price", 0),
                        "quantity": s.get("quantity", 0),
                        "leverage": 1,
                        "notional": 0,
                        "take_profit": None,
                        "stop_loss": None,
                        "realized_pnl": None,
                        "pnl_pct": None,
                        "fee": None,
                        "strategy_name": s.get("strategy_name", ""),
                        "agent_active_strategy": "",
                        "status": "SIGNAL",
                        "source": "trade_log",
                    })
            merged_signals.sort(key=lambda x: x["timestamp"])

            # ── 4. Latest positions: 每个 symbol 取最新一条快照 ──
            cur = conn.execute(
                f"""
                SELECT p.*
                FROM positions p
                INNER JOIN (
                    SELECT symbol, MAX(timestamp) AS max_ts
                    FROM positions
                    WHERE 1=1 {sym_clause}
                    GROUP BY symbol
                ) latest ON p.symbol = latest.symbol AND p.timestamp = latest.max_ts
                ORDER BY p.symbol
                """,
                sym_params,
            )
            pos_cols = [d[0] for d in cur.description]
            latest_positions = [dict(zip(pos_cols, row)) for row in cur.fetchall()]

        return {
            "equity_curve": equity_curve,
            "signals": merged_signals,
            "positions": latest_positions,
        }