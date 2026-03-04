"""成交记录表 — 存储 + User Data Stream ORDER_TRADE_UPDATE 实时推送。"""

import sqlite3
from typing import List, Optional

from src.logger import logger
from src.api.binance.types import Database


class ExecutedTradesDatabase(Database):
    """成交记录存储 + WebSocket 实时采集。

    WS 事件: ORDER_TRADE_UPDATE → o (订单成交回报)
    仅持久化已成交（FILLED）或部分成交（PARTIALLY_FILLED）的订单。
    """

    WS_TYPE = "futures"

    _COLS = [
        "timestamp", "symbol", "side", "signal", "order_type",
        "quantity", "price", "leverage", "notional",
        "take_profit", "stop_loss",
        "position_before", "position_after",
        "entry_price", "exit_price", "realized_pnl", "pnl_pct", "fee",
        "strategy_name", "order_id", "status",
        # JSON string of factor snapshot at this bar (for threshold tuning)
        "factors_json",
        "note",
    ]

    def create_table(self, conn: sqlite3.Connection):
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
                factors_json    TEXT    DEFAULT '',
                note            TEXT    DEFAULT ''
            )
        """)
        # For existing DBs, add missing columns safely.
        try:
            cur = conn.execute("PRAGMA table_info(executed_trades)")
            existing = {row[1] for row in cur.fetchall()}  # row[1] = name
            if "factors_json" not in existing:
                conn.execute("ALTER TABLE executed_trades ADD COLUMN factors_json TEXT DEFAULT ''")
        except Exception:
            # Best-effort: schema migration should not break runtime.
            pass
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_executed_trades_symbol_ts
            ON executed_trades (symbol, timestamp DESC)
        """)

    def insert(self, record: dict) -> int:
        """插入一条成交记录，返回自增 id。"""
        return self._generic_insert("executed_trades", self._COLS, record)

    def set_factors_json(
        self,
        *,
        order_id: Optional[int] = None,
        symbol: Optional[str] = None,
        timestamp: Optional[str] = None,
        factors_json: str = "",
        only_if_empty: bool = True,
    ) -> int:
        """按条件回填 factors_json，返回更新行数。

        Typical use:
          - immediate fill after placing order: update by (order_id, symbol, timestamp)
          - TP/SL fills: update all rows at (symbol, timestamp) with empty factors_json
        """
        clauses: List[str] = []
        params: list = []
        if order_id is not None:
            clauses.append("order_id = ?")
            params.append(int(order_id))
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol.upper())
        if timestamp:
            clauses.append("timestamp = ?")
            params.append(timestamp)
        if only_if_empty:
            clauses.append("(factors_json IS NULL OR factors_json = '')")
        where = self._build_where(clauses)
        if not where:
            return 0
        with self._connect() as conn:
            cur = conn.execute(
                f"UPDATE executed_trades SET factors_json = ? {where}",
                (factors_json, *params),
            )
            conn.commit()
            return int(cur.rowcount or 0)

    def query(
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
        if strategy_name:
            clauses.append("strategy_name = ?")
            params.append(strategy_name)
        if signal:
            clauses.append("signal = ?")
            params.append(signal)
        where = self._build_where(clauses)
        with self._connect() as conn:
            cur = conn.execute(
                f"""
                SELECT id, {', '.join(self._COLS)}
                FROM executed_trades
                {where}
                ORDER BY timestamp DESC
                LIMIT ? OFFSET ?
                """,
                (*params, limit, offset),
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def count(
        self,
        symbol: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        strategy_name: Optional[str] = None,
    ) -> int:
        """返回满足条件的成交记录总数。"""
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
        if strategy_name:
            clauses.append("strategy_name = ?")
            params.append(strategy_name)
        where = self._build_where(clauses)
        with self._connect() as conn:
            return conn.execute(
                f"SELECT COUNT(*) FROM executed_trades {where}", params
            ).fetchone()[0]

    def get_stats(
        self,
        symbol: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        strategy_name: Optional[str] = None,
    ) -> dict:
        """汇总成交统计：胜率、盈亏、最大单笔盈亏等。"""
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
        if strategy_name:
            clauses.append("strategy_name = ?")
            params.append(strategy_name)
        where = self._build_where(clauses)
        and_or_where = "AND" if where else "WHERE"

        with self._connect() as conn:
            total = conn.execute(
                f"SELECT COUNT(*) FROM executed_trades {where}", params,
            ).fetchone()[0]

            buy_count = conn.execute(
                f"SELECT COUNT(*) FROM executed_trades {where} {and_or_where} side = 'BUY'",
                params,
            ).fetchone()[0]

            sell_count = conn.execute(
                f"SELECT COUNT(*) FROM executed_trades {where} {and_or_where} side = 'SELL'",
                params,
            ).fetchone()[0]

            close_count = conn.execute(
                f"SELECT COUNT(*) FROM executed_trades {where} {and_or_where} signal = 'CLOSE'",
                params,
            ).fetchone()[0]

            pnl_where = f"{where} {and_or_where} realized_pnl IS NOT NULL"

            total_pnl = conn.execute(
                f"SELECT COALESCE(SUM(realized_pnl), 0) FROM executed_trades {pnl_where}",
                params,
            ).fetchone()[0]

            win_count = conn.execute(
                f"SELECT COUNT(*) FROM executed_trades {pnl_where} AND realized_pnl > 0",
                params,
            ).fetchone()[0]

            loss_count = conn.execute(
                f"SELECT COUNT(*) FROM executed_trades {pnl_where} AND realized_pnl < 0",
                params,
            ).fetchone()[0]

            pnl_trades = win_count + loss_count
            win_rate = (win_count / pnl_trades * 100) if pnl_trades > 0 else 0.0
            avg_pnl = (total_pnl / pnl_trades) if pnl_trades > 0 else 0.0

            max_win = conn.execute(
                f"SELECT COALESCE(MAX(realized_pnl), 0) FROM executed_trades {pnl_where}",
                params,
            ).fetchone()[0]

            max_loss = conn.execute(
                f"SELECT COALESCE(MIN(realized_pnl), 0) FROM executed_trades {pnl_where}",
                params,
            ).fetchone()[0]

            total_fee = conn.execute(
                f"SELECT COALESCE(SUM(fee), 0) FROM executed_trades {where}",
                params,
            ).fetchone()[0]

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

    # ------------------------------------------------------------------
    # enrich 接口
    # ------------------------------------------------------------------

    def attach(self, symbol: str, bars: List[dict]):
        """对每个 bar 附加该时间点的成交记录列表。"""
        if not bars:
            return
        sym = symbol.upper()
        start_ts = bars[0]["timestamp"]
        end_ts = bars[-1]["timestamp"]

        with self._connect() as conn:
            cur = conn.execute(
                f"SELECT id, {', '.join(self._COLS)} FROM executed_trades "
                "WHERE symbol = ? AND timestamp >= ? AND timestamp <= ? "
                "ORDER BY timestamp ASC",
                (sym, start_ts, end_ts),
            )
            cols = [d[0] for d in cur.description]
            rows = [dict(zip(cols, row)) for row in cur.fetchall()]

        trade_map: dict = {}
        for t in rows:
            ts = t.get("timestamp")
            if ts:
                trade_map.setdefault(ts, []).append(t)

        for bar in bars:
            bar["trades"] = trade_map.get(bar["timestamp"], [])

    # ------------------------------------------------------------------
    # 采集器接口 — ORDER_TRADE_UPDATE
    # ------------------------------------------------------------------

    def handle_ws(self, data: dict):
        """处理 ORDER_TRADE_UPDATE 事件，提取成交回报写入 DB。

        如果该 order_id 已经由 REST 下单时写入（含完整 strategy/signal/leverage 字段），
        则只更新 status / fill price / fee / realized_pnl，不重复插入新行。
        如果没有对应记录（TP/SL 触发、外部订单等），才执行 INSERT。
        """
        if data.get("e") != "ORDER_TRADE_UPDATE":
            return
        o = data.get("o", {})
        status = o.get("X", "")
        if status not in ("FILLED", "PARTIALLY_FILLED"):
            return

        sym = o.get("s", "")
        order_id = int(o.get("i", 0))
        fill_price = float(o.get("ap", 0)) or float(o.get("p", 0))
        fee = float(o.get("n", 0))
        realized_pnl = float(o.get("rp", 0))
        ts = self._ts_ms_to_str(int(o.get("T", data.get("E", 0))))

        # 先尝试更新已有记录（REST 下单时写入的那条）
        if order_id:
            with self._connect() as conn:
                cur = conn.execute(
                    "UPDATE executed_trades SET status=?, price=?, fee=?, realized_pnl=? "
                    "WHERE order_id=? AND symbol=?",
                    (status, fill_price, fee, realized_pnl, order_id, sym.upper()),
                )
                conn.commit()
                if cur.rowcount > 0:
                    logger.info("[WS-Trade] updated %s order_id=%d %s price=%.2f pnl=%.4f",
                                sym, order_id, status, fill_price, realized_pnl)
                    return

        # 没有已有记录（TP/SL 触发或外部下单），正常 INSERT
        # 从 positions 表查最新 leverage（WS 事件本身不含杠杆信息）
        leverage = 1
        with self._connect() as conn:
            row = conn.execute(
                "SELECT leverage FROM positions WHERE symbol=? AND leverage > 1 "
                "ORDER BY timestamp DESC LIMIT 1",
                (sym.upper(),),
            ).fetchone()
            if row:
                leverage = int(row[0])

        record = {
            "timestamp": ts,
            "symbol": sym,
            "side": o.get("S", ""),
            "order_type": o.get("o", ""),
            "quantity": float(o.get("q", 0)),
            "price": fill_price,
            "leverage": leverage,
            "fee": fee,
            "realized_pnl": realized_pnl,
            "order_id": order_id,
            "status": status,
        }
        self.insert(record)
        logger.info("[WS-Trade] inserted %s %s %s qty=%.4f price=%.2f lev=%dx pnl=%.4f",
                     sym, record["side"], status,
                     record["quantity"], record["price"], leverage, record["realized_pnl"])
