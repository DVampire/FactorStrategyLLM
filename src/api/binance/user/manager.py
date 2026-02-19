"""
Binance API - 用户数据层管理器

每个用户一个独立 SQLite 文件，包含：
  - equity_curve       — 权益曲线 (ACCOUNT_UPDATE → 余额)
  - trade_log          — 策略行为记录 (应用写入)
  - positions          — 仓位快照 (ACCOUNT_UPDATE → 仓位)
  - strategy_decisions — LLM 路由决策 (应用写入)
  - executed_trades    — 成交记录 (ORDER_TRADE_UPDATE)

每种数据由独立的 Database 类管理，UserDatabaseManager 统一组合调度。
支持通过 Binance User Data Stream WebSocket 实时采集用户数据。
"""

import json
import sqlite3
import threading
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from typing import List, Optional

from src.logger import logger
from src.api.binance.types import Database
from src.api.binance.user.equity_curve import EquityCurveDatabase
from src.api.binance.user.trade_log import TradeLogDatabase
from src.api.binance.user.positions import PositionsDatabase
from src.api.binance.user.strategy_decisions import StrategyDecisionsDatabase
from src.api.binance.user.executed_trades import ExecutedTradesDatabase

try:
    import websocket as _ws_module
except ImportError:
    _ws_module = None


class UserDatabaseManager:
    """用户数据库管理器 — 组合所有用户数据表 + User Data Stream WS 采集。

    同时承担:
      1. 数据存储与查询（SQLite）
      2. 实时用户数据采集（Futures User Data Stream WebSocket，仅 live=True 时）

    Args:
        live: 是否为实盘模式。
              False（默认）= 模拟/回测，只建表，数据由应用逻辑写入。
              True = 实盘，自动启动 User Data Stream WS（需提供 api_key）。

    WS 事件分发:
      - ACCOUNT_UPDATE      → PositionsDatabase.handle_ws + EquityCurveDatabase.handle_ws
      - ORDER_TRADE_UPDATE  → ExecutedTradesDatabase.handle_ws

    示例::

        # 模拟回测：只建表，应用手动写入
        db = UserDatabaseManager("sim_user.db")

        # 实盘：自动启动 User Data Stream WS
        db = UserDatabaseManager("live_user.db", live=True, api_key="xxx")
    """

    def __init__(
        self,
        db_path: str,
        live: bool = False,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
    ):
        self.db_path = db_path
        self.live = live
        self._local = threading.local()

        # 初始化各数据表
        self.equity = EquityCurveDatabase(self._connect)
        self.trade_logs = TradeLogDatabase(self._connect)
        self.positions = PositionsDatabase(self._connect)
        self.decisions = StrategyDecisionsDatabase(self._connect)
        self.trades = ExecutedTradesDatabase(self._connect)
        self._tables: List[Database] = [
            self.equity, self.trade_logs, self.positions,
            self.decisions, self.trades,
        ]
        self._ws_tables: List[Database] = [
            self.equity, self.positions, self.trades,
        ]

        # 建表
        with self._connect() as conn:
            for table in self._tables:
                table.create_table(conn)
            conn.commit()

        # WS 状态
        self._stop_event = threading.Event()
        self._listen_key: Optional[str] = None
        self._api_key: Optional[str] = api_key
        self._api_secret: Optional[str] = api_secret
        self._user_ws = None
        self._ws_thread: Optional[threading.Thread] = None
        self._keepalive_thread: Optional[threading.Thread] = None

        # 实盘模式：自动启动 User Data Stream WS
        if self.live and self._api_key:
            self.start_collecting(self._api_key, self._api_secret or "")

    # ------------------------------------------------------------------
    # 连接管理
    # ------------------------------------------------------------------

    @contextmanager
    def _connect(self):
        """获取线程本地的 SQLite 连接。"""
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._local.conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield self._local.conn
        except Exception:
            self._local.conn.rollback()
            raise

    # ==================================================================
    # 实时采集（User Data Stream WebSocket）
    # ==================================================================

    def start_collecting(self, api_key: str, api_secret: str = ""):
        """启动 User Data Stream WebSocket 采集。

        需要 API Key 来创建 listenKey。api_secret 当前不使用（listenKey 无需签名）。
        """
        if _ws_module is None:
            logger.warning("[UserData] websocket-client 未安装，跳过 WS 采集")
            return

        self._api_key = api_key
        self._api_secret = api_secret
        self._stop_event.clear()

        self._listen_key = self._create_listen_key()
        if not self._listen_key:
            logger.error("[UserData] 无法创建 listenKey，WS 采集未启动")
            return

        self._keepalive_thread = threading.Thread(
            target=self._keepalive_loop, daemon=True,
            name="user-ws-keepalive",
        )
        self._keepalive_thread.start()

        self._ws_thread = threading.Thread(
            target=self._run_ws, daemon=True,
            name="user-data-ws",
        )
        self._ws_thread.start()

        logger.info("[UserData] User Data Stream 已启动")

    def stop_collecting(self):
        """停止 User Data Stream WebSocket。"""
        self._stop_event.set()
        if self._user_ws:
            try:
                self._user_ws.close()
            except Exception:
                pass
        if self._listen_key and self._api_key:
            try:
                self._close_listen_key()
            except Exception:
                pass
        for t in (self._ws_thread, self._keepalive_thread):
            if t:
                t.join(timeout=5)
        logger.info("[UserData] User Data Stream 已停止")

    # ------ Listen Key 管理 ------

    def _create_listen_key(self) -> Optional[str]:
        """POST /fapi/v1/listenKey 创建 listenKey。"""
        try:
            req = urllib.request.Request(
                "https://fapi.binance.com/fapi/v1/listenKey",
                method="POST",
                headers={"X-MBX-APIKEY": self._api_key},
                data=b"",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                key = json.loads(resp.read()).get("listenKey")
            if key:
                logger.info("[UserData] listenKey 已创建: %s…", key[:10])
            return key
        except Exception as e:
            logger.error("[UserData] 创建 listenKey 失败: %s", e)
            return None

    def _renew_listen_key(self):
        """PUT /fapi/v1/listenKey 续期。"""
        try:
            req = urllib.request.Request(
                "https://fapi.binance.com/fapi/v1/listenKey",
                method="PUT",
                headers={"X-MBX-APIKEY": self._api_key},
                data=b"",
            )
            urllib.request.urlopen(req, timeout=10)
            logger.debug("[UserData] listenKey 已续期")
        except Exception as e:
            logger.warning("[UserData] listenKey 续期失败: %s", e)
            new_key = self._create_listen_key()
            if new_key and new_key != self._listen_key:
                self._listen_key = new_key
                if self._user_ws:
                    try:
                        self._user_ws.close()
                    except Exception:
                        pass

    def _close_listen_key(self):
        """DELETE /fapi/v1/listenKey 关闭。"""
        try:
            req = urllib.request.Request(
                "https://fapi.binance.com/fapi/v1/listenKey",
                method="DELETE",
                headers={"X-MBX-APIKEY": self._api_key},
                data=b"",
            )
            urllib.request.urlopen(req, timeout=10)
        except Exception:
            pass

    def _keepalive_loop(self):
        """每 25 分钟续期一次 listenKey。"""
        while not self._stop_event.is_set():
            self._stop_event.wait(timeout=25 * 60)
            if self._stop_event.is_set():
                break
            self._renew_listen_key()

    # ------ WS 运行循环 ------

    def _run_ws(self):
        """User Data Stream WS 重连循环。"""
        reconnect_delay = 5

        def on_message(ws, msg):
            try:
                data = json.loads(msg)
                event = data.get("e", "")

                if event == "listenKeyExpired":
                    logger.warning("[UserData] listenKey 过期，重新创建")
                    self._listen_key = self._create_listen_key()
                    if self._user_ws:
                        try:
                            self._user_ws.close()
                        except Exception:
                            pass
                    return

                for table in self._ws_tables:
                    try:
                        table.handle_ws(data)
                    except Exception as e:
                        logger.error("[UserData] %s 处理错误: %s",
                                     table.__class__.__name__, e)
            except Exception as e:
                logger.error("[UserData] JSON 解析错误: %s", e)

        def on_open(ws):
            nonlocal reconnect_delay
            reconnect_delay = 5
            logger.info("[UserData] WS 已连接")

        while not self._stop_event.is_set():
            if not self._listen_key:
                self._listen_key = self._create_listen_key()
            if not self._listen_key:
                logger.error("[UserData] 无 listenKey，%ds 后重试", reconnect_delay)
                self._stop_event.wait(timeout=reconnect_delay)
                reconnect_delay = min(reconnect_delay * 2, 300)
                continue

            try:
                url = f"wss://fstream.binance.com/ws/{self._listen_key}"
                self._user_ws = _ws_module.WebSocketApp(
                    url,
                    on_message=on_message,
                    on_error=lambda ws, e: logger.error("[UserData] WS 错误: %s", e),
                    on_close=lambda ws, *a, **kw: logger.warning("[UserData] WS 断开"),
                    on_open=on_open,
                )
                self._user_ws.run_forever(ping_interval=30, ping_timeout=10)

                if self._stop_event.is_set():
                    break
                logger.warning("[UserData] WS 断开，%ds 后重连", reconnect_delay)
                self._stop_event.wait(timeout=reconnect_delay)
                reconnect_delay = min(reconnect_delay * 2, 300)
            except Exception as e:
                logger.error("[UserData] WS 意外错误: %s", e)
                if self._stop_event.is_set():
                    break
                self._stop_event.wait(timeout=reconnect_delay)
                reconnect_delay = min(reconnect_delay * 2, 300)

    # ------------------------------------------------------------------
    # 代理方法（保持向后兼容）
    # ------------------------------------------------------------------

    def insert_equity_point(self, record: dict) -> int:
        return self.equity.insert(record)

    def query_equity_curve(self, **kw) -> List[dict]:
        return self.equity.query(**kw)

    def insert_trade_log(self, record: dict) -> int:
        return self.trade_logs.insert(record)

    def query_trade_logs(self, **kw) -> List[dict]:
        return self.trade_logs.query(**kw)

    def insert_position(self, record: dict) -> int:
        return self.positions.insert(record)

    def query_positions(self, **kw) -> List[dict]:
        return self.positions.query(**kw)

    def insert_decision(self, record: dict) -> int:
        return self.decisions.insert(record)

    def query_decisions(self, **kw) -> List[dict]:
        return self.decisions.query(**kw)

    def cleanup_old_decisions(self, keep_count: int = 5000):
        self.decisions.cleanup(keep_count=keep_count)

    def insert_trade(self, record: dict) -> int:
        return self.trades.insert(record)

    def query_trades(self, **kw) -> List[dict]:
        return self.trades.query(**kw)

    def count_trades(self, **kw) -> int:
        return self.trades.count(**kw)

    def get_trade_stats(self, **kw) -> dict:
        return self.trades.get_stats(**kw)

    # ------------------------------------------------------------------
    # Dashboard 聚合查询
    # ------------------------------------------------------------------

    def get_dashboard_performance(
        self,
        symbol: Optional[str] = None,
        window_minutes: int = 60,
    ) -> dict:
        """为 dashboard 返回聚合数据: equity_curve + signals + positions。"""
        now_cutoff = (
            datetime.now(tz=timezone.utc) - timedelta(minutes=window_minutes)
        ).strftime("%Y-%m-%d %H:%M:%S")

        sym_clause = "AND symbol = ?" if symbol else ""
        sym_params: list = [symbol] if symbol else []
        signals_cutoff = now_cutoff

        with self._connect() as conn:
            equity_curve = self._query_equity_curve_for_dashboard(
                conn, now_cutoff, sym_clause, sym_params
            )
            if equity_curve:
                first_ts = equity_curve[0]["timestamp"]
                if first_ts < now_cutoff:
                    signals_cutoff = first_ts

            if not equity_curve:
                equity_curve, alt_cutoff = self._fallback_equity_from_decisions(
                    conn, now_cutoff, sym_clause, sym_params
                )
                if alt_cutoff:
                    signals_cutoff = alt_cutoff

            merged_signals = self._query_signals_for_dashboard(
                conn, signals_cutoff, sym_clause, sym_params
            )

            latest_positions = self._query_latest_positions(
                conn, sym_clause, sym_params
            )

        return {
            "equity_curve": equity_curve,
            "signals": merged_signals,
            "positions": latest_positions,
        }

    # ------ dashboard 内部辅助 ------

    def _query_equity_curve_for_dashboard(
        self, conn, now_cutoff: str, sym_clause: str, sym_params: list,
    ) -> list:
        try:
            first_ts = conn.execute(
                f"SELECT MIN(timestamp) FROM equity_curve WHERE 1=1 {sym_clause}",
                sym_params,
            ).fetchone()[0]
            if not first_ts:
                return []

            cutoff = first_ts if first_ts < now_cutoff else now_cutoff

            total = conn.execute(
                f"SELECT COUNT(*) FROM equity_curve WHERE timestamp >= ? {sym_clause}",
                [cutoff] + sym_params,
            ).fetchone()[0]
            if total == 0:
                return []

            step = max(1, total // 2000)
            rows = conn.execute(
                f"""
                SELECT timestamp, equity, return_pct, balance_usdt
                FROM equity_curve
                WHERE timestamp >= ? {sym_clause}
                ORDER BY timestamp ASC
                """,
                [cutoff] + sym_params,
            ).fetchall()

            return [
                {
                    "timestamp": ts,
                    "equity": round(float(eq or 0), 4),
                    "return_pct": round(float(ret or 0), 4),
                    "balance_usdt": round(float(bal or 0), 4),
                }
                for i, (ts, eq, ret, bal) in enumerate(rows)
                if i == 0 or i == len(rows) - 1 or i % step == 0
            ]
        except Exception:
            return []

    def _fallback_equity_from_decisions(
        self, conn, now_cutoff: str, sym_clause: str, sym_params: list,
    ) -> tuple:
        try:
            first_ts = conn.execute(
                f"SELECT MIN(timestamp) FROM strategy_decisions WHERE 1=1 {sym_clause}",
                sym_params,
            ).fetchone()[0]
            if not first_ts:
                return [], None

            cutoff = first_ts if first_ts < now_cutoff else now_cutoff

            rows = conn.execute(
                f"""
                SELECT timestamp, equity
                FROM strategy_decisions
                WHERE timestamp >= ? {sym_clause}
                ORDER BY timestamp ASC
                """,
                [cutoff] + sym_params,
            ).fetchall()

            if not rows:
                return [], None

            initial = float(rows[0][1] or 0)
            step = max(1, len(rows) // 2000)
            curve = [
                {
                    "timestamp": ts,
                    "equity": round(float(eq or 0), 4),
                    "return_pct": round(
                        ((float(eq or 0) - initial) / initial * 100) if initial else 0.0, 4
                    ),
                    "balance_usdt": round(float(eq or 0), 4),
                }
                for i, (ts, eq) in enumerate(rows)
                if i == 0 or i == len(rows) - 1 or i % step == 0
            ]
            return curve, cutoff
        except Exception:
            return [], None

    def _query_signals_for_dashboard(
        self, conn, cutoff: str, sym_clause: str, sym_params: list,
    ) -> list:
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

        merged: list = []
        for t in executed:
            merged.append({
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
            matched = any(
                self._ts_within(x["timestamp"], s_ts, 120)
                for x in merged
            )
            if not matched:
                merged.append({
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
        merged.sort(key=lambda x: x["timestamp"])
        return merged

    @staticmethod
    def _ts_within(ts_a: str, ts_b: str, seconds: int) -> bool:
        try:
            diff = abs(
                (datetime.strptime(ts_a, "%Y-%m-%d %H:%M:%S") -
                 datetime.strptime(ts_b, "%Y-%m-%d %H:%M:%S")).total_seconds()
            )
            return diff <= seconds
        except Exception:
            return False

    def _query_latest_positions(
        self, conn, sym_clause: str, sym_params: list,
    ) -> list:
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
        return [dict(zip(pos_cols, row)) for row in cur.fetchall()]
