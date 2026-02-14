"""
Binance API Service

A FastAPI-based service that:
1. Runs a background thread to continuously fetch 1-minute OHLCV data from Binance
   and store it in a local SQLite database.
2. Provides REST endpoints to query historical OHLCV data with a configurable window.
3. Provides endpoints to view USDT-M perpetual futures account status (positions, balance).
4. Provides endpoints to place USDT-M perpetual futures orders.
5. Automatically records every trade to a local trade_log table (SQLite),
   including order details, PnL, strategy metadata, and fee estimates.
6. Provides REST endpoints to query trade history, statistics (win rate, PnL, etc.),
   and manually log/update trade records.

Start server:
    python -m src.api.binance                                      # default: BTCUSDT, port 8000
    python -m src.api.binance --symbols BTCUSDT ETHUSDT --port 8080
    python -m src.api.binance --symbols BTCUSDT --poll-interval 30 --db data/ohlcv.db

Environment variables (via .env):
    BINANCE_API_KEY      - Binance API key   (required for account / order endpoints)
    BINANCE_API_SECRET   - Binance API secret (required for account / order endpoints)

API examples (curl):

    # ---------- OHLCV data ----------

    # Get last 60 minutes of BTCUSDT 1-min bars (default window=60)
    curl http://localhost:8000/api/ohlcv/BTCUSDT

    # Get last 240 minutes (4 hours) of ETHUSDT bars
    curl http://localhost:8000/api/ohlcv/ETHUSDT?window=240

    # Get bars in a specific time range
    curl "http://localhost:8000/api/ohlcv/BTCUSDT/range?start=2025-01-01%2000:00:00&end=2025-01-01%2001:00:00"

    # List symbols being collected
    curl http://localhost:8000/api/symbols

    # Check collector thread status & latest timestamps
    curl http://localhost:8000/api/collector/status

    # ---------- Account ----------

    # Full futures account info (balances + all positions)
    curl http://localhost:8000/api/account

    # Asset balances only
    curl http://localhost:8000/api/account/balance

    # Active positions only (non-zero)
    curl http://localhost:8000/api/account/positions

    # ---------- Leverage & Margin ----------

    # Get current leverage for BTCUSDT
    curl http://localhost:8000/api/leverage/BTCUSDT

    # Set leverage to 10x
    curl -X PUT "http://localhost:8000/api/leverage/BTCUSDT?leverage=10"

    # Switch to isolated margin
    curl -X PUT "http://localhost:8000/api/margin-type/BTCUSDT?margin_type=ISOLATED"

    # Switch to cross margin
    curl -X PUT "http://localhost:8000/api/margin-type/BTCUSDT?margin_type=CROSSED"

    # ---------- Orders ----------

    # Place a market buy order (0.002 BTC perpetual futures, notional >= 100 USDT)
    curl -X POST http://localhost:8000/api/order -H "Content-Type: application/json" -d '{"symbol": "BTCUSDT", "side": "BUY", "type": "MARKET", "quantity": 0.002}'

    # Place a limit sell order
    curl -X POST http://localhost:8000/api/order -H "Content-Type: application/json" -d '{"symbol": "BTCUSDT", "side": "SELL", "type": "LIMIT", "quantity": 0.002, "price": 66500, "time_in_force": "GTC"}'

    # ---------- Order with TP/SL ----------
    # tp_sl_mode: "ROI" (default) / "PRICE" / "PNL"
    # take_profit / stop_loss values are interpreted according to the mode.

    # [ROI mode - default] Market buy, TP +5% ROI, SL -3% ROI (auto-calculates trigger price)
    curl -X POST http://localhost:8000/api/order/tpsl -H "Content-Type: application/json" -d '{"symbol": "BTCUSDT", "side": "BUY", "type": "MARKET", "quantity": 0.002, "tp_sl_mode": "ROI", "take_profit": 5, "stop_loss": 3}'

    # [PRICE mode] Market buy, TP at 66500, SL at 64000
    curl -X POST http://localhost:8000/api/order/tpsl -H "Content-Type: application/json" -d '{"symbol": "BTCUSDT", "side": "BUY", "type": "MARKET", "quantity": 0.002, "tp_sl_mode": "PRICE", "take_profit": 66500, "stop_loss": 64000}'

    # [PNL mode] Market buy, TP when profit = 50 USDT, SL when loss = 30 USDT
    curl -X POST http://localhost:8000/api/order/tpsl -H "Content-Type: application/json" -d '{"symbol": "BTCUSDT", "side": "BUY", "type": "MARKET", "quantity": 0.002, "tp_sl_mode": "PNL", "take_profit": 50, "stop_loss": 30}'

    # [ROI mode] Market sell (short), TP +5% ROI, SL -3% ROI
    curl -X POST http://localhost:8000/api/order/tpsl -H "Content-Type: application/json" -d '{"symbol": "BTCUSDT", "side": "SELL", "type": "MARKET", "quantity": 0.002, "tp_sl_mode": "ROI", "take_profit": 5, "stop_loss": 3}'

    # ---------- Manage Orders ----------

    # List open regular orders
    curl http://localhost:8000/api/orders/open
    curl http://localhost:8000/api/orders/open?symbol=BTCUSDT

    # List open algo orders (TP/SL/trailing stop)
    curl http://localhost:8000/api/orders/algo/open
    curl http://localhost:8000/api/orders/algo/open?symbol=BTCUSDT

    # Cancel a regular order
    curl -X DELETE "http://localhost:8000/api/order?symbol=BTCUSDT&order_id=123456789"

    # Cancel an algo order (use algoId from the TP/SL response)
    curl -X DELETE "http://localhost:8000/api/order/algo?symbol=BTCUSDT&algo_id=2146760"

    # ---------- Trade Log (交易记录) ----------

    # List recent trades (default: latest 100)
    curl http://localhost:8000/api/trades
    curl "http://localhost:8000/api/trades?symbol=BTCUSDT&limit=50"
    curl "http://localhost:8000/api/trades?strategy_name=AdaptiveTrendFusion&signal=BUY"
    curl "http://localhost:8000/api/trades?start=2025-01-01%2000:00:00&end=2025-12-31%2023:59:59"

    # Get trade count
    curl "http://localhost:8000/api/trades/count?symbol=BTCUSDT"

    # Get trade statistics (win rate, PnL, etc.)
    curl http://localhost:8000/api/trades/stats
    curl "http://localhost:8000/api/trades/stats?symbol=BTCUSDT&strategy_name=AdaptiveTrendFusion"

    # Get single trade by ID
    curl http://localhost:8000/api/trades/1

    # Manually log a trade
    curl -X POST http://localhost:8000/api/trades -H "Content-Type: application/json" -d '{"symbol": "BTCUSDT", "side": "BUY", "quantity": 0.002, "price": 65000, "strategy_name": "manual"}'

    # Update a trade record (e.g. fill in PnL after TP/SL triggers)
    curl -X PUT http://localhost:8000/api/trades/1 -H "Content-Type: application/json" -d '{"exit_price": 66500, "realized_pnl": 3.0, "pnl_pct": 2.31}'

    # ---------- Swagger docs ----------
    # Open in browser: http://localhost:8000/docs
"""

import os
import sqlite3
import threading
import argparse
import json
import time
from datetime import datetime, timezone, timedelta
from typing import List, Optional
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
import sys
from dotenv import load_dotenv
load_dotenv(verbose=True)

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

# ---------------------------------------------------------------------------
# Binance SDK imports
# ---------------------------------------------------------------------------
try:
    from binance.spot import Spot
except ImportError:
    raise ImportError("binance-connector not installed. Install with: pip install binance-connector")

try:
    from binance.um_futures import UMFutures
except ImportError:
    # UMFutures lives in a *separate* package: pip install binance-futures-connector
    UMFutures = None  # futures features will be disabled

try:
    import websocket as _ws_module
except ImportError:
    _ws_module = None  # WebSocket unavailable → fall back to REST polling


ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.logger import logger

# ===========================================================================
# Pydantic models
# ===========================================================================

class OHLCVRecord(BaseModel):
    """Single OHLCV bar."""
    symbol: str
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float


class OHLCVResponse(BaseModel):
    """Response for OHLCV query."""
    symbol: str
    interval: str
    count: int
    data: List[OHLCVRecord]


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    LIMIT = "LIMIT"
    MARKET = "MARKET"
    STOP = "STOP"
    STOP_MARKET = "STOP_MARKET"
    TAKE_PROFIT = "TAKE_PROFIT"
    TAKE_PROFIT_MARKET = "TAKE_PROFIT_MARKET"


class PositionSide(str, Enum):
    BOTH = "BOTH"
    LONG = "LONG"
    SHORT = "SHORT"


class TPSLMode(str, Enum):
    """TP/SL input mode – matches Binance app settings."""
    PRICE = "PRICE"  # absolute trigger price
    ROI = "ROI"      # return-on-investment percentage (uses leverage)
    PNL = "PNL"      # profit / loss in USDT


class FuturesOrderRequest(BaseModel):
    """Request body for placing a USDT-M perpetual futures order."""
    symbol: str = Field(..., description="Trading pair, e.g. BTCUSDT")
    side: OrderSide = Field(..., description="BUY or SELL")
    order_type: OrderType = Field(OrderType.MARKET, alias="type", description="Order type")
    quantity: Optional[float] = Field(None, description="Order quantity (base asset)")
    price: Optional[float] = Field(None, description="Limit price (required for LIMIT orders)")
    stop_price: Optional[float] = Field(None, description="Stop price (for STOP / TAKE_PROFIT orders)")
    position_side: PositionSide = Field(PositionSide.BOTH, description="Position side for hedge mode")
    time_in_force: Optional[str] = Field(None, description="GTC, IOC, FOK, GTX (required for LIMIT)")
    reduce_only: Optional[bool] = Field(None, description="Reduce-only flag")
    close_position: Optional[bool] = Field(None, description="Close all position (ignore quantity)")

    class Config:
        populate_by_name = True


class FuturesOrderWithTPSLRequest(BaseModel):
    """Place a main order with optional Take-Profit and Stop-Loss in one call.

    tp_sl_mode controls how take_profit / stop_loss values are interpreted:
      - PRICE : absolute trigger price  (e.g. 66500)
      - ROI   : target ROI percentage    (e.g. 5 means 5 %)  — **default**
      - PNL   : target P&L in USDT       (e.g. 50 means 50 USDT)

    For ROI and PNL modes the actual trigger price is calculated automatically
    from the fill price (avgPrice) and current leverage.

    When reduce_only=True the order is a close/reduce-position order:
      - TP/SL fields are ignored (no algo orders placed)
      - The main order is sent with reduceOnly=true
    """
    symbol: str = Field(..., description="Trading pair, e.g. BTCUSDT")
    side: OrderSide = Field(..., description="BUY or SELL")
    order_type: OrderType = Field(OrderType.MARKET, alias="type", description="Main order type")
    quantity: float = Field(..., description="Order quantity (base asset)")
    price: Optional[float] = Field(None, description="Limit price (for LIMIT main order)")
    time_in_force: Optional[str] = Field(None, description="GTC, IOC, FOK (for LIMIT main order)")
    position_side: PositionSide = Field(PositionSide.BOTH, description="Position side for hedge mode")
    reduce_only: Optional[bool] = Field(None, description="Reduce-only flag (close position). When True, TP/SL are ignored.")
    # TP / SL
    tp_sl_mode: TPSLMode = Field(TPSLMode.ROI, description="PRICE / ROI / PNL (default: ROI)")
    take_profit: Optional[float] = Field(
        None,
        description="TP value: price (PRICE), ROI %% (ROI, e.g. 5=5%%), or USDT amount (PNL)",
    )
    stop_loss: Optional[float] = Field(
        None,
        description="SL value: price (PRICE), ROI %% (ROI, e.g. 3=3%%), or USDT amount (PNL)",
    )

    class Config:
        populate_by_name = True


class FuturesOrderResponse(BaseModel):
    """Simplified response after placing an order."""
    order_id: int
    symbol: str
    side: str
    type: str
    status: str
    price: str
    quantity: str
    raw: dict


class TradeRecord(BaseModel):
    """交易记录 — 记录每一笔下单操作及其盈亏信息。"""
    id: Optional[int] = None
    timestamp: str = Field(..., description="下单时间 (UTC)")
    symbol: str = Field(..., description="交易对, 如 BTCUSDT")
    side: str = Field(..., description="方向: BUY / SELL")
    signal: str = Field(default="", description="策略信号: BUY / SELL / CLOSE / HOLD")
    order_type: str = Field(default="MARKET", description="订单类型: MARKET / LIMIT")
    quantity: float = Field(..., description="下单数量")
    price: float = Field(default=0.0, description="成交/触发价格")
    leverage: int = Field(default=1, description="杠杆倍数")
    notional: float = Field(default=0.0, description="名义价值 (USDT)")
    # 止盈止损
    take_profit: Optional[float] = Field(None, description="止盈价")
    stop_loss: Optional[float] = Field(None, description="止损价")
    # 仓位状态
    position_before: float = Field(default=0.0, description="下单前仓位")
    position_after: float = Field(default=0.0, description="下单后预期仓位")
    # 盈亏（平仓/减仓时填写）
    entry_price: Optional[float] = Field(None, description="入场价")
    exit_price: Optional[float] = Field(None, description="离场价（平仓时）")
    realized_pnl: Optional[float] = Field(None, description="已实现盈亏 (USDT)")
    pnl_pct: Optional[float] = Field(None, description="收益率 (%)")
    fee: float = Field(default=0.0, description="预估手续费 (USDT)")
    # 策略元信息
    strategy_name: str = Field(default="", description="策略名称")
    atr: Optional[float] = Field(None, description="下单时 ATR")
    mode: str = Field(default="", description="trailing_stop / fixed_tpsl")
    # 订单响应
    order_id: Optional[int] = Field(None, description="Binance 订单 ID")
    status: str = Field(default="", description="订单状态")
    note: str = Field(default="", description="备注")


class TradeLogRequest(BaseModel):
    """手动记录交易的请求体。"""
    symbol: str = Field(..., description="交易对")
    side: str = Field(..., description="BUY / SELL")
    signal: str = Field(default="", description="策略信号")
    order_type: str = Field(default="MARKET", description="订单类型")
    quantity: float = Field(..., description="下单数量")
    price: float = Field(default=0.0, description="价格")
    leverage: int = Field(default=1, description="杠杆倍数")
    take_profit: Optional[float] = None
    stop_loss: Optional[float] = None
    position_before: float = Field(default=0.0)
    position_after: float = Field(default=0.0)
    entry_price: Optional[float] = None
    exit_price: Optional[float] = None
    realized_pnl: Optional[float] = None
    pnl_pct: Optional[float] = None
    fee: float = Field(default=0.0)
    strategy_name: str = Field(default="")
    atr: Optional[float] = None
    mode: str = Field(default="")
    order_id: Optional[int] = None
    status: str = Field(default="")
    note: str = Field(default="")


class TradeStatsResponse(BaseModel):
    """交易统计汇总。"""
    total_trades: int = Field(description="总交易次数")
    buy_count: int = Field(description="买入次数")
    sell_count: int = Field(description="卖出次数")
    close_count: int = Field(description="平仓次数")
    total_pnl: float = Field(description="总已实现盈亏 (USDT)")
    win_count: int = Field(description="盈利次数")
    loss_count: int = Field(description="亏损次数")
    win_rate: float = Field(description="胜率 (%)")
    avg_pnl: float = Field(description="平均每笔盈亏 (USDT)")
    max_win: float = Field(description="单笔最大盈利 (USDT)")
    max_loss: float = Field(description="单笔最大亏损 (USDT)")
    total_fee: float = Field(description="总手续费 (USDT)")
    net_pnl: float = Field(description="净盈亏 (扣手续费)")


# ===========================================================================
# SQLite helpers
# ===========================================================================

class OHLCVDatabase:
    """Thread-safe SQLite storage for OHLCV data."""

    def __init__(self, db_path: str = "ohlcv.db"):
        self.db_path = db_path
        self._local = threading.local()
        # Create table on init (using a temporary connection)
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ohlcv (
                    symbol     TEXT    NOT NULL,
                    timestamp  TEXT    NOT NULL,
                    open       REAL    NOT NULL,
                    high       REAL    NOT NULL,
                    low        REAL    NOT NULL,
                    close      REAL    NOT NULL,
                    volume     REAL    NOT NULL,
                    PRIMARY KEY (symbol, timestamp)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_ohlcv_symbol_ts
                ON ohlcv (symbol, timestamp DESC)
            """)
            # ── 交易记录表 ──────────────────────────────────────
            conn.execute("""
                CREATE TABLE IF NOT EXISTS trade_log (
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
                    atr             REAL,
                    mode            TEXT    DEFAULT '',
                    order_id        INTEGER,
                    status          TEXT    DEFAULT '',
                    note            TEXT    DEFAULT ''
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_trade_log_symbol_ts
                ON trade_log (symbol, timestamp DESC)
            """)
            # ── 策略决策记录表 ──────────────────────────────────
            conn.execute("""
                CREATE TABLE IF NOT EXISTS strategy_decisions (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp       TEXT    NOT NULL,
                    symbol          TEXT    NOT NULL,
                    signal          TEXT    NOT NULL DEFAULT 'HOLD',
                    price           REAL    DEFAULT 0,
                    current_pos     REAL    DEFAULT 0,
                    equity          REAL    DEFAULT 0,
                    atr             REAL    DEFAULT 0,
                    leverage        INTEGER DEFAULT 1,
                    quantity        REAL    DEFAULT 0,
                    notional        REAL    DEFAULT 0,
                    strategy_name   TEXT    DEFAULT '',
                    take_profit     REAL,
                    stop_loss       REAL,
                    score           REAL    DEFAULT 0,
                    hold_bars       INTEGER DEFAULT 0,
                    cooldown        INTEGER DEFAULT 0,
                    consecutive_losses INTEGER DEFAULT 0,
                    trailing_sl     REAL,
                    status          TEXT    DEFAULT '',
                    note            TEXT    DEFAULT '',
                    agent_active_strategy   TEXT    DEFAULT '',
                    agent_reasoning         TEXT    DEFAULT '',
                    agent_hold_bars_remaining INTEGER DEFAULT 0,
                    agent_period_pnl_pct    REAL    DEFAULT 0,
                    agent_period_trades     INTEGER DEFAULT 0,
                    agent_pending_switch    INTEGER DEFAULT 0
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_strategy_decisions_symbol_ts
                ON strategy_decisions (symbol, timestamp DESC)
            """)
            conn.commit()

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

    # ---- write ----
    def upsert_bars(self, symbol: str, bars: List[dict]):
        """Insert or replace OHLCV bars."""
        if not bars:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO ohlcv (symbol, timestamp, open, high, low, close, volume)
                VALUES (:symbol, :timestamp, :open, :high, :low, :close, :volume)
                """,
                [{"symbol": symbol, **b} for b in bars],
            )
            conn.commit()

    # ---- read ----
    def query_latest(self, symbol: str, window_minutes: int = 60) -> List[dict]:
        """Return the most recent *window_minutes* bars for *symbol*."""
        cutoff = (datetime.now(tz=timezone.utc) - timedelta(minutes=window_minutes)).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        with self._connect() as conn:
            cur = conn.execute(
                """
                SELECT symbol, timestamp, open, high, low, close, volume
                FROM ohlcv
                WHERE symbol = ? AND timestamp >= ?
                ORDER BY timestamp ASC
                """,
                (symbol, cutoff),
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def query_range(self, symbol: str, start: str, end: str) -> List[dict]:
        """Return bars in [start, end] for *symbol*."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                SELECT symbol, timestamp, open, high, low, close, volume
                FROM ohlcv
                WHERE symbol = ? AND timestamp >= ? AND timestamp <= ?
                ORDER BY timestamp ASC
                """,
                (symbol, start, end),
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def get_latest_timestamp(self, symbol: str) -> Optional[str]:
        """Return the latest timestamp for a symbol, or None."""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT MAX(timestamp) FROM ohlcv WHERE symbol = ?", (symbol,)
            )
            row = cur.fetchone()
            return row[0] if row and row[0] else None

    # ==================================================================
    # 交易记录 (trade_log) — 写入 / 查询 / 统计
    # ==================================================================

    _TRADE_COLS = [
        "timestamp", "symbol", "side", "signal", "order_type",
        "quantity", "price", "leverage", "notional",
        "take_profit", "stop_loss",
        "position_before", "position_after",
        "entry_price", "exit_price", "realized_pnl", "pnl_pct", "fee",
        "strategy_name", "atr", "mode",
        "order_id", "status", "note",
    ]

    # ==================================================================
    # 策略决策记录 (strategy_decisions) — 写入 / 查询
    # ==================================================================

    _DECISION_COLS = [
        "timestamp", "symbol", "signal", "price", "current_pos",
        "equity", "atr", "leverage",
        "quantity", "notional", "strategy_name", "take_profit", "stop_loss",
        "score", "hold_bars",
        "cooldown", "consecutive_losses", "trailing_sl",
        "status", "note",
        # Agent 元策略附加字段
        "agent_active_strategy", "agent_reasoning",
        "agent_hold_bars_remaining", "agent_period_pnl_pct",
        "agent_period_trades", "agent_pending_switch",
    ]

    def insert_decision(self, record: dict) -> int:
        """插入一条策略决策记录，返回自增 id。"""
        cols = [c for c in self._DECISION_COLS if c in record]
        placeholders = ", ".join(f":{c}" for c in cols)
        col_names = ", ".join(cols)
        with self._connect() as conn:
            cur = conn.execute(
                f"INSERT INTO strategy_decisions ({col_names}) VALUES ({placeholders})",
                {c: record[c] for c in cols},
            )
            conn.commit()
            return cur.lastrowid  # type: ignore[return-value]

    def query_decisions(
        self,
        symbol: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[dict]:
        """查询策略决策记录。"""
        clauses: List[str] = []
        params: List = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol)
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
        """清理旧的策略决策记录，仅保留最近 keep_count 条。"""
        with self._connect() as conn:
            conn.execute(
                f"""
                DELETE FROM strategy_decisions
                WHERE id NOT IN (
                    SELECT id FROM strategy_decisions ORDER BY id DESC LIMIT ?
                )
                """,
                (keep_count,),
            )
            conn.commit()

    # ==================================================================
    # Dashboard 聚合查询
    # ==================================================================

    def get_dashboard_performance(
        self,
        symbol: Optional[str] = None,
        window_minutes: int = 60,
    ) -> dict:
        """为 dashboard 返回合并后的数据: equity_curve + signals + ohlcv.

        - equity_curve: 从 strategy_decisions 取 (timestamp, equity)，计算 return_pct
        - signals: 合并 strategy_decisions(非 HOLD 信号) 和 trade_log，
          trade_log 的执行记录会覆盖同时间窗口内的决策记录
        - ohlcv: 最近 window_minutes 分钟的 K 线数据
        """
        cutoff = (
            datetime.now(tz=timezone.utc) - timedelta(minutes=window_minutes)
        ).strftime("%Y-%m-%d %H:%M:%S")

        sym_clause = "AND symbol = ?" if symbol else ""
        sym_params: list = [symbol] if symbol else []

        with self._connect() as conn:
            # ── 1. Equity curve from strategy_decisions ──
            cur = conn.execute(
                f"""
                SELECT timestamp, equity
                FROM strategy_decisions
                WHERE timestamp >= ? {sym_clause}
                ORDER BY timestamp ASC
                """,
                [cutoff] + sym_params,
            )
            eq_rows = cur.fetchall()
            equity_curve: list = []
            if eq_rows:
                first_equity = eq_rows[0][1] if eq_rows[0][1] else 0
                for ts, eq in eq_rows:
                    ret_pct = (
                        ((eq - first_equity) / first_equity * 100)
                        if first_equity > 0
                        else 0.0
                    )
                    equity_curve.append({
                        "timestamp": ts,
                        "equity": eq,
                        "return_pct": round(ret_pct, 4),
                    })

            # ── 2. Signals: non-HOLD decisions ──
            cur = conn.execute(
                f"""
                SELECT timestamp, symbol, signal, price, current_pos,
                       equity, leverage, quantity, notional,
                       strategy_name, take_profit, stop_loss, status, note,
                       agent_active_strategy
                FROM strategy_decisions
                WHERE timestamp >= ? {sym_clause}
                  AND signal != 'HOLD' AND signal != ''
                ORDER BY timestamp ASC
                """,
                [cutoff] + sym_params,
            )
            dec_cols = [d[0] for d in cur.description]
            decisions = [dict(zip(dec_cols, row)) for row in cur.fetchall()]

            # ── 3. Executed trades from trade_log ──
            cur = conn.execute(
                f"""
                SELECT timestamp, symbol, side, signal, quantity, price,
                       leverage, notional, take_profit, stop_loss,
                       realized_pnl, pnl_pct, fee, strategy_name, status
                FROM trade_log
                WHERE timestamp >= ? {sym_clause}
                ORDER BY timestamp ASC
                """,
                [cutoff] + sym_params,
            )
            trade_cols = [d[0] for d in cur.description]
            trades = [dict(zip(trade_cols, row)) for row in cur.fetchall()]

            # ── 4. Merge: build unified signals list ──
            # Use trade_log as the authoritative source for executed trades.
            # For each trade, try to match a decision within ±120s.
            # Unmatched decisions are kept as "signal-only" entries.
            matched_decision_ts: set = set()
            merged_signals: list = []

            for t in trades:
                t_ts = t["timestamp"]
                # Try to find matching decision
                best_match = None
                for d in decisions:
                    d_ts = d["timestamp"]
                    try:
                        diff = abs(
                            (datetime.strptime(t_ts, "%Y-%m-%d %H:%M:%S")
                             - datetime.strptime(d_ts, "%Y-%m-%d %H:%M:%S")).total_seconds()
                        )
                        if diff <= 120 and d_ts not in matched_decision_ts:
                            if best_match is None or diff < best_match[1]:
                                best_match = (d, diff)
                    except Exception:
                        continue

                entry = {
                    "timestamp": t_ts,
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
                    "source": "trade_log",
                }
                if best_match:
                    matched_decision_ts.add(best_match[0]["timestamp"])
                    # Enrich with decision data if trade is missing info
                    d = best_match[0]
                    if not entry["strategy_name"]:
                        entry["strategy_name"] = d.get("strategy_name", "")
                    entry["agent_active_strategy"] = d.get("agent_active_strategy", "")
                merged_signals.append(entry)

            # Add unmatched decisions (signals that weren't executed)
            for d in decisions:
                if d["timestamp"] in matched_decision_ts:
                    continue
                merged_signals.append({
                    "timestamp": d["timestamp"],
                    "symbol": d.get("symbol", ""),
                    "signal": d.get("signal", ""),
                    "price": d.get("price", 0),
                    "quantity": d.get("quantity", 0),
                    "leverage": d.get("leverage", 1),
                    "notional": d.get("notional", 0),
                    "take_profit": d.get("take_profit"),
                    "stop_loss": d.get("stop_loss"),
                    "realized_pnl": None,
                    "pnl_pct": None,
                    "fee": None,
                    "strategy_name": d.get("strategy_name", ""),
                    "agent_active_strategy": d.get("agent_active_strategy", ""),
                    "status": d.get("status", ""),
                    "source": "decision",
                })

            # Sort merged signals by timestamp
            merged_signals.sort(key=lambda x: x["timestamp"])

            # ── 5. OHLCV data ──
            ohlcv_rows = self.query_latest(
                symbol or "", window_minutes=window_minutes
            ) if symbol else []

        return {
            "equity_curve": equity_curve,
            "signals": merged_signals,
            "ohlcv": ohlcv_rows,
        }

    # ==================================================================
    # 交易记录 (trade_log) — 写入 / 查询 / 统计
    # ==================================================================

    def insert_trade(self, record: dict) -> int:
        """插入一条交易记录，返回自增 id。

        *record* 的 key 应与 _TRADE_COLS 对齐，缺失字段会使用 DB 默认值。
        """
        cols = [c for c in self._TRADE_COLS if c in record]
        placeholders = ", ".join(f":{c}" for c in cols)
        col_names = ", ".join(cols)
        with self._connect() as conn:
            cur = conn.execute(
                f"INSERT INTO trade_log ({col_names}) VALUES ({placeholders})",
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
        """查询交易记录，支持按 symbol / 时间范围 / 策略 / 信号过滤。"""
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
                SELECT id, {', '.join(self._TRADE_COLS)}
                FROM trade_log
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
        """返回满足条件的交易记录总数。"""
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
                f"SELECT COUNT(*) FROM trade_log {where}", params
            )
            return cur.fetchone()[0]

    def get_trade_stats(
        self,
        symbol: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        strategy_name: Optional[str] = None,
    ) -> dict:
        """汇总交易统计：胜率、盈亏、最大单笔盈亏等。"""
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
            # 总交易次数及方向统计
            cur = conn.execute(
                f"SELECT COUNT(*) FROM trade_log {where}", params,
            )
            total = cur.fetchone()[0]

            cur = conn.execute(
                f"SELECT COUNT(*) FROM trade_log {where} {'AND' if where else 'WHERE'} side = 'BUY'",
                params,
            )
            buy_count = cur.fetchone()[0]

            cur = conn.execute(
                f"SELECT COUNT(*) FROM trade_log {where} {'AND' if where else 'WHERE'} side = 'SELL'",
                params,
            )
            sell_count = cur.fetchone()[0]

            cur = conn.execute(
                f"SELECT COUNT(*) FROM trade_log {where} {'AND' if where else 'WHERE'} signal = 'CLOSE'",
                params,
            )
            close_count = cur.fetchone()[0]

            # 盈亏统计（仅统计有 realized_pnl 的记录）
            pnl_where = f"{where} {'AND' if where else 'WHERE'} realized_pnl IS NOT NULL"
            cur = conn.execute(
                f"SELECT COALESCE(SUM(realized_pnl), 0) FROM trade_log {pnl_where}",
                params,
            )
            total_pnl = cur.fetchone()[0]

            cur = conn.execute(
                f"SELECT COUNT(*) FROM trade_log {pnl_where} AND realized_pnl > 0",
                params,
            )
            win_count = cur.fetchone()[0]

            cur = conn.execute(
                f"SELECT COUNT(*) FROM trade_log {pnl_where} AND realized_pnl < 0",
                params,
            )
            loss_count = cur.fetchone()[0]

            pnl_trades = win_count + loss_count
            win_rate = (win_count / pnl_trades * 100) if pnl_trades > 0 else 0.0
            avg_pnl = (total_pnl / pnl_trades) if pnl_trades > 0 else 0.0

            cur = conn.execute(
                f"SELECT COALESCE(MAX(realized_pnl), 0) FROM trade_log {pnl_where}",
                params,
            )
            max_win = cur.fetchone()[0]

            cur = conn.execute(
                f"SELECT COALESCE(MIN(realized_pnl), 0) FROM trade_log {pnl_where}",
                params,
            )
            max_loss = cur.fetchone()[0]

            cur = conn.execute(
                f"SELECT COALESCE(SUM(fee), 0) FROM trade_log {where}",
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


# ===========================================================================
# Background data collector
# ===========================================================================

class OHLCVCollector:
    """Background collector that uses Binance WebSocket streams for real-time
    1-minute kline data, with automatic reconnection and gap detection.

    - On startup, back-fills any data gaps via the REST API (handles first-run
      and restart-after-downtime scenarios).
    - Subscribes to combined WebSocket kline streams for all configured symbols.
    - On each kline close event (``k.x == true``), immediately upserts the bar
      into the local SQLite database — no polling delay.
    - Automatic reconnection with exponential back-off (5 s → 5 min cap).
    - Periodic health-check thread detects and fills gaps caused by transient
      network issues.
    - Falls back to REST polling if the ``websocket-client`` library is missing.
    """

    def __init__(self, symbols: List[str], db: OHLCVDatabase, poll_interval: int = 60):
        self.symbols = [s.upper() for s in symbols]
        self.db = db
        self.poll_interval = poll_interval  # also used as REST fallback interval
        self.client = Spot()  # REST client for backfill & health-check
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._health_thread: Optional[threading.Thread] = None
        self._ws: Optional[object] = None  # WebSocketApp instance
        self._reconnect_delay = 5        # current back-off (seconds)
        self._reconnect_delay_init = 5
        self._reconnect_delay_max = 300  # 5 minutes cap
        self._health_check_interval = 300  # 5 minutes

    # ---- internal helpers (REST, used for backfill) -----------------------

    @staticmethod
    def _parse_klines(raw: list) -> List[dict]:
        """Convert raw Binance kline rows to dicts."""
        bars: List[dict] = []
        for k in raw:
            ts = datetime.fromtimestamp(k[0] / 1000, tz=timezone.utc)
            bars.append(
                {
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "open": float(k[1]),
                    "high": float(k[2]),
                    "low": float(k[3]),
                    "close": float(k[4]),
                    "volume": float(k[5]),
                }
            )
        return bars

    def _fetch_recent_klines(self, symbol: str, limit: int = 5) -> List[dict]:
        """Fetch the last *limit* closed 1-minute klines from Binance REST API."""
        try:
            raw = self.client.klines(symbol=symbol, interval="1m", limit=limit)
        except Exception as e:
            logger.error(f"[Collector] Failed to fetch klines for {symbol}: {e}")
            return []
        return self._parse_klines(raw)

    def _fetch_klines_range(
        self, symbol: str, start_ms: int, end_ms: int
    ) -> List[dict]:
        """Fetch 1m klines in [start_ms, end_ms] with auto-pagination (max 1000/req).

        Used to back-fill gaps after a program restart.
        """
        all_bars: List[dict] = []
        current_start = start_ms

        while current_start < end_ms:
            try:
                raw = self.client.klines(
                    symbol=symbol,
                    interval="1m",
                    startTime=current_start,
                    endTime=end_ms,
                    limit=1000,
                )
            except Exception as e:
                logger.error(f"[Collector] Failed to fetch range klines for {symbol}: {e}")
                break

            if not raw:
                break

            all_bars.extend(self._parse_klines(raw))

            # Advance past the last bar's open_time
            last_open_ms = raw[-1][0]
            if last_open_ms <= current_start:
                break  # Safety: avoid infinite loop
            current_start = last_open_ms + 60_000  # next minute

            if len(raw) < 1000:
                break  # Less than a full page ⇒ reached the end

        return all_bars

    # ---- gap detection & back-fill (REST) ---------------------------------

    def _backfill(self, symbol: str):
        """Detect data gaps and fetch missing bars from Binance REST API.

        1. If the DB has no data for this symbol → fetch last 1000 bars (first run).
        2. If the DB has data → compute gap between latest DB timestamp and now,
           then fetch only the missing range.  Handles arbitrarily long gaps.
        """
        latest_ts = self.db.get_latest_timestamp(symbol)
        now_utc = datetime.now(tz=timezone.utc)

        if latest_ts is None:
            # First run: seed with last 1000 bars (~16.7 hours)
            bars = self._fetch_recent_klines(symbol, limit=1000)
            if bars:
                self.db.upsert_bars(symbol, bars)
                logger.info(f"[Collector] {symbol}: first-run seed {len(bars)} bars")
            return

        # Parse the latest DB timestamp (stored as UTC string)
        db_latest = datetime.strptime(latest_ts, "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=timezone.utc
        )
        gap_minutes = (now_utc - db_latest).total_seconds() / 60.0

        if gap_minutes <= 2:
            logger.info(f"[Collector] {symbol}: no gap (latest={latest_ts})")
            return

        # Fetch from db_latest + 1 min  →  now
        start_ms = int((db_latest + timedelta(minutes=1)).timestamp() * 1000)
        end_ms = int(now_utc.timestamp() * 1000)

        logger.info(
            f"[Collector] {symbol}: detected gap of ~{int(gap_minutes)} min, "
            f"back-filling {latest_ts} → {now_utc.strftime('%Y-%m-%d %H:%M:%S')}"
        )

        bars = self._fetch_klines_range(symbol, start_ms, end_ms)
        if bars:
            self.db.upsert_bars(symbol, bars)
            logger.info(f"[Collector] {symbol}: back-filled {len(bars)} bars")
        else:
            logger.info(f"[Collector] {symbol}: no new bars to back-fill")

    # ---- REST polling (fallback when WebSocket unavailable) ---------------

    def _poll_once(self):
        for symbol in self.symbols:
            bars = self._fetch_recent_klines(symbol, limit=5)
            if bars:
                self.db.upsert_bars(symbol, bars)
                logger.info(
                    f"[Collector] {symbol}: upserted {len(bars)} bars, "
                    f"latest={bars[-1]['timestamp']}"
                )

    # ---- WebSocket callbacks ----------------------------------------------

    def _on_ws_message(self, ws, message: str):
        """Process incoming WebSocket kline message.

        Only acts on *closed* candles (``k.x == true``) to avoid partial writes.
        """
        try:
            data = json.loads(message)
            # Combined stream wraps the payload in {"stream": ..., "data": ...}
            if "data" in data:
                data = data["data"]
            if data.get("e") != "kline":
                return

            kline = data["k"]
            if not kline.get("x"):  # candle not yet closed
                return

            symbol = kline["s"].upper()
            bar = {
                "timestamp": datetime.fromtimestamp(
                    kline["t"] / 1000, tz=timezone.utc
                ).strftime("%Y-%m-%d %H:%M:%S"),
                "open": float(kline["o"]),
                "high": float(kline["h"]),
                "low": float(kline["l"]),
                "close": float(kline["c"]),
                "volume": float(kline["v"]),
            }
            self.db.upsert_bars(symbol, [bar])
            logger.info(
                f"[WS] {symbol}: bar closed {bar['timestamp']} "
                f"O={bar['open']} H={bar['high']} L={bar['low']} "
                f"C={bar['close']} V={bar['volume']}"
            )
        except Exception as e:
            logger.error(f"[WS] Error processing message: {e}")

    def _on_ws_error(self, ws, error):
        logger.error(f"[WS] Error: {error}")

    def _on_ws_close(self, ws, *args, **kwargs):
        logger.warning("[WS] Connection closed")

    def _on_ws_open(self, ws):
        logger.info(f"[WS] Connected – streaming {len(self.symbols)} symbol(s)")
        # Reset reconnect back-off on successful connection
        self._reconnect_delay = self._reconnect_delay_init
        # Mini-backfill in a separate thread to cover any gap during (re)connect
        threading.Thread(
            target=self._mini_backfill, daemon=True, name="ws-mini-backfill"
        ).start()

    def _mini_backfill(self):
        """Fetch the last few bars via REST to cover gaps during (re)connection."""
        for symbol in self.symbols:
            try:
                bars = self._fetch_recent_klines(symbol, limit=5)
                if bars:
                    self.db.upsert_bars(symbol, bars)
                    logger.info(f"[WS] {symbol}: mini-backfill {len(bars)} bars")
            except Exception as e:
                logger.error(f"[WS] Mini-backfill failed for {symbol}: {e}")

    # ---- WebSocket URL builder --------------------------------------------

    def _build_ws_url(self) -> str:
        """Build a Binance combined-stream WebSocket URL for all symbols."""
        streams = "/".join(f"{s.lower()}@kline_1m" for s in self.symbols)
        return f"wss://stream.binance.com:9443/stream?streams={streams}"

    # ---- health check (periodic gap detection) ----------------------------

    def _health_check_loop(self):
        """Periodically verify data continuity and fill gaps via REST API."""
        while not self._stop_event.is_set():
            self._stop_event.wait(timeout=self._health_check_interval)
            if self._stop_event.is_set():
                break
            for symbol in self.symbols:
                try:
                    latest_ts = self.db.get_latest_timestamp(symbol)
                    if latest_ts is None:
                        continue
                    db_latest = datetime.strptime(
                        latest_ts, "%Y-%m-%d %H:%M:%S"
                    ).replace(tzinfo=timezone.utc)
                    now_utc = datetime.now(tz=timezone.utc)
                    gap_minutes = (now_utc - db_latest).total_seconds() / 60.0
                    if gap_minutes > 3:
                        logger.warning(
                            f"[HealthCheck] {symbol}: {int(gap_minutes)}min gap "
                            f"detected, backfilling"
                        )
                        limit = min(int(gap_minutes) + 2, 1000)
                        bars = self._fetch_recent_klines(symbol, limit=limit)
                        if bars:
                            self.db.upsert_bars(symbol, bars)
                            logger.info(
                                f"[HealthCheck] {symbol}: filled {len(bars)} bars"
                            )
                    else:
                        logger.debug(
                            f"[HealthCheck] {symbol}: OK (latest={latest_ts})"
                        )
                except Exception as e:
                    logger.error(f"[HealthCheck] {symbol}: error: {e}")

    # ---- main run loops ---------------------------------------------------

    def _run_websocket(self):
        """WebSocket streaming mode with automatic reconnection."""
        while not self._stop_event.is_set():
            try:
                url = self._build_ws_url()
                logger.info(f"[WS] Connecting to {url}")

                self._ws = _ws_module.WebSocketApp(
                    url,
                    on_message=self._on_ws_message,
                    on_error=self._on_ws_error,
                    on_close=self._on_ws_close,
                    on_open=self._on_ws_open,
                )
                # run_forever blocks until the connection drops
                self._ws.run_forever(ping_interval=30, ping_timeout=10)

                if self._stop_event.is_set():
                    break

                logger.warning(
                    f"[WS] Disconnected – reconnecting in "
                    f"{self._reconnect_delay}s ..."
                )
                self._stop_event.wait(timeout=self._reconnect_delay)
                self._reconnect_delay = min(
                    self._reconnect_delay * 2, self._reconnect_delay_max
                )

            except Exception as e:
                logger.error(f"[WS] Unexpected error: {e}")
                if self._stop_event.is_set():
                    break
                self._stop_event.wait(timeout=self._reconnect_delay)
                self._reconnect_delay = min(
                    self._reconnect_delay * 2, self._reconnect_delay_max
                )

    def _run_polling(self):
        """Fallback REST polling mode (used when websocket-client is missing)."""
        logger.warning(
            "[Collector] Running in REST polling mode "
            "(install websocket-client for WebSocket streaming)"
        )
        while not self._stop_event.is_set():
            self._poll_once()
            self._stop_event.wait(timeout=self.poll_interval)

    def _run(self):
        logger.info(
            f"[Collector] Started – symbols={self.symbols}, "
            f"mode={'WebSocket' if _ws_module else 'REST polling'}"
        )

        # 1. Back-fill any data gaps via REST API
        for symbol in self.symbols:
            try:
                self._backfill(symbol)
            except Exception as e:
                logger.error(f"[Collector] {symbol}: back-fill failed: {e}")

        # 2. Start periodic health-check thread
        self._health_thread = threading.Thread(
            target=self._health_check_loop, daemon=True, name="ohlcv-health-check"
        )
        self._health_thread.start()

        # 3. Stream data (WebSocket preferred, REST polling as fallback)
        if _ws_module is not None:
            self._run_websocket()
        else:
            self._run_polling()

        logger.info("[Collector] Stopped")

    # ---- public API -------------------------------------------------------

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="ohlcv-collector"
        )
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._ws:
            try:
                self._ws.close()
            except Exception:
                pass
        if self._thread:
            self._thread.join(timeout=10)


# ===========================================================================
# Futures WebSocket Manager (User Data Stream + markPrice)
# ===========================================================================

class FuturesWebSocketManager:
    """Manages WebSocket connections for Binance USDT-M Futures real-time data.

    Two independent streams:
      1. **User Data Stream** — account updates (positions, balances, order fills).
         Requires a listen-key that must be renewed every 30 min.
      2. **Market Data Stream** — ``<symbol>@markPrice@1s`` for real-time mark
         price and funding rate.

    Thread-safe caches are populated on startup via REST and then kept current
    through WebSocket events.  ``BinanceFuturesClient`` reads from these caches
    instead of issuing REST calls on every request.
    """

    # -- WebSocket → REST field mappings ------------------------------------
    _POS_FIELD_MAP = {
        "s": "symbol",
        "pa": "positionAmt",
        "ep": "entryPrice",
        "up": "unRealizedProfit",
        "mt": "marginType",
        "iw": "isolatedWallet",
        "ps": "positionSide",
    }
    _BAL_FIELD_MAP = {
        "a": "asset",
        "wb": "balance",
        "cw": "crossWalletBalance",
    }

    def __init__(self, client, symbols: List[str]):
        """
        Parameters
        ----------
        client : UMFutures
            An authenticated ``UMFutures`` instance (used for listen-key
            management and the initial REST data load).
        symbols : list[str]
            Symbols to subscribe to (e.g. ``["BTCUSDT", "ETHUSDT"]``).
        """
        self._client = client
        self._symbols = [s.upper() for s in symbols]
        self._stop_event = threading.Event()

        # ---- caches (guarded by _lock) ------------------------------------
        self._lock = threading.Lock()
        self._positions: dict = {}      # symbol → full position dict
        self._balances: dict = {}       # asset  → full balance dict
        self._mark_prices: dict = {}    # symbol → mark-price dict
        self._cache_ready = False

        # ---- listen key ---------------------------------------------------
        self._listen_key: Optional[str] = None

        # ---- threads & ws handles -----------------------------------------
        self._user_ws_thread: Optional[threading.Thread] = None
        self._market_ws_thread: Optional[threading.Thread] = None
        self._keepalive_thread: Optional[threading.Thread] = None
        self._user_ws = None
        self._market_ws = None

        # ---- reconnection -------------------------------------------------
        self._reconnect_delay_init = 5
        self._reconnect_delay_max = 300

    # =====================================================================
    # Listen-key lifecycle
    # =====================================================================

    def _create_listen_key(self) -> Optional[str]:
        try:
            resp = self._client.new_listen_key()
            key = resp.get("listenKey")
            if key:
                logger.info(f"[FuturesWS] Listen key created: {key[:10]}…")
            return key
        except Exception as e:
            logger.error(f"[FuturesWS] Failed to create listen key: {e}")
            return None

    def _renew_listen_key(self):
        try:
            self._client.renew_listen_key()
            logger.debug("[FuturesWS] Listen key renewed")
        except Exception as e:
            logger.warning(f"[FuturesWS] Listen key renewal failed: {e}")
            new_key = self._create_listen_key()
            if new_key and new_key != self._listen_key:
                self._listen_key = new_key
                # Force user-data WS reconnect so it uses the new key
                if self._user_ws:
                    try:
                        self._user_ws.close()
                    except Exception:
                        pass

    def _keepalive_loop(self):
        """Renew the listen key every 25 minutes."""
        while not self._stop_event.is_set():
            self._stop_event.wait(timeout=25 * 60)
            if self._stop_event.is_set():
                break
            self._renew_listen_key()

    # =====================================================================
    # Initial REST data load
    # =====================================================================

    def _load_initial_data(self):
        """Populate caches via REST so that reads work before the first WS event."""
        # -- positions --
        try:
            positions = self._client.get_position_risk()
            with self._lock:
                for p in positions:
                    sym = p.get("symbol", "")
                    if sym:
                        self._positions[sym] = p
            logger.info(
                f"[FuturesWS] Initial load: {len(positions)} position records"
            )
        except Exception as e:
            logger.error(f"[FuturesWS] Failed to load initial positions: {e}")

        # -- balances --
        try:
            balances = self._client.balance()
            with self._lock:
                for b in balances:
                    asset = b.get("asset", "")
                    if asset:
                        self._balances[asset] = b
            logger.info(
                f"[FuturesWS] Initial load: {len(balances)} balance records"
            )
        except Exception as e:
            logger.error(f"[FuturesWS] Failed to load initial balances: {e}")

        self._cache_ready = True

    # =====================================================================
    # User Data Stream callbacks
    # =====================================================================

    def _on_user_message(self, ws, message: str):
        try:
            data = json.loads(message)
            event = data.get("e")

            if event == "ACCOUNT_UPDATE":
                acct = data.get("a", {})
                # -- balances --
                for b in acct.get("B", []):
                    asset = b.get("a", "")
                    if not asset:
                        continue
                    with self._lock:
                        existing = self._balances.get(asset, {})
                        for ws_key, rest_key in self._BAL_FIELD_MAP.items():
                            if ws_key in b:
                                existing[rest_key] = b[ws_key]
                        self._balances[asset] = existing
                # -- positions --
                for p in acct.get("P", []):
                    sym = p.get("s", "")
                    if not sym:
                        continue
                    with self._lock:
                        existing = self._positions.get(sym, {})
                        for ws_key, rest_key in self._POS_FIELD_MAP.items():
                            if ws_key in p:
                                existing[rest_key] = p[ws_key]
                        self._positions[sym] = existing

                n_bal = len(acct.get("B", []))
                n_pos = len(acct.get("P", []))
                logger.info(
                    f"[FuturesWS] ACCOUNT_UPDATE: "
                    f"{n_bal} balance(s), {n_pos} position(s) updated"
                )

            elif event == "ORDER_TRADE_UPDATE":
                o = data.get("o", {})
                logger.info(
                    f"[FuturesWS] ORDER_UPDATE: {o.get('s')} "
                    f"{o.get('S')} {o.get('o')} → {o.get('X')}"
                )

            elif event == "listenKeyExpired":
                logger.warning(
                    "[FuturesWS] Listen key expired, will reconnect"
                )
                self._listen_key = self._create_listen_key()
                if self._user_ws:
                    try:
                        self._user_ws.close()
                    except Exception:
                        pass

        except Exception as e:
            logger.error(f"[FuturesWS] User-stream message error: {e}")

    def _on_user_open(self, ws):
        logger.info("[FuturesWS] User data stream connected")

    def _on_user_close(self, ws, *args, **kwargs):
        logger.warning("[FuturesWS] User data stream closed")

    def _on_user_error(self, ws, error):
        logger.error(f"[FuturesWS] User data stream error: {error}")

    # =====================================================================
    # Market Data Stream callbacks  (<symbol>@markPrice@1s)
    # =====================================================================

    def _on_market_message(self, ws, message: str):
        try:
            data = json.loads(message)
            if "data" in data:
                data = data["data"]
            if data.get("e") != "markPriceUpdate":
                return
            sym = data.get("s", "")
            with self._lock:
                self._mark_prices[sym] = {
                    "symbol": sym,
                    "markPrice": float(data.get("p", 0)),
                    "indexPrice": float(data.get("i", 0)),
                    "estimatedSettlePrice": float(data.get("P", 0)),
                    "lastFundingRate": float(data.get("r", 0)),
                    "nextFundingTime": data.get("T", 0),
                    "time": data.get("E", 0),
                }
        except Exception as e:
            logger.error(f"[FuturesWS] Market-stream message error: {e}")

    def _on_market_open(self, ws):
        logger.info(
            f"[FuturesWS] Market data stream connected "
            f"({len(self._symbols)} symbol(s))"
        )

    def _on_market_close(self, ws, *args, **kwargs):
        logger.warning("[FuturesWS] Market data stream closed")

    def _on_market_error(self, ws, error):
        logger.error(f"[FuturesWS] Market data stream error: {error}")

    # =====================================================================
    # WebSocket run loops (with auto-reconnect)
    # =====================================================================

    def _run_user_ws(self):
        """User Data Stream with auto-reconnection."""
        reconnect_delay = self._reconnect_delay_init
        while not self._stop_event.is_set():
            # Ensure we have a listen key
            if not self._listen_key:
                self._listen_key = self._create_listen_key()
            if not self._listen_key:
                logger.error(
                    "[FuturesWS] No listen key available, retrying in "
                    f"{reconnect_delay}s …"
                )
                self._stop_event.wait(timeout=reconnect_delay)
                reconnect_delay = min(
                    reconnect_delay * 2, self._reconnect_delay_max
                )
                continue

            try:
                url = f"wss://fstream.binance.com/ws/{self._listen_key}"
                logger.info("[FuturesWS] Connecting user data stream …")
                self._user_ws = _ws_module.WebSocketApp(
                    url,
                    on_message=self._on_user_message,
                    on_error=self._on_user_error,
                    on_close=self._on_user_close,
                    on_open=self._on_user_open,
                )
                self._user_ws.run_forever(ping_interval=30, ping_timeout=10)

                if self._stop_event.is_set():
                    break
                reconnect_delay = self._reconnect_delay_init
                logger.warning(
                    f"[FuturesWS] User stream reconnecting in "
                    f"{reconnect_delay}s …"
                )
                self._stop_event.wait(timeout=reconnect_delay)
            except Exception as e:
                logger.error(f"[FuturesWS] User stream error: {e}")
                if self._stop_event.is_set():
                    break
                self._stop_event.wait(timeout=reconnect_delay)
                reconnect_delay = min(
                    reconnect_delay * 2, self._reconnect_delay_max
                )

    def _run_market_ws(self):
        """markPrice stream with auto-reconnection."""
        reconnect_delay = self._reconnect_delay_init
        while not self._stop_event.is_set():
            try:
                streams = "/".join(
                    f"{s.lower()}@markPrice@1s" for s in self._symbols
                )
                url = f"wss://fstream.binance.com/stream?streams={streams}"
                logger.info("[FuturesWS] Connecting market data stream …")
                self._market_ws = _ws_module.WebSocketApp(
                    url,
                    on_message=self._on_market_message,
                    on_error=self._on_market_error,
                    on_close=self._on_market_close,
                    on_open=self._on_market_open,
                )
                self._market_ws.run_forever(ping_interval=30, ping_timeout=10)

                if self._stop_event.is_set():
                    break
                reconnect_delay = self._reconnect_delay_init
                logger.warning(
                    f"[FuturesWS] Market stream reconnecting in "
                    f"{reconnect_delay}s …"
                )
                self._stop_event.wait(timeout=reconnect_delay)
            except Exception as e:
                logger.error(f"[FuturesWS] Market stream error: {e}")
                if self._stop_event.is_set():
                    break
                self._stop_event.wait(timeout=reconnect_delay)
                reconnect_delay = min(
                    reconnect_delay * 2, self._reconnect_delay_max
                )

    # =====================================================================
    # Thread-safe cache accessors
    # =====================================================================

    def get_cached_positions(self) -> Optional[List[dict]]:
        """Return cached active (non-zero) positions, or *None* if cache
        is not yet ready (caller should fall back to REST)."""
        if not self._cache_ready:
            return None
        with self._lock:
            return [
                dict(p) for p in self._positions.values()
                if float(p.get("positionAmt", 0)) != 0
            ]

    def get_cached_balance(self) -> Optional[List[dict]]:
        """Return cached balances, or *None* if cache is not yet ready."""
        if not self._cache_ready:
            return None
        with self._lock:
            return [dict(b) for b in self._balances.values()]

    def get_cached_mark_price(self, symbol: str) -> Optional[dict]:
        """Return cached mark-price data for *symbol*, or *None*."""
        with self._lock:
            data = self._mark_prices.get(symbol.upper())
            return dict(data) if data else None

    def get_cached_leverage(self, symbol: str) -> Optional[dict]:
        """Derive leverage info from the cached position data."""
        if not self._cache_ready:
            return None
        with self._lock:
            p = self._positions.get(symbol.upper())
            if p is None:
                return None
            lev = int(p.get("leverage", 0))
            if lev == 0:
                try:
                    notional = abs(float(p.get("notional", 0)))
                    init_margin = float(
                        p.get("initialMargin", 0)
                        or p.get("positionInitialMargin", 0)
                    )
                    if init_margin > 0:
                        lev = round(notional / init_margin)
                except (ValueError, ZeroDivisionError):
                    lev = 1
            return {
                "symbol": symbol.upper(),
                "leverage": lev or 1,
                "marginType": p.get("marginType", "cross"),
                "isolated": p.get("isolated", False),
            }

    # =====================================================================
    # Lifecycle
    # =====================================================================

    def start(self):
        """Start all WebSocket streams + listen-key keep-alive."""
        if _ws_module is None:
            logger.warning(
                "[FuturesWS] websocket-client not installed, "
                "skipping WebSocket streams"
            )
            return

        self._stop_event.clear()

        # 1. Initial REST data load (populates cache before WS connects)
        self._load_initial_data()

        # 2. Listen-key keep-alive thread
        self._keepalive_thread = threading.Thread(
            target=self._keepalive_loop, daemon=True,
            name="futures-ws-keepalive",
        )
        self._keepalive_thread.start()

        # 3. User Data Stream thread
        self._user_ws_thread = threading.Thread(
            target=self._run_user_ws, daemon=True,
            name="futures-user-ws",
        )
        self._user_ws_thread.start()

        # 4. Market Data Stream thread
        self._market_ws_thread = threading.Thread(
            target=self._run_market_ws, daemon=True,
            name="futures-market-ws",
        )
        self._market_ws_thread.start()

        logger.info("[FuturesWS] All streams started")

    def stop(self):
        """Gracefully shut down all WebSocket streams."""
        self._stop_event.set()
        for ws in (self._user_ws, self._market_ws):
            if ws:
                try:
                    ws.close()
                except Exception:
                    pass
        # Close listen key on Binance side
        if self._listen_key:
            try:
                self._client.close_listen_key()
            except Exception:
                pass
        for t in (self._user_ws_thread, self._market_ws_thread,
                  self._keepalive_thread):
            if t:
                t.join(timeout=5)
        logger.info("[FuturesWS] All streams stopped")


# ===========================================================================
# Futures client wrapper
# ===========================================================================

class BinanceFuturesClient:
    """Thin wrapper around binance-connector UMFutures client.

    When ``start_websocket(symbols)`` is called, high-frequency read methods
    (``get_positions``, ``get_balance``, ``get_funding_rate``, ``get_leverage``)
    will read from a local WebSocket cache instead of issuing REST API calls,
    eliminating rate-limit pressure.  All methods still fall back to REST if
    the cache is unavailable.
    """

    def __init__(self):
        api_key = os.getenv("BINANCE_API_KEY", "")
        api_secret = os.getenv("BINANCE_API_SECRET", "")
        if not api_key or not api_secret:
            logger.warning(
                "[Futures] BINANCE_API_KEY / BINANCE_API_SECRET not set – "
                "account & order endpoints will fail."
            )
        if UMFutures is None:
            raise ImportError(
                "binance.um_futures not available. "
                "Install with: pip install binance-connector>=3.6"
            )
        self.client = UMFutures(key=api_key, secret=api_secret)
        self._ws_manager: Optional[FuturesWebSocketManager] = None

    # ---- WebSocket lifecycle ----

    def start_websocket(self, symbols: List[str]):
        """Start WebSocket streams for real-time position / balance / price data."""
        if self._ws_manager:
            self._ws_manager.stop()
        self._ws_manager = FuturesWebSocketManager(self.client, symbols)
        self._ws_manager.start()

    def stop_websocket(self):
        """Stop WebSocket streams."""
        if self._ws_manager:
            self._ws_manager.stop()
            self._ws_manager = None

    # ---- account info ----
    def get_account_info(self) -> dict:
        """Return full futures account information (always REST)."""
        return self.client.account()

    def get_balance(self) -> list:
        """Return futures account balances.

        Reads from WebSocket cache when available; falls back to REST.
        """
        if self._ws_manager:
            cached = self._ws_manager.get_cached_balance()
            if cached is not None:
                logger.debug("[Futures] get_balance → WebSocket cache")
                return cached
        return self.client.balance()

    def get_positions(self) -> list:
        """Return active positions with full real-time data.

        Reads from WebSocket cache when available; falls back to REST.
        If the response doesn't include a ``leverage`` field (v3 API),
        we compute it from notional / initialMargin.
        """
        active: Optional[list] = None

        # --- try WebSocket cache first ---
        if self._ws_manager:
            cached = self._ws_manager.get_cached_positions()
            if cached is not None:
                logger.debug("[Futures] get_positions → WebSocket cache")
                active = cached

        # --- REST fallback ---
        if active is None:
            try:
                positions = self.client.get_position_risk()
                active = [
                    p for p in positions
                    if float(p.get("positionAmt", 0)) != 0
                ]
            except Exception as e:
                logger.warning(
                    f"[Futures] get_position_risk failed ({e}), "
                    f"falling back to account()"
                )
                account = self.client.account()
                positions = account.get("positions", [])
                active = [
                    p for p in positions
                    if float(p.get("positionAmt", 0)) != 0
                ]

        # 补充 leverage 字段（v3 positionRisk 可能不返回该字段）
        for p in active:
            if "leverage" not in p or not p["leverage"]:
                try:
                    notional = abs(float(p.get("notional", 0)))
                    initial_margin = float(
                        p.get("initialMargin", 0)
                        or p.get("positionInitialMargin", 0)
                    )
                    if initial_margin > 0:
                        p["leverage"] = str(round(notional / initial_margin))
                    else:
                        p["leverage"] = "1"
                except (ValueError, ZeroDivisionError):
                    p["leverage"] = "1"
        return active

    # ---- leverage & margin ----
    def get_leverage(self, symbol: str) -> dict:
        """Return current leverage and margin type for a symbol.

        Reads from WebSocket cache when available; falls back to REST.
        """
        # --- try WebSocket cache first ---
        if self._ws_manager:
            cached = self._ws_manager.get_cached_leverage(symbol)
            if cached is not None:
                logger.debug(f"[Futures] get_leverage({symbol}) → WebSocket cache")
                return cached

        # --- REST ---
        try:
            positions = self.client.get_position_risk(symbol=symbol.upper())
            for p in positions:
                if p["symbol"] == symbol.upper():
                    lev = int(p.get("leverage", 0))
                    if lev == 0:
                        try:
                            notional = abs(float(p.get("notional", 0)))
                            initial_margin = float(
                                p.get("initialMargin", 0)
                                or p.get("positionInitialMargin", 0)
                            )
                            if initial_margin > 0:
                                lev = round(notional / initial_margin)
                        except (ValueError, ZeroDivisionError):
                            lev = 1
                    return {
                        "symbol": symbol.upper(),
                        "leverage": lev or 1,
                        "marginType": p.get("marginType", "cross"),
                        "isolated": p.get("isolated", False),
                    }
        except Exception:
            pass
        # Fallback
        account = self.client.account()
        for p in account.get("positions", []):
            if p["symbol"] == symbol.upper():
                return {
                    "symbol": symbol.upper(),
                    "leverage": int(p.get("leverage", 1)),
                    "marginType": p.get("marginType", "cross"),
                    "isolated": p.get("isolated", False),
                }
        return {"symbol": symbol.upper(), "leverage": None, "marginType": None}

    def set_leverage(self, symbol: str, leverage: int) -> dict:
        """Change leverage for a symbol. Returns Binance response."""
        return self.client.change_leverage(symbol=symbol.upper(), leverage=leverage)

    def set_margin_type(self, symbol: str, margin_type: str) -> dict:
        """Change margin type (ISOLATED or CROSSED) for a symbol."""
        return self.client.change_margin_type(
            symbol=symbol.upper(), marginType=margin_type.upper()
        )

    # ---- orders (regular) ----
    def place_order(self, req: FuturesOrderRequest) -> dict:
        """Place a USDT-M perpetual futures order (MARKET / LIMIT only).

        For conditional orders (STOP_MARKET, TAKE_PROFIT_MARKET, etc.)
        use place_algo_order() instead – Binance now requires the Algo API.
        """
        params: dict = {
            "symbol": req.symbol.upper(),
            "side": req.side.value,
            "type": req.order_type.value,
        }
        if req.quantity is not None:
            params["quantity"] = req.quantity
        if req.price is not None:
            params["price"] = req.price
        if req.position_side is not None:
            params["positionSide"] = req.position_side.value
        if req.time_in_force is not None:
            params["timeInForce"] = req.time_in_force
        if req.reduce_only is not None:
            params["reduceOnly"] = str(req.reduce_only).lower()
        if req.close_position is not None:
            params["closePosition"] = str(req.close_position).lower()

        return self.client.new_order(**params)

    # ---- orders (algo / conditional: TP, SL, trailing stop) ----
    def _algo_order(self, params: dict) -> dict:
        """Send a signed request to POST /fapi/v1/algoOrder.

        The binance-futures-connector SDK does not have a built-in method for
        algo orders, so we call the underlying ``sign_request`` directly.
        """
        return self.client.sign_request("POST", "/fapi/v1/algoOrder", params)

    def place_algo_order(
        self,
        symbol: str,
        side: str,
        order_type: str,
        trigger_price: float,
        quantity: Optional[float] = None,
        close_position: bool = False,
        position_side: str = "BOTH",
        price: Optional[float] = None,
        working_type: str = "CONTRACT_PRICE",
    ) -> dict:
        """Place a conditional (algo) order – STOP_MARKET, TAKE_PROFIT_MARKET, etc."""
        params: dict = {
            "algoType": "CONDITIONAL",
            "symbol": symbol.upper(),
            "side": side,
            "type": order_type,
            "triggerPrice": trigger_price,
            "positionSide": position_side,
            "workingType": working_type,
        }
        if close_position:
            params["closePosition"] = "true"
        elif quantity is not None:
            params["quantity"] = quantity
        if price is not None:
            params["price"] = price
        return self._algo_order(params)

    def _resolve_tp_sl_prices(
        self,
        req: FuturesOrderWithTPSLRequest,
        entry_price: float,
    ) -> tuple:
        """Convert TP/SL values to absolute trigger prices based on tp_sl_mode.

        Formulas (long / BUY side):
            ROI%  = (exit - entry) / entry * leverage * 100
            =>  exit = entry * (1 + ROI% / leverage / 100)
            PnL   = (exit - entry) * quantity
            =>  exit = entry + PnL / quantity

        For short / SELL side, the signs are flipped.

        Returns (tp_price, sl_price) – either may be None.
        """
        mode = req.tp_sl_mode
        is_long = req.side == OrderSide.BUY
        tp_price: Optional[float] = None
        sl_price: Optional[float] = None

        if mode == TPSLMode.PRICE:
            tp_price = req.take_profit
            sl_price = req.stop_loss

        elif mode == TPSLMode.ROI:
            # Need leverage to convert ROI% → price
            lev_info = self.get_leverage(req.symbol)
            leverage = lev_info.get("leverage") or 1

            if req.take_profit is not None:
                roi = req.take_profit / 100.0  # e.g. 5 → 0.05
                if is_long:
                    tp_price = entry_price * (1 + roi / leverage)
                else:
                    tp_price = entry_price * (1 - roi / leverage)

            if req.stop_loss is not None:
                roi = req.stop_loss / 100.0
                if is_long:
                    sl_price = entry_price * (1 - roi / leverage)
                else:
                    sl_price = entry_price * (1 + roi / leverage)

        elif mode == TPSLMode.PNL:
            qty = req.quantity
            if req.take_profit is not None:
                if is_long:
                    tp_price = entry_price + req.take_profit / qty
                else:
                    tp_price = entry_price - req.take_profit / qty

            if req.stop_loss is not None:
                if is_long:
                    sl_price = entry_price - req.stop_loss / qty
                else:
                    sl_price = entry_price + req.stop_loss / qty

        # Round to 2 decimal places (USDT price precision for BTC)
        if tp_price is not None:
            tp_price = round(tp_price, 2)
        if sl_price is not None:
            sl_price = round(sl_price, 2)

        return tp_price, sl_price

    def _cancel_existing_tpsl(self, symbol: str, side: str) -> List[dict]:
        """Cancel all open algo TP/SL orders for *symbol* on the given *side*.

        This prevents the Binance -4130 error:
        'An open stop or take profit order with GTE and closePosition
         in the direction is existing.'

        Returns a list of cancel responses (may be empty).
        """
        cancelled: List[dict] = []
        try:
            open_algos = self.get_open_algo_orders(symbol)
            # open_algos may be a dict with an "orders" key or a list
            orders = open_algos if isinstance(open_algos, list) else open_algos.get("orders", [])
            for order in orders:
                order_side = order.get("side", "")
                order_type = order.get("orderType", "") or order.get("type", "")
                algo_id = order.get("algoId")
                if (
                    order_side == side
                    and order_type in ("STOP_MARKET", "TAKE_PROFIT_MARKET", "STOP", "TAKE_PROFIT")
                    and algo_id
                ):
                    try:
                        resp = self.cancel_algo_order(symbol, int(algo_id))
                        cancelled.append(resp)
                        logger.info(f"[Futures] Cancelled old algo order {algo_id} ({order_type} {order_side})")
                    except Exception as e:
                        logger.warning(f"[Futures] Failed to cancel algo order {algo_id}: {e}")
        except Exception as e:
            logger.warning(f"[Futures] Failed to query open algo orders: {e}")
        return cancelled

    def place_order_with_tpsl(self, req: FuturesOrderWithTPSLRequest) -> dict:
        """Place a main order + optional TP / SL algo orders in one call.

        When reduce_only=True:
          - The main order is sent with reduceOnly=true (close position)
          - TP/SL are skipped entirely
          - Existing TP/SL algo orders in the same direction are cancelled

        When reduce_only is False/None (default, open position):
          - Automatically cancels any existing TP/SL algo orders in the
            closing direction before placing new ones
          - Places TP and SL algo orders if specified

        Returns a dict with keys:
          - main_order, tp_order, sl_order
          - cancelled_old_orders (list of old TP/SL that were cancelled)
          - entry_price, tp_trigger_price, sl_trigger_price  (for reference)
        """
        is_reduce = req.reduce_only is True

        # --- cancel existing TP/SL ---
        # For reduce: cancel TP/SL on the same side (position is being closed)
        # For open/reverse: cancel BOTH sides (old position's TP/SL + prevent
        #   conflicts).  In one-way mode there's only one position at a time,
        #   so clearing both sides is safe and handles reversal correctly.
        if is_reduce:
            cancelled = self._cancel_existing_tpsl(req.symbol, req.side.value)
        else:
            cancelled = self._cancel_existing_tpsl(req.symbol, "BUY") + \
                        self._cancel_existing_tpsl(req.symbol, "SELL")

        # --- main order (MARKET / LIMIT via regular API) ---
        main_params: dict = {
            "symbol": req.symbol.upper(),
            "side": req.side.value,
            "type": req.order_type.value,
            "quantity": req.quantity,
        }
        if req.price is not None:
            main_params["price"] = req.price
        if req.time_in_force is not None:
            main_params["timeInForce"] = req.time_in_force
        if req.position_side is not None:
            main_params["positionSide"] = req.position_side.value
        if is_reduce:
            main_params["reduceOnly"] = "true"

        main_order = self.client.new_order(**main_params)

        result: dict = {
            "main_order": main_order,
            "tp_order": None,
            "sl_order": None,
            "cancelled_old_orders": cancelled,
            "entry_price": None,
            "tp_trigger_price": None,
            "sl_trigger_price": None,
            "tp_sl_mode": req.tp_sl_mode.value,
            "reduce_only": is_reduce,
        }

        # --- reduce-only: no TP/SL needed, return early ---
        if is_reduce:
            return result

        # --- Determine entry price from fill ---
        entry_price = float(main_order.get("avgPrice", 0))
        if entry_price == 0:
            entry_price = req.price or float(
                self.client.mark_price(symbol=req.symbol.upper()).get("markPrice", 0)
            )
        result["entry_price"] = entry_price

        # Resolve TP / SL to absolute trigger prices
        tp_price, sl_price = self._resolve_tp_sl_prices(req, entry_price)
        result["tp_trigger_price"] = tp_price
        result["sl_trigger_price"] = sl_price
        pos_side = req.position_side.value if req.position_side else "BOTH"

        # TP/SL algo orders are placed on the *closing* side
        close_side = "SELL" if req.side == OrderSide.BUY else "BUY"

        # --- take profit (via Algo Order API) ---
        if tp_price is not None:
            result["tp_order"] = self.place_algo_order(
                symbol=req.symbol,
                side=close_side,
                order_type="TAKE_PROFIT_MARKET",
                trigger_price=tp_price,
                close_position=True,
                position_side=pos_side,
            )

        # --- stop loss (via Algo Order API) ---
        if sl_price is not None:
            result["sl_order"] = self.place_algo_order(
                symbol=req.symbol,
                side=close_side,
                order_type="STOP_MARKET",
                trigger_price=sl_price,
                close_position=True,
                position_side=pos_side,
            )

        return result

    # ---- cancel / query ----
    def cancel_order(self, symbol: str, order_id: int) -> dict:
        """Cancel a regular order."""
        return self.client.cancel_order(symbol=symbol.upper(), orderId=order_id)

    def cancel_algo_order(self, symbol: str, algo_id: int) -> dict:
        """Cancel an algo (conditional) order."""
        return self.client.sign_request(
            "DELETE", "/fapi/v1/algoOrder",
            {"symbol": symbol.upper(), "algoId": algo_id},
        )

    def get_open_orders(self, symbol: Optional[str] = None) -> list:
        """List open regular orders."""
        params = {}
        if symbol:
            params["symbol"] = symbol.upper()
        return self.client.get_orders(**params)

    def get_open_algo_orders(self, symbol: Optional[str] = None) -> list:
        """List open algo (conditional) orders – includes TP/SL orders."""
        params = {}
        if symbol:
            params["symbol"] = symbol.upper()
        return self.client.sign_request("GET", "/fapi/v1/algoOrder/openOrders", params)

    def get_funding_rate(self, symbol: str) -> dict:
        """获取指定交易对的当前资金费率。

        Reads from WebSocket markPrice cache (updated every 1 s) when
        available; falls back to REST premiumIndex.
        """
        # --- try WebSocket cache first ---
        if self._ws_manager:
            cached = self._ws_manager.get_cached_mark_price(symbol)
            if cached:
                logger.debug(
                    f"[Futures] get_funding_rate({symbol}) → WebSocket cache"
                )
                return {
                    "symbol": cached.get("symbol", symbol.upper()),
                    "funding_rate": cached.get("lastFundingRate", 0.0),
                    "mark_price": cached.get("markPrice", 0.0),
                    "index_price": cached.get("indexPrice", 0.0),
                    "next_funding_time": cached.get("nextFundingTime", 0),
                    "time": cached.get("time", 0),
                }

        # --- REST fallback ---
        data = self.client.mark_price(symbol=symbol.upper())
        return {
            "symbol": data.get("symbol", symbol.upper()),
            "funding_rate": float(data.get("lastFundingRate", 0.0)),
            "mark_price": float(data.get("markPrice", 0.0)),
            "index_price": float(data.get("indexPrice", 0.0)),
            "next_funding_time": data.get("nextFundingTime", 0),
            "time": data.get("time", 0),
        }


# ===========================================================================
# FastAPI application factory
# ===========================================================================

def create_app(
    symbols: List[str],
    db_path: str = "ohlcv.db",
    poll_interval: int = 60,
) -> FastAPI:
    """Build and return the FastAPI application instance.

    Parameters
    ----------
    symbols : list[str]
        Symbols to collect, e.g. ["BTCUSDT", "ETHUSDT"].
    db_path : str
        Path to the SQLite database file.
    poll_interval : int
        Seconds between data-collection polls.
    """
    
    db_dir = os.path.dirname(db_path)
    os.makedirs(db_dir, exist_ok=True)

    app = FastAPI(
        title="Binance OHLCV & Futures API",
        description=(
            "Real-time OHLCV data collection with account status "
            "and perpetual futures order management."
        ),
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ---- shared state ----
    db = OHLCVDatabase(db_path)
    collector = OHLCVCollector(symbols, db, poll_interval)
    futures_client: Optional[BinanceFuturesClient] = None

    try:
        futures_client = BinanceFuturesClient()
    except Exception as e:
        logger.warning(f"[App] Futures client not initialised: {e}")

    # ---- lifecycle ----
    @app.on_event("startup")
    async def _startup():
        collector.start()
        if futures_client:
            try:
                futures_client.start_websocket(symbols)
                logger.info(
                    "[App] Futures WebSocket streams started "
                    "(User Data + markPrice)"
                )
            except Exception as e:
                logger.warning(
                    f"[App] Futures WebSocket failed to start: {e} "
                    f"(will use REST fallback)"
                )
        logger.info("[App] Background OHLCV collector started")

    @app.on_event("shutdown")
    async def _shutdown():
        collector.stop()
        if futures_client:
            futures_client.stop_websocket()
        logger.info("[App] All background services stopped")

    # =======================================================================
    # OHLCV endpoints
    # =======================================================================

    @app.get("/api/ohlcv/{symbol}", response_model=OHLCVResponse, tags=["OHLCV"])
    async def get_ohlcv(
        symbol: str,
        window: int = Query(60, ge=1, le=43200, description="Past N minutes of data to return"),
    ):
        """Return the most recent OHLCV bars within the requested window (minutes)."""
        rows = db.query_latest(symbol.upper(), window_minutes=window)
        return OHLCVResponse(
            symbol=symbol.upper(),
            interval="1m",
            count=len(rows),
            data=[OHLCVRecord(**r) for r in rows],
        )

    @app.get("/api/ohlcv/{symbol}/range", response_model=OHLCVResponse, tags=["OHLCV"])
    async def get_ohlcv_range(
        symbol: str,
        start: str = Query(..., description="Start datetime, e.g. 2025-01-01 00:00:00"),
        end: str = Query(..., description="End datetime, e.g. 2025-01-02 00:00:00"),
    ):
        """Return OHLCV bars in a specified time range."""
        rows = db.query_range(symbol.upper(), start, end)
        return OHLCVResponse(
            symbol=symbol.upper(),
            interval="1m",
            count=len(rows),
            data=[OHLCVRecord(**r) for r in rows],
        )

    @app.get("/api/symbols", tags=["OHLCV"])
    async def list_symbols():
        """Return the list of symbols being collected."""
        return {"symbols": collector.symbols}

    @app.get("/api/collector/status", tags=["OHLCV"])
    async def collector_status():
        """Return collector thread status."""
        alive = collector._thread is not None and collector._thread.is_alive()
        latest: dict = {}
        for sym in collector.symbols:
            latest[sym] = db.get_latest_timestamp(sym)
        return {
            "running": alive,
            "symbols": collector.symbols,
            "poll_interval_seconds": collector.poll_interval,
            "latest_timestamps": latest,
        }

    @app.get("/api/ws/status", tags=["System"])
    async def ws_status():
        """Return status of all WebSocket streams (OHLCV + Futures)."""
        result: dict = {"ohlcv_ws": {}, "futures_ws": {}}

        # OHLCV collector
        ohlcv_alive = collector._thread is not None and collector._thread.is_alive()
        result["ohlcv_ws"] = {
            "running": ohlcv_alive,
            "mode": "WebSocket" if _ws_module else "REST polling",
            "symbols": collector.symbols,
        }

        # Futures WebSocket
        if futures_client and futures_client._ws_manager:
            mgr = futures_client._ws_manager
            user_alive = (
                mgr._user_ws_thread is not None
                and mgr._user_ws_thread.is_alive()
            )
            market_alive = (
                mgr._market_ws_thread is not None
                and mgr._market_ws_thread.is_alive()
            )
            result["futures_ws"] = {
                "user_data_stream": user_alive,
                "market_data_stream": market_alive,
                "listen_key_active": mgr._listen_key is not None,
                "cache_ready": mgr._cache_ready,
                "cached_symbols": list(mgr._mark_prices.keys()),
                "cached_positions": len([
                    1 for p in mgr._positions.values()
                    if float(p.get("positionAmt", 0)) != 0
                ]),
                "cached_balances": len(mgr._balances),
            }
        else:
            result["futures_ws"] = {
                "user_data_stream": False,
                "market_data_stream": False,
                "note": "Futures client not available or WS not started",
            }

        return result

    # =======================================================================
    # Account / Position endpoints
    # =======================================================================

    def _require_futures():
        if futures_client is None:
            raise HTTPException(
                status_code=503,
                detail="Futures client not available. Check BINANCE_API_KEY / BINANCE_API_SECRET.",
            )
        return futures_client

    @app.get("/api/account", tags=["Account"])
    async def get_account():
        """Return full USDT-M futures account information (balances, positions, etc.)."""
        fc = _require_futures()
        try:
            info = fc.get_account_info()
            return info
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Binance API error: {e}")

    @app.get("/api/account/balance", tags=["Account"])
    async def get_balance():
        """Return futures account asset balances."""
        fc = _require_futures()
        try:
            return fc.get_balance()
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Binance API error: {e}")

    @app.get("/api/account/positions", tags=["Account"])
    async def get_positions():
        """Return currently open perpetual-futures positions (non-zero amount only)."""
        fc = _require_futures()
        try:
            return fc.get_positions()
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Binance API error: {e}")

    # =======================================================================
    # Leverage & Margin endpoints
    # =======================================================================

    @app.get("/api/leverage/{symbol}", tags=["Leverage"])
    async def get_leverage(symbol: str):
        """Return current leverage and margin type for a symbol."""
        fc = _require_futures()
        try:
            return fc.get_leverage(symbol)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Binance API error: {e}")

    @app.put("/api/leverage/{symbol}", tags=["Leverage"])
    async def set_leverage(
        symbol: str,
        leverage: int = Query(..., ge=1, le=125, description="Leverage (1-125)"),
    ):
        """Set leverage for a symbol (e.g. 1x, 5x, 10x, 20x …)."""
        fc = _require_futures()
        try:
            return fc.set_leverage(symbol, leverage)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Binance API error: {e}")

    @app.put("/api/margin-type/{symbol}", tags=["Leverage"])
    async def set_margin_type(
        symbol: str,
        margin_type: str = Query(..., description="ISOLATED or CROSSED"),
    ):
        """Switch margin type for a symbol."""
        fc = _require_futures()
        try:
            return fc.set_margin_type(symbol, margin_type)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Binance API error: {e}")

    # =======================================================================
    # Order endpoints
    # =======================================================================

    @app.post("/api/order", response_model=FuturesOrderResponse, tags=["Order"])
    async def place_order(req: FuturesOrderRequest):
        """Place a new USDT-M perpetual futures order."""
        fc = _require_futures()
        try:
            raw = fc.place_order(req)
            return FuturesOrderResponse(
                order_id=raw.get("orderId", 0),
                symbol=raw.get("symbol", req.symbol),
                side=raw.get("side", req.side.value),
                type=raw.get("type", req.order_type.value),
                status=raw.get("status", "UNKNOWN"),
                price=str(raw.get("price", "")),
                quantity=str(raw.get("origQty", "")),
                raw=raw,
            )
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Binance API error: {e}")

    @app.post("/api/order/tpsl", tags=["Order"])
    async def place_order_with_tpsl(
        req: FuturesOrderWithTPSLRequest,
        strategy_name: str = Query("", description="策略名称（自动记录到 trade_log）"),
        signal: str = Query("", description="策略信号: BUY / SELL / CLOSE / HOLD"),
        atr: Optional[float] = Query(None, description="下单时 ATR（可选）"),
        position_before: Optional[float] = Query(None, description="下单前仓位数量（可选）"),
        note: str = Query("", description="备注（可选）"),
    ):
        """Place a main order with optional Take-Profit and Stop-Loss.

        This is a unified endpoint for both opening and closing positions:

        **Open position** (reduce_only=False/None, default):
        1. Cancel existing TP/SL algo orders on BOTH sides (handles reversal)
        2. Place the main entry order (MARKET / LIMIT)
        3. Place TAKE_PROFIT_MARKET order (if take_profit is set)
        4. Place STOP_MARKET order (if stop_loss is set)
        TP/SL orders use closePosition=true so they close the entire position.

        **Close position** (reduce_only=True):
        1. Cancel existing TP/SL algo orders on the same side
        2. Place the main reduce-only order
        3. TP/SL fields are ignored

        **自动交易记录**: 每笔成功的订单都会自动写入 trade_log 表。
        可通过 query 参数补充 strategy_name / signal / atr / note 等元信息。
        """
        fc = _require_futures()
        try:
            # ── 获取下单前仓位（如果调用方没传） ──────────────
            pos_before = position_before
            if pos_before is None:
                try:
                    positions = fc.get_positions()
                    for p in positions:
                        if p.get("symbol", "").upper() == req.symbol.upper():
                            pos_before = float(p.get("positionAmt", 0))
                            break
                    if pos_before is None:
                        pos_before = 0.0
                except Exception:
                    pos_before = 0.0

            result = fc.place_order_with_tpsl(req)

            # ── 自动写入 trade_log ────────────────────────
            try:
                main_order = result.get("main_order", {}) or {}
                fill_price = float(main_order.get("avgPrice", 0))
                if fill_price == 0:
                    fill_price = float(main_order.get("price", 0))
                order_id = main_order.get("orderId")
                order_status = main_order.get("status", "")

                # 计算名义价值
                notional = fill_price * req.quantity if fill_price else 0.0

                # 预估下单后仓位
                is_reduce = req.reduce_only is True
                if is_reduce:
                    # 平仓 → 仓位减少
                    if req.side == OrderSide.BUY:
                        pos_after = pos_before + req.quantity
                    else:
                        pos_after = pos_before - req.quantity
                else:
                    # 开仓/反转
                    if req.side == OrderSide.BUY:
                        pos_after = pos_before + req.quantity
                    else:
                        pos_after = pos_before - req.quantity

                # 获取杠杆
                lev = 1
                try:
                    lev_info = fc.get_leverage(req.symbol)
                    lev = int(lev_info.get("leverage", 1))
                except Exception:
                    pass

                # 信号：如果没有手动传，尝试推断
                auto_signal = signal
                if not auto_signal:
                    if is_reduce:
                        auto_signal = "CLOSE"
                    else:
                        auto_signal = req.side.value

                trade_record = {
                    "timestamp": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                    "symbol": req.symbol.upper(),
                    "side": req.side.value,
                    "signal": auto_signal,
                    "order_type": req.order_type.value,
                    "quantity": req.quantity,
                    "price": fill_price,
                    "leverage": lev,
                    "notional": round(notional, 4),
                    "take_profit": result.get("tp_trigger_price"),
                    "stop_loss": result.get("sl_trigger_price"),
                    "position_before": pos_before,
                    "position_after": round(pos_after, 8),
                    "entry_price": result.get("entry_price"),
                    "strategy_name": strategy_name,
                    "atr": atr,
                    "mode": "trailing_stop" if (req.take_profit is None and req.stop_loss is not None) else "fixed_tpsl",
                    "order_id": order_id,
                    "status": order_status,
                    "note": note,
                }
                # 平仓时尝试计算盈亏
                if is_reduce and fill_price and pos_before != 0:
                    # 查找最近一条同 symbol 的开仓记录获取入场价
                    recent = db.query_trades(symbol=req.symbol.upper(), limit=1, signal="BUY" if pos_before > 0 else "SELL")
                    if recent and recent[0].get("entry_price"):
                        entry_p = recent[0]["entry_price"]
                        trade_record["entry_price"] = entry_p
                        trade_record["exit_price"] = fill_price
                        if pos_before > 0:
                            pnl = (fill_price - entry_p) * req.quantity
                        else:
                            pnl = (entry_p - fill_price) * req.quantity
                        trade_record["realized_pnl"] = round(pnl, 4)
                        if entry_p != 0:
                            trade_record["pnl_pct"] = round(pnl / (entry_p * req.quantity) * 100 * lev, 4)

                # 预估手续费 (taker: 0.04%)
                trade_record["fee"] = round(notional * 0.0004, 4)

                trade_id = db.insert_trade(trade_record)
                result["trade_log_id"] = trade_id
            except Exception as ex:
                logger.warning(f"[TradeLog] 写入交易记录失败: {ex}")
                result["trade_log_error"] = str(ex)

            return result
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Binance API error: {e}")

    @app.delete("/api/order", tags=["Order"])
    async def cancel_order(
        symbol: str = Query(..., description="Trading pair, e.g. BTCUSDT"),
        order_id: int = Query(..., description="Regular order ID to cancel"),
    ):
        """Cancel a regular futures order."""
        fc = _require_futures()
        try:
            return fc.cancel_order(symbol, order_id)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Binance API error: {e}")

    @app.delete("/api/order/algo", tags=["Order"])
    async def cancel_algo_order(
        symbol: str = Query(..., description="Trading pair, e.g. BTCUSDT"),
        algo_id: int = Query(..., description="Algo order ID to cancel (algoId)"),
    ):
        """Cancel an algo (conditional) order – TP/SL orders."""
        fc = _require_futures()
        try:
            return fc.cancel_algo_order(symbol, algo_id)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Binance API error: {e}")

    @app.get("/api/orders/open", tags=["Order"])
    async def get_open_orders(
        symbol: Optional[str] = Query(None, description="Filter by symbol"),
    ):
        """List open regular futures orders."""
        fc = _require_futures()
        try:
            return fc.get_open_orders(symbol)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Binance API error: {e}")

    @app.get("/api/orders/algo/open", tags=["Order"])
    async def get_open_algo_orders(
        symbol: Optional[str] = Query(None, description="Filter by symbol"),
    ):
        """List open algo (conditional) orders – includes TP/SL orders."""
        fc = _require_futures()
        try:
            return fc.get_open_algo_orders(symbol)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Binance API error: {e}")

    # =======================================================================
    # 交易记录 (Trade Log) 端点
    # =======================================================================

    @app.get("/api/trades", response_model=List[TradeRecord], tags=["TradeLog"])
    async def get_trades(
        symbol: Optional[str] = Query(None, description="按交易对过滤"),
        limit: int = Query(100, ge=1, le=1000, description="返回记录数量"),
        offset: int = Query(0, ge=0, description="分页偏移"),
        start: Optional[str] = Query(None, description="起始时间 (UTC), 如 2025-01-01 00:00:00"),
        end: Optional[str] = Query(None, description="结束时间 (UTC)"),
        strategy_name: Optional[str] = Query(None, description="按策略名称过滤"),
        signal: Optional[str] = Query(None, description="按信号过滤: BUY / SELL / CLOSE"),
    ):
        """查询交易记录列表，支持分页和多维过滤。"""
        rows = db.query_trades(
            symbol=symbol.upper() if symbol else None,
            limit=limit,
            offset=offset,
            start=start,
            end=end,
            strategy_name=strategy_name,
            signal=signal,
        )
        return rows

    @app.get("/api/trades/count", tags=["TradeLog"])
    async def get_trades_count(
        symbol: Optional[str] = Query(None, description="按交易对过滤"),
        start: Optional[str] = Query(None, description="起始时间 (UTC)"),
        end: Optional[str] = Query(None, description="结束时间 (UTC)"),
        strategy_name: Optional[str] = Query(None, description="按策略名称过滤"),
    ):
        """返回满足条件的交易记录总数。"""
        count = db.count_trades(
            symbol=symbol.upper() if symbol else None,
            start=start,
            end=end,
            strategy_name=strategy_name,
        )
        return {"count": count}

    @app.get("/api/trades/stats", response_model=TradeStatsResponse, tags=["TradeLog"])
    async def get_trade_stats(
        symbol: Optional[str] = Query(None, description="按交易对过滤"),
        start: Optional[str] = Query(None, description="起始时间 (UTC)"),
        end: Optional[str] = Query(None, description="结束时间 (UTC)"),
        strategy_name: Optional[str] = Query(None, description="按策略名称过滤"),
    ):
        """获取交易统计汇总：胜率、总盈亏、最大单笔盈亏等。"""
        stats = db.get_trade_stats(
            symbol=symbol.upper() if symbol else None,
            start=start,
            end=end,
            strategy_name=strategy_name,
        )
        return stats

    @app.post("/api/trades", tags=["TradeLog"])
    async def log_trade(req: TradeLogRequest):
        """手动记录一条交易（供外部策略调用方使用）。

        适用场景：
        - 策略通过其他方式下单，需要补录交易记录
        - 记录 TP/SL 触发的平仓结果
        - 回测结果导入
        """
        record = {
            "timestamp": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            **req.model_dump(exclude_none=True),
        }
        # 预估手续费（如果未提供）
        if req.fee == 0 and req.price and req.quantity:
            record["fee"] = round(req.price * req.quantity * 0.0004, 4)
        # 自动计算名义价值
        if not req.model_dump().get("notional") and req.price and req.quantity:
            record["notional"] = round(req.price * req.quantity, 4)
        trade_id = db.insert_trade(record)
        return {"trade_log_id": trade_id, "message": "交易记录已保存"}

    @app.get("/api/trades/{trade_id}", tags=["TradeLog"])
    async def get_trade_by_id(trade_id: int):
        """按 ID 查询单条交易记录。"""
        with db._connect() as conn:
            cur = conn.execute(
                f"SELECT id, {', '.join(db._TRADE_COLS)} FROM trade_log WHERE id = ?",
                (trade_id,),
            )
            cols = [d[0] for d in cur.description]
            row = cur.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail=f"交易记录 {trade_id} 不存在")
            return dict(zip(cols, row))

    @app.put("/api/trades/{trade_id}", tags=["TradeLog"])
    async def update_trade(trade_id: int, updates: dict):
        """更新交易记录的部分字段（如补填 realized_pnl / exit_price）。

        适用场景：
        - TP/SL 触发后回填 exit_price、realized_pnl、pnl_pct
        - 更新备注信息
        """
        allowed_cols = set(db._TRADE_COLS)
        set_parts = []
        params = []
        for k, v in updates.items():
            if k in allowed_cols:
                set_parts.append(f"{k} = ?")
                params.append(v)
        if not set_parts:
            raise HTTPException(status_code=400, detail="没有可更新的字段")
        params.append(trade_id)
        with db._connect() as conn:
            affected = conn.execute(
                f"UPDATE trade_log SET {', '.join(set_parts)} WHERE id = ?",
                params,
            ).rowcount
            conn.commit()
        if affected == 0:
            raise HTTPException(status_code=404, detail=f"交易记录 {trade_id} 不存在")
        return {"message": f"交易记录 {trade_id} 已更新", "updated_fields": list(updates.keys())}

    # =======================================================================
    # Funding Rate
    # =======================================================================

    @app.get("/api/funding_rate/{symbol}", tags=["Market"])
    async def get_funding_rate(symbol: str):
        """获取指定交易对的当前资金费率。"""
        fc = _require_futures()
        try:
            return fc.get_funding_rate(symbol)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"获取资金费率失败: {e}")

    # =======================================================================
    # Strategy Decisions
    # =======================================================================

    @app.post("/api/decisions", tags=["StrategyDecisions"])
    async def log_decision(record: dict):
        """记录一条策略决策（每个 tick 调用一次，包含 HOLD）。"""
        if "timestamp" not in record:
            record["timestamp"] = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        try:
            row_id = db.insert_decision(record)
            # 定期清理旧记录，避免数据库无限增长
            if row_id and row_id % 500 == 0:
                db.cleanup_old_decisions(keep_count=5000)
            return {"id": row_id}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/decisions", tags=["StrategyDecisions"])
    async def get_decisions(
        symbol: Optional[str] = Query(None, description="按交易对过滤"),
        limit: int = Query(50, ge=1, le=500, description="返回记录数量"),
        offset: int = Query(0, ge=0, description="分页偏移"),
    ):
        """查询策略决策记录列表。"""
        return db.query_decisions(
            symbol=symbol.upper() if symbol else None,
            limit=limit,
            offset=offset,
        )

    # =======================================================================
    # Dashboard (聚合)
    # =======================================================================

    @app.get("/api/dashboard/performance", tags=["Dashboard"])
    async def dashboard_performance(
        symbol: Optional[str] = Query(None, description="交易对 (如 BTCUSDT)"),
        window: int = Query(60, ge=1, le=43200, description="最近 N 分钟的数据窗口"),
    ):
        """返回 dashboard 所需的聚合数据: equity_curve + signals + ohlcv.

        - **equity_curve**: 从 strategy_decisions 提取权益曲线及累计收益率
        - **signals**: 合并 strategy_decisions 与 trade_log，以 trade_log 为准
        - **ohlcv**: 最近 window 分钟的 K 线数据
        """
        return db.get_dashboard_performance(
            symbol=symbol.upper() if symbol else None,
            window_minutes=window,
        )

    # =======================================================================
    # Health
    # =======================================================================

    @app.get("/health", tags=["System"])
    async def health():
        return {"status": "ok", "time": datetime.now(tz=timezone.utc).isoformat()}

    return app


# ===========================================================================
# CLI entry-point
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description="Binance OHLCV & Futures API Service")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["BTCUSDT"],
        help="Symbols to collect OHLCV data for (default: BTCUSDT)",
    )
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind")
    parser.add_argument("--db", type=str, default=os.path.join(ROOT, "workdir", "binance", "ohlcv.db"), help="SQLite database path")
    parser.add_argument("--log-path", type=str, default=os.path.join(ROOT, "workdir", "binance", "binance.log"), help="Log file path")
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=60,
        help="Seconds between OHLCV collection polls (default: 60)",
    )
    args = parser.parse_args()
    
    logger.initialize(config=args)

    app = create_app(
        symbols=args.symbols,
        db_path=args.db,
        poll_interval=args.poll_interval,
    )

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
