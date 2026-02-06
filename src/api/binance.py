"""
Binance API Service

A FastAPI-based service that:
1. Runs a background thread to continuously fetch 1-minute OHLCV data from Binance
   and store it in a local SQLite database.
2. Provides REST endpoints to query historical OHLCV data with a configurable window.
3. Provides endpoints to view USDT-M perpetual futures account status (positions, balance).
4. Provides endpoints to place USDT-M perpetual futures orders.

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

    # ---------- Swagger docs ----------
    # Open in browser: http://localhost:8000/docs
"""

import os
import sqlite3
import threading
import argparse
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
    """
    symbol: str = Field(..., description="Trading pair, e.g. BTCUSDT")
    side: OrderSide = Field(..., description="BUY or SELL")
    order_type: OrderType = Field(OrderType.MARKET, alias="type", description="Main order type")
    quantity: float = Field(..., description="Order quantity (base asset)")
    price: Optional[float] = Field(None, description="Limit price (for LIMIT main order)")
    time_in_force: Optional[str] = Field(None, description="GTC, IOC, FOK (for LIMIT main order)")
    position_side: PositionSide = Field(PositionSide.BOTH, description="Position side for hedge mode")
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


# ===========================================================================
# Background data collector
# ===========================================================================

class OHLCVCollector:
    """Background thread that polls Binance REST API every ~60 s for 1m klines
    and writes them into the local SQLite database."""

    def __init__(self, symbols: List[str], db: OHLCVDatabase, poll_interval: int = 60):
        self.symbols = [s.upper() for s in symbols]
        self.db = db
        self.poll_interval = poll_interval
        self.client = Spot()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ---- internal helpers ----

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
        """Fetch the last *limit* closed 1-minute klines from Binance."""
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
                # Safety: avoid infinite loop
                break
            current_start = last_open_ms + 60_000  # next minute

            if len(raw) < 1000:
                # Less than a full page ⇒ we've reached the end
                break

        return all_bars

    # ---- gap detection & back-fill ----

    def _backfill(self, symbol: str):
        """Detect data gaps and fetch missing bars from Binance.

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

    # ---- polling ----

    def _poll_once(self):
        for symbol in self.symbols:
            bars = self._fetch_recent_klines(symbol, limit=5)
            if bars:
                self.db.upsert_bars(symbol, bars)
                logger.info(
                    f"[Collector] {symbol}: upserted {len(bars)} bars, latest={bars[-1]['timestamp']}"
                )

    def _run(self):
        logger.info(f"[Collector] Started – symbols={self.symbols}, interval={self.poll_interval}s")

        # Back-fill any gaps (handles first-run AND restart-after-downtime)
        for symbol in self.symbols:
            try:
                self._backfill(symbol)
            except Exception as e:
                logger.error(f"[Collector] {symbol}: back-fill failed: {e}")

        while not self._stop_event.is_set():
            self._poll_once()
            self._stop_event.wait(timeout=self.poll_interval)

        logger.info("[Collector] Stopped")

    # ---- public ----
    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="ohlcv-collector")
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=10)


# ===========================================================================
# Futures client wrapper
# ===========================================================================

class BinanceFuturesClient:
    """Thin wrapper around binance-connector UMFutures client."""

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

    # ---- account info ----
    def get_account_info(self) -> dict:
        """Return full futures account information."""
        return self.client.account()

    def get_balance(self) -> list:
        """Return futures account balances."""
        return self.client.balance()

    def get_positions(self) -> list:
        """Return active positions with full real-time data.

        Uses the positionRisk endpoint which returns entryPrice, markPrice,
        liquidationPrice, leverage, etc.  The account() endpoint (v3) does
        NOT include these fields in its positions array.
        """
        try:
            positions = self.client.get_position_risk()
            active = [
                p for p in positions
                if float(p.get("positionAmt", 0)) != 0
            ]
            return active
        except Exception as e:
            # Fallback: try account endpoint
            logger.warning(f"[Futures] get_position_risk failed ({e}), falling back to account()")
            account = self.client.account()
            positions = account.get("positions", [])
            active = [
                p for p in positions
                if float(p.get("positionAmt", 0)) != 0
            ]
            return active

    # ---- leverage & margin ----
    def get_leverage(self, symbol: str) -> dict:
        """Return current leverage and margin type for a symbol."""
        try:
            positions = self.client.get_position_risk(symbol=symbol.upper())
            for p in positions:
                if p["symbol"] == symbol.upper():
                    return {
                        "symbol": symbol.upper(),
                        "leverage": int(p.get("leverage", 1)),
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

        Automatically cancels any existing TP/SL algo orders in the same
        closing direction before placing new ones.

        Returns a dict with keys:
          - main_order, tp_order, sl_order
          - cancelled_old_orders (list of old TP/SL that were cancelled)
          - entry_price, tp_trigger_price, sl_trigger_price  (for reference)
        """
        # --- cancel existing TP/SL in the closing direction ---
        close_side = "SELL" if req.side == OrderSide.BUY else "BUY"
        cancelled = self._cancel_existing_tpsl(req.symbol, close_side)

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

        main_order = self.client.new_order(**main_params)

        # Determine entry price from fill
        entry_price = float(main_order.get("avgPrice", 0))
        if entry_price == 0:
            # Fallback: use the limit price or last market price
            entry_price = req.price or float(
                self.client.mark_price(symbol=req.symbol.upper()).get("markPrice", 0)
            )

        # Resolve TP / SL to absolute trigger prices
        tp_price, sl_price = self._resolve_tp_sl_prices(req, entry_price)
        pos_side = req.position_side.value if req.position_side else "BOTH"

        result: dict = {
            "main_order": main_order,
            "tp_order": None,
            "sl_order": None,
            "cancelled_old_orders": cancelled,
            "entry_price": entry_price,
            "tp_trigger_price": tp_price,
            "sl_trigger_price": sl_price,
            "tp_sl_mode": req.tp_sl_mode.value,
        }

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
        logger.info("[App] Background OHLCV collector started")

    @app.on_event("shutdown")
    async def _shutdown():
        collector.stop()
        logger.info("[App] Background OHLCV collector stopped")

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
    async def place_order_with_tpsl(req: FuturesOrderWithTPSLRequest):
        """Place a main order with optional Take-Profit and Stop-Loss.

        This is a convenience endpoint: it places up to 3 orders in one call:
        1. The main entry order (MARKET / LIMIT)
        2. A TAKE_PROFIT_MARKET order (if take_profit_price is set)
        3. A STOP_MARKET order (if stop_loss_price is set)

        TP/SL orders use closePosition=true so they close the entire position.
        """
        fc = _require_futures()
        try:
            result = fc.place_order_with_tpsl(req)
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
