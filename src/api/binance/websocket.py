"""
Binance API - WebSocket layer

- OHLCVCollector: real-time 1m kline streaming (Spot WebSocket) + REST fallback
- FuturesWebSocketManager: User Data Stream + markPrice stream for Futures
"""

import json
import threading
from datetime import datetime, timezone, timedelta
from typing import List, Optional

from src.api.binance.database import OHLCVDatabase
from src.logger import logger

try:
    from binance.spot import Spot
except ImportError:
    raise ImportError("binance-connector not installed. Install with: pip install binance-connector")

try:
    import websocket as _ws_module
except ImportError:
    _ws_module = None  # WebSocket unavailable → fall back to REST polling


# ===========================================================================
# OHLCV Collector (Spot kline WebSocket + REST backfill)
# ===========================================================================

class OHLCVCollector:
    """Background collector that uses Binance WebSocket streams for real-time
    1-minute kline data, with automatic reconnection and gap detection.

    - On startup, back-fills any data gaps via the REST API (handles first-run
      and restart-after-downtime scenarios).
    - Also back-fills historical funding rates (Binance Futures, every 8 h).
    - Subscribes to combined WebSocket kline streams for all configured symbols.
    - Also subscribes to ``<symbol>@markPrice`` Futures stream to receive
      real-time funding rates and upsert them into the shared DB.
    - On each kline close event (``k.x == true``), immediately upserts the bar
      into the local SQLite database — no polling delay.
    - Automatic reconnection with exponential back-off (5 s → 5 min cap).
    - Periodic health-check thread detects and fills gaps caused by transient
      network issues.
    - Falls back to REST polling if the ``websocket-client`` library is missing.
    """

    # Supported kline intervals → milliseconds
    _INTERVAL_MS: dict = {
        "1m":  60_000,
        "3m":  180_000,
        "5m":  300_000,
        "15m": 900_000,
        "30m": 1_800_000,
        "1h":  3_600_000,
        "2h":  7_200_000,
        "4h":  14_400_000,
        "6h":  21_600_000,
        "8h":  28_800_000,
        "12h": 43_200_000,
        "1d":  86_400_000,
    }

    def __init__(
        self,
        symbols: List[str],
        db: OHLCVDatabase,
        poll_interval: int = 60,
        collect_funding_rates: bool = True,
        interval: str = "1m",
    ):
        self.symbols = [s.upper() for s in symbols]
        self.db = db
        self.poll_interval = poll_interval  # REST polling fallback cadence (seconds)
        self.collect_funding_rates = collect_funding_rates
        self.interval = interval  # kline interval, e.g. "1m", "15m", "1h"
        self._interval_ms = self._INTERVAL_MS.get(interval, 60_000)
        self._interval_minutes = self._interval_ms / 60_000  # float, e.g. 15.0
        self.client = Spot()  # REST client for backfill & health-check
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._health_thread: Optional[threading.Thread] = None
        self._funding_ws_thread: Optional[threading.Thread] = None
        self._ws: Optional[object] = None  # WebSocketApp instance
        self._funding_ws: Optional[object] = None
        self._reconnect_delay = 5        # current back-off (seconds)
        self._reconnect_delay_init = 5
        self._reconnect_delay_max = 300  # 5 minutes cap
        self._health_check_interval = 300  # 5 minutes

    @staticmethod
    def _parse_klines(raw: list) -> List[dict]:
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
        try:
            raw = self.client.klines(symbol=symbol, interval=self.interval, limit=limit)
        except Exception as e:
            logger.error(f"[Collector] Failed to fetch klines for {symbol}: {e}")
            return []
        return self._parse_klines(raw)

    def _fetch_klines_range(
        self, symbol: str, start_ms: int, end_ms: int
    ) -> List[dict]:
        all_bars: List[dict] = []
        current_start = start_ms
        while current_start < end_ms:
            try:
                raw = self.client.klines(
                    symbol=symbol,
                    interval=self.interval,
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
            last_open_ms = raw[-1][0]
            if last_open_ms <= current_start:
                break
            current_start = last_open_ms + self._interval_ms
            if len(raw) < 1000:
                break
        return all_bars

    def _backfill(self, symbol: str):
        latest_ts = self.db.get_latest_timestamp(symbol)
        now_utc = datetime.now(tz=timezone.utc)
        if latest_ts is None:
            bars = self._fetch_recent_klines(symbol, limit=1000)
            if bars:
                self.db.upsert_bars(symbol, bars)
                logger.info(f"[Collector] {symbol}: first-run seed {len(bars)} bars")
            return
        db_latest = datetime.strptime(latest_ts, "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=timezone.utc
        )
        gap_minutes = (now_utc - db_latest).total_seconds() / 60.0
        # Skip when the gap is smaller than two bar-intervals (already up-to-date)
        if gap_minutes <= self._interval_minutes * 2:
            logger.info(f"[Collector] {symbol}: no gap (latest={latest_ts})")
            return
        # Start from the bar immediately after the last known bar
        start_ms = int((db_latest.timestamp() * 1000) + self._interval_ms)
        end_ms = int(now_utc.timestamp() * 1000)
        logger.info(
            f"[Collector] {symbol}: detected gap of ~{int(gap_minutes)} min "
            f"({int(gap_minutes / self._interval_minutes)} bars), "
            f"back-filling {latest_ts} → {now_utc.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        bars = self._fetch_klines_range(symbol, start_ms, end_ms)
        if bars:
            self.db.upsert_bars(symbol, bars)
            logger.info(f"[Collector] {symbol}: back-filled {len(bars)} bars")
        else:
            logger.info(f"[Collector] {symbol}: no new bars to back-fill")

    def _poll_once(self):
        for symbol in self.symbols:
            bars = self._fetch_recent_klines(symbol, limit=5)
            if bars:
                self.db.upsert_bars(symbol, bars)
                logger.info(
                    f"[Collector] {symbol}: upserted {len(bars)} bars, "
                    f"latest={bars[-1]['timestamp']}"
                )

    def _on_ws_message(self, ws, message: str):
        try:
            data = json.loads(message)
            if "data" in data:
                data = data["data"]
            if data.get("e") != "kline":
                return
            kline = data["k"]
            if not kline.get("x"):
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
        self._reconnect_delay = self._reconnect_delay_init
        threading.Thread(
            target=self._mini_backfill, daemon=True, name="ws-mini-backfill"
        ).start()

    def _mini_backfill(self):
        for symbol in self.symbols:
            try:
                bars = self._fetch_recent_klines(symbol, limit=5)
                if bars:
                    self.db.upsert_bars(symbol, bars)
                    logger.info(f"[WS] {symbol}: mini-backfill {len(bars)} bars")
            except Exception as e:
                logger.error(f"[WS] Mini-backfill failed for {symbol}: {e}")

    # ------------------------------------------------------------------
    # Funding rate helpers
    # ------------------------------------------------------------------

    def _backfill_funding_rates(self, symbol: str):
        """Back-fill missing funding rates from Binance Futures REST API."""
        latest_ts = self.db.get_latest_funding_time(symbol)
        now_utc = datetime.now(tz=timezone.utc)

        if latest_ts is None:
            # First run: fetch ~3 months of history (≈270 records)
            start = now_utc - timedelta(days=90)
        else:
            db_latest = datetime.strptime(latest_ts, "%Y-%m-%d %H:%M:%S").replace(
                tzinfo=timezone.utc
            )
            gap_hours = (now_utc - db_latest).total_seconds() / 3600.0
            if gap_hours < 8:
                logger.info(
                    f"[Collector] {symbol}: funding rates up-to-date "
                    f"(latest={latest_ts})"
                )
                return
            start = db_latest + timedelta(hours=8)

        try:
            n = self.db.download_funding_rates(symbol, start=start, end=now_utc)
            logger.info(f"[Collector] {symbol}: back-filled {n} funding rate records")
        except Exception as e:
            logger.error(
                f"[Collector] {symbol}: funding rate back-fill failed: {e}"
            )

    def _on_funding_ws_message(self, ws, message: str):
        """Handle markPrice stream messages — extract & persist funding rate."""
        try:
            data = json.loads(message)
            if "data" in data:
                data = data["data"]
            if data.get("e") != "markPriceUpdate":
                return

            sym = data.get("s", "").upper()
            funding_rate = data.get("r")
            next_funding_time_ms = data.get("T", 0)
            mark_price = float(data.get("p", 0))

            # Only persist when a funding settlement is imminent (T is provided
            # and non-zero), i.e. this is a real settlement-time update.
            if funding_rate is None or next_funding_time_ms == 0:
                return

            ft_str = datetime.fromtimestamp(
                next_funding_time_ms / 1000, tz=timezone.utc
            ).strftime("%Y-%m-%d %H:%M:%S")
            self.db.upsert_funding_rates(
                sym,
                [{
                    "funding_time": ft_str,
                    "funding_rate": float(funding_rate),
                    "mark_price": mark_price,
                }],
            )
        except Exception as e:
            logger.error(f"[WS-Funding] Error processing message: {e}")

    def _on_funding_ws_open(self, ws):
        logger.info(
            f"[WS-Funding] markPrice stream connected "
            f"({len(self.symbols)} symbol(s))"
        )

    def _on_funding_ws_close(self, ws, *args, **kwargs):
        logger.warning("[WS-Funding] markPrice stream closed")

    def _on_funding_ws_error(self, ws, error):
        logger.error(f"[WS-Funding] Error: {error}")

    def _build_funding_ws_url(self) -> str:
        # Use 3s update interval to reduce noise; we only care about rate value.
        streams = "/".join(f"{s.lower()}@markPrice@3s" for s in self.symbols)
        return f"wss://fstream.binance.com/stream?streams={streams}"

    def _run_funding_websocket(self):
        """Persistent loop that streams markPrice (and funding rates) for all
        symbols from the Binance Futures WebSocket."""
        reconnect_delay = self._reconnect_delay_init
        while not self._stop_event.is_set():
            try:
                url = self._build_funding_ws_url()
                logger.info(f"[WS-Funding] Connecting to {url}")
                self._funding_ws = _ws_module.WebSocketApp(
                    url,
                    on_message=self._on_funding_ws_message,
                    on_error=self._on_funding_ws_error,
                    on_close=self._on_funding_ws_close,
                    on_open=self._on_funding_ws_open,
                )
                self._funding_ws.run_forever(ping_interval=30, ping_timeout=10)
                if self._stop_event.is_set():
                    break
                logger.warning(
                    f"[WS-Funding] Disconnected – reconnecting in "
                    f"{reconnect_delay}s …"
                )
                self._stop_event.wait(timeout=reconnect_delay)
                reconnect_delay = min(reconnect_delay * 2, self._reconnect_delay_max)
            except Exception as e:
                logger.error(f"[WS-Funding] Unexpected error: {e}")
                if self._stop_event.is_set():
                    break
                self._stop_event.wait(timeout=reconnect_delay)
                reconnect_delay = min(reconnect_delay * 2, self._reconnect_delay_max)

    def _build_ws_url(self) -> str:
        streams = "/".join(f"{s.lower()}@kline_{self.interval}" for s in self.symbols)
        return f"wss://stream.binance.com:9443/stream?streams={streams}"

    def _health_check_loop(self):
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
                    gap_bars = gap_minutes / self._interval_minutes
                    # Alert if gap exceeds 3 bar-intervals
                    if gap_bars > 3:
                        logger.warning(
                            f"[HealthCheck] {symbol}: {int(gap_bars)} bar gap "
                            f"({int(gap_minutes)} min) detected, backfilling"
                        )
                        limit = min(int(gap_bars) + 2, 1000)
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

    def _run_websocket(self):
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
        for symbol in self.symbols:
            try:
                self._backfill(symbol)
            except Exception as e:
                logger.error(f"[Collector] {symbol}: back-fill failed: {e}")

        if self.collect_funding_rates:
            for symbol in self.symbols:
                try:
                    self._backfill_funding_rates(symbol)
                except Exception as e:
                    logger.error(
                        f"[Collector] {symbol}: funding rate back-fill failed: {e}"
                    )

        self._health_thread = threading.Thread(
            target=self._health_check_loop, daemon=True, name="ohlcv-health-check"
        )
        self._health_thread.start()

        if _ws_module is not None and self.collect_funding_rates:
            self._funding_ws_thread = threading.Thread(
                target=self._run_funding_websocket,
                daemon=True,
                name="funding-rate-ws",
            )
            self._funding_ws_thread.start()

        if _ws_module is not None:
            self._run_websocket()
        else:
            self._run_polling()
        logger.info("[Collector] Stopped")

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
        for ws in (self._ws, self._funding_ws):
            if ws:
                try:
                    ws.close()
                except Exception:
                    pass
        if self._thread:
            self._thread.join(timeout=10)
        if self._funding_ws_thread:
            self._funding_ws_thread.join(timeout=5)


# ===========================================================================
# Futures WebSocket Manager (User Data Stream + markPrice)
# ===========================================================================

class FuturesWebSocketManager:
    """Manages WebSocket connections for Binance USDT-M Futures real-time data.

    Two independent streams:
      1. **User Data Stream** — account updates (positions, balances, order fills).
      2. **Market Data Stream** — ``<symbol>@markPrice@1s`` for real-time mark price.

    Thread-safe caches are populated on startup via REST and kept current via WS.
    """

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

    def __init__(
        self,
        client,
        symbols: List[str],
        db: Optional[OHLCVDatabase] = None,
    ):
        self._client = client
        self._symbols = [s.upper() for s in symbols]
        self._db = db  # if provided, funding rates are persisted to DB
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._positions: dict = {}
        self._balances: dict = {}
        self._mark_prices: dict = {}
        self._cache_ready = False
        self._listen_key: Optional[str] = None
        self._user_ws_thread: Optional[threading.Thread] = None
        self._market_ws_thread: Optional[threading.Thread] = None
        self._keepalive_thread: Optional[threading.Thread] = None
        self._user_ws = None
        self._market_ws = None
        self._reconnect_delay_init = 5
        self._reconnect_delay_max = 300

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
                if self._user_ws:
                    try:
                        self._user_ws.close()
                    except Exception:
                        pass

    def _keepalive_loop(self):
        while not self._stop_event.is_set():
            self._stop_event.wait(timeout=25 * 60)
            if self._stop_event.is_set():
                break
            self._renew_listen_key()

    def _load_initial_data(self):
        try:
            positions = self._client.get_position_risk()
            with self._lock:
                for p in positions:
                    sym = p.get("symbol", "")
                    if sym:
                        self._positions[sym] = p
            logger.info(f"[FuturesWS] Initial load: {len(positions)} position records")
        except Exception as e:
            logger.error(f"[FuturesWS] Failed to load initial positions: {e}")
        try:
            balances = self._client.balance()
            with self._lock:
                for b in balances:
                    asset = b.get("asset", "")
                    if asset:
                        self._balances[asset] = b
            logger.info(f"[FuturesWS] Initial load: {len(balances)} balance records")
        except Exception as e:
            logger.error(f"[FuturesWS] Failed to load initial balances: {e}")
        self._cache_ready = True

    def _on_user_message(self, ws, message: str):
        try:
            data = json.loads(message)
            event = data.get("e")
            if event == "ACCOUNT_UPDATE":
                acct = data.get("a", {})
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
                logger.warning("[FuturesWS] Listen key expired, will reconnect")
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

    def _on_market_message(self, ws, message: str):
        try:
            data = json.loads(message)
            if "data" in data:
                data = data["data"]
            if data.get("e") != "markPriceUpdate":
                return
            sym = data.get("s", "")
            mark_price = float(data.get("p", 0))
            funding_rate = data.get("r")
            next_funding_time_ms = data.get("T", 0)

            entry = {
                "symbol": sym,
                "markPrice": mark_price,
                "indexPrice": float(data.get("i", 0)),
                "estimatedSettlePrice": float(data.get("P", 0)),
                "lastFundingRate": float(funding_rate) if funding_rate is not None else 0.0,
                "nextFundingTime": next_funding_time_ms,
                "time": data.get("E", 0),
            }
            with self._lock:
                self._mark_prices[sym] = entry

            # Persist to DB so that both online and simulated clients read from
            # the same source of truth.  Only write when nextFundingTime is
            # present (i.e. this is an actual settlement-cycle update).
            if self._db is not None and funding_rate is not None and next_funding_time_ms:
                ft_str = datetime.fromtimestamp(
                    next_funding_time_ms / 1000, tz=timezone.utc
                ).strftime("%Y-%m-%d %H:%M:%S")
                try:
                    self._db.upsert_funding_rates(
                        sym,
                        [{
                            "funding_time": ft_str,
                            "funding_rate": float(funding_rate),
                            "mark_price": mark_price,
                        }],
                    )
                except Exception as db_err:
                    logger.warning(
                        f"[FuturesWS] Failed to persist funding rate for {sym}: {db_err}"
                    )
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

    def _run_user_ws(self):
        reconnect_delay = self._reconnect_delay_init
        while not self._stop_event.is_set():
            if not self._listen_key:
                self._listen_key = self._create_listen_key()
            if not self._listen_key:
                logger.error(
                    "[FuturesWS] No listen key available, retrying in "
                    f"{reconnect_delay}s …"
                )
                self._stop_event.wait(timeout=reconnect_delay)
                reconnect_delay = min(reconnect_delay * 2, self._reconnect_delay_max)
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
                reconnect_delay = min(reconnect_delay * 2, self._reconnect_delay_max)

    def _run_market_ws(self):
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
                reconnect_delay = min(reconnect_delay * 2, self._reconnect_delay_max)

    def get_cached_positions(self) -> Optional[List[dict]]:
        if not self._cache_ready:
            return None
        with self._lock:
            return [
                dict(p) for p in self._positions.values()
                if float(p.get("positionAmt", 0)) != 0
            ]

    def get_cached_balance(self) -> Optional[List[dict]]:
        if not self._cache_ready:
            return None
        with self._lock:
            return [dict(b) for b in self._balances.values()]

    def get_cached_mark_price(self, symbol: str) -> Optional[dict]:
        with self._lock:
            data = self._mark_prices.get(symbol.upper())
            return dict(data) if data else None

    def get_cached_leverage(self, symbol: str) -> Optional[dict]:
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

    def start(self):
        if _ws_module is None:
            logger.warning(
                "[FuturesWS] websocket-client not installed, "
                "skipping WebSocket streams"
            )
            return
        self._stop_event.clear()
        self._load_initial_data()
        self._keepalive_thread = threading.Thread(
            target=self._keepalive_loop, daemon=True,
            name="futures-ws-keepalive",
        )
        self._keepalive_thread.start()
        self._user_ws_thread = threading.Thread(
            target=self._run_user_ws, daemon=True,
            name="futures-user-ws",
        )
        self._user_ws_thread.start()
        self._market_ws_thread = threading.Thread(
            target=self._run_market_ws, daemon=True,
            name="futures-market-ws",
        )
        self._market_ws_thread.start()
        logger.info("[FuturesWS] All streams started")

    def stop(self):
        self._stop_event.set()
        for ws in (self._user_ws, self._market_ws):
            if ws:
                try:
                    ws.close()
                except Exception:
                    pass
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
