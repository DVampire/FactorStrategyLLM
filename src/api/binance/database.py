"""
Binance API - Shared database layer (OHLCV only)

Shared across all users — stores market K-line data.
Per-session data (trade_log, positions, decisions, trades) lives in SessionDatabase.
"""

import logging
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from typing import List, Optional

_log = logging.getLogger(__name__)


class OHLCVDatabase:
    """Thread-safe SQLite storage for shared OHLCV (K-line) data.

    使用方式::

        # 离线: 直接读取 DB 中已有数据
        db = OHLCVDatabase("shared.db")

        # 在线: 提供 symbols + start + end，自动从 Binance 下载后再使用
        db = OHLCVDatabase(
            "shared.db",
            symbols=["BTCUSDT", "ETHUSDT"],
            start=datetime(2026, 2, 14, 12, tzinfo=timezone.utc),
            end=datetime(2026, 2, 14, 13, tzinfo=timezone.utc),
        )
    """

    def __init__(
        self,
        db_path: str = "ohlcv.db",
        symbols: Optional[List[str]] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        interval: str = "1m",
    ):
        self.db_path = db_path
        self._local = threading.local()
        with self._connect() as conn:
            self._create_tables(conn)
            conn.commit()

        # 在线模式: 提供了 symbols + start → 自动下载
        if symbols and start is not None:
            _end = end if end is not None else datetime.now(tz=timezone.utc)
            for sym in symbols:
                existing = self.count_bars(sym)
                n = self.download_klines(sym, start, _end, interval=interval)
                _log.info(
                    "[OHLCVDatabase] %s: downloaded %d bars (total in DB: %d)",
                    sym, n, existing + n,
                )

    def _create_tables(self, conn: sqlite3.Connection):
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

    # ==================================================================
    # OHLCV methods
    # ==================================================================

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

    def query_latest(self, symbol: str, window_minutes: int = 60) -> List[dict]:
        """Return the most recent *window_minutes* bars for *symbol*.
        Uses time window first; if empty, falls back to last N bars."""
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
            rows = [dict(zip(cols, row)) for row in cur.fetchall()]
        if not rows:
            rows = self._query_last_bars(symbol, window_minutes)
        return rows

    def _query_last_bars(self, symbol: str, limit: int = 60) -> List[dict]:
        """Return the last *limit* bars (fallback when time window is empty)."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                SELECT symbol, timestamp, open, high, low, close, volume
                FROM ohlcv WHERE symbol = ?
                ORDER BY timestamp DESC LIMIT ?
                """,
                (symbol, limit),
            )
            cols = [d[0] for d in cur.description]
            rows = [dict(zip(cols, row)) for row in cur.fetchall()]
        return list(reversed(rows))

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

    def count_bars(self, symbol: str) -> int:
        """Return total number of bars stored for *symbol*."""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT COUNT(*) FROM ohlcv WHERE symbol = ?", (symbol,)
            )
            return cur.fetchone()[0]

    # ==================================================================
    # Binance download (public REST, no API key required)
    # ==================================================================

    @staticmethod
    def _parse_raw_klines(raw: list) -> List[dict]:
        """Convert Binance raw kline list to dict list."""
        bars: List[dict] = []
        for k in raw:
            ts = datetime.fromtimestamp(k[0] / 1000, tz=timezone.utc)
            bars.append({
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
            })
        return bars

    def download_klines(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
        interval: str = "1m",
        batch_size: int = 1000,
    ) -> int:
        """从 Binance 公开 REST API 下载 K 线并写入 DB。

        Args:
            symbol: 交易对, e.g. ``"BTCUSDT"``
            start: 起始时间 (UTC aware datetime)
            end: 结束时间 (UTC aware datetime)
            interval: K 线周期, 默认 ``"1m"``
            batch_size: 每次请求最多 bar 数 (Binance 最大 1000)

        Returns:
            写入 DB 的 bar 总数
        """
        try:
            from binance.spot import Spot
        except ImportError:
            raise ImportError(
                "binance-connector is required for downloading. "
                "Install with: pip install binance-connector"
            )

        client = Spot()
        start_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)
        current_start = start_ms
        total_saved = 0

        _log.info(
            "[OHLCVDatabase] Downloading %s %s: %s → %s",
            symbol, interval, start.isoformat(), end.isoformat(),
        )

        while current_start < end_ms:
            try:
                raw = client.klines(
                    symbol=symbol,
                    interval=interval,
                    startTime=current_start,
                    endTime=end_ms,
                    limit=batch_size,
                )
            except Exception as e:
                _log.error("[OHLCVDatabase] Klines request failed for %s: %s", symbol, e)
                break

            if not raw:
                break

            bars = self._parse_raw_klines(raw)
            if bars:
                self.upsert_bars(symbol, bars)
                total_saved += len(bars)

            last_open_ms = raw[-1][0]
            if last_open_ms <= current_start:
                break
            current_start = last_open_ms + 60_000
            if len(raw) < batch_size:
                break
            time.sleep(0.1)  # rate-limit

        _log.info("[OHLCVDatabase] %s: %d bars saved", symbol, total_saved)
        return total_saved
