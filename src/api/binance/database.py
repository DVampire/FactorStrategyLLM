"""
Binance API - Shared database layer (OHLCV only)

Shared across all users — stores market K-line data.
Per-session data (trade_log, positions, decisions, trades) lives in SessionDatabase.
"""

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from typing import List, Optional


class OHLCVDatabase:
    """Thread-safe SQLite storage for shared OHLCV (K-line) data."""

    def __init__(self, db_path: str = "ohlcv.db"):
        self.db_path = db_path
        self._local = threading.local()
        with self._connect() as conn:
            self._create_tables(conn)
            conn.commit()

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
