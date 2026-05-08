import sqlite3
from datetime import datetime, timezone, timedelta
from typing import List, Optional
import time

from src.logger import logger
from src.api.binance.types import Database

# ======================================================================
# OHLCV (K 线) — 存储 + WS 实时采集 + REST 回填
# ======================================================================

class OHLCVDatabase(Database):
    """K 线数据：存储 + WebSocket 实时采集 + REST 回填。

    支持两种数据源（market）：
      - spot   : 现货 K 线 (api.binance.com + stream.binance.com)
      - futures: USDT-M 永续 K 线 (fapi.binance.com + fstream.binance.com)

    WS stream: <symbol>@kline_<interval>
    仅处理已收盘 bar（k.x == true）。
    """

    WS_TYPE = "spot"  # "spot" | "futures"

    _INTERVAL_MS = {
        "1m": 60_000, "3m": 180_000, "5m": 300_000,
        "15m": 900_000, "30m": 1_800_000, "1h": 3_600_000,
        "2h": 7_200_000, "4h": 14_400_000, "6h": 21_600_000,
        "8h": 28_800_000, "12h": 43_200_000, "1d": 86_400_000,
    }

    def __init__(self, connect, interval: str = "1m", market: str = "futures"):
        super().__init__(connect)
        self.interval = interval
        self._interval_ms = self._INTERVAL_MS.get(interval, 60_000)
        mk = (market or "spot").strip().lower()
        if mk not in ("spot", "futures"):
            mk = "spot"
        # override instance WS_TYPE so manager can route WS correctly
        self.WS_TYPE = mk

    def _klines_base_url(self) -> str:
        """Return REST base URL for klines based on market."""
        if getattr(self, "WS_TYPE", "spot") == "futures":
            return "https://fapi.binance.com/fapi/v1/klines"
        return "https://api.binance.com/api/v3/klines"

    def create_table(self, conn: sqlite3.Connection):
        conn.execute("""
            CREATE TABLE IF NOT EXISTS ohlcv (
                symbol     TEXT NOT NULL,
                timestamp  TEXT NOT NULL,
                open       REAL NOT NULL,
                high       REAL NOT NULL,
                low        REAL NOT NULL,
                close      REAL NOT NULL,
                volume     REAL NOT NULL,
                PRIMARY KEY (symbol, timestamp)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_ohlcv_symbol_ts
            ON ohlcv (symbol, timestamp DESC)
        """)

    def upsert(self, symbol: str, bars: List[dict]):
        """写入或更新 OHLCV bar。"""
        if not bars:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO ohlcv
                    (symbol, timestamp, open, high, low, close, volume)
                VALUES (:symbol, :timestamp, :open, :high, :low, :close, :volume)
                """,
                [{"symbol": symbol, **b} for b in bars],
            )
            conn.commit()

    def query_latest(self, symbol: str, window: int = 60) -> List[dict]:
        """查询最近 *window* 分钟的 bar，时间窗口无数据时 fallback 到最近 N 条。"""
        cutoff = (datetime.now(tz=timezone.utc) - timedelta(minutes=window)).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT symbol, timestamp, open, high, low, close, volume "
                "FROM ohlcv WHERE symbol = ? AND timestamp >= ? ORDER BY timestamp ASC",
                (symbol, cutoff),
            )
            cols = [d[0] for d in cur.description]
            rows = [dict(zip(cols, row)) for row in cur.fetchall()]

        if not rows:
            with self._connect() as conn:
                cur = conn.execute(
                    "SELECT symbol, timestamp, open, high, low, close, volume "
                    "FROM ohlcv WHERE symbol = ? ORDER BY timestamp DESC LIMIT ?",
                    (symbol, window),
                )
                cols = [d[0] for d in cur.description]
                rows = list(reversed([dict(zip(cols, row)) for row in cur.fetchall()]))
        return rows

    def query_last(self, symbol: str, limit: int = 400) -> List[dict]:
        """按条数返回最新 N 根 bar（严格 count-based，对齐回测滑窗逻辑）。"""
        n = max(1, int(limit))
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT symbol, timestamp, open, high, low, close, volume "
                "FROM ohlcv WHERE symbol = ? ORDER BY timestamp DESC LIMIT ?",
                (symbol, n),
            )
            cols = [d[0] for d in cur.description]
            rows = [dict(zip(cols, row)) for row in cur.fetchall()]
        return list(reversed(rows))

    def query_range(self, symbol: str, start: str, end: str) -> List[dict]:
        """查询 [start, end] 范围内的 bar。"""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT symbol, timestamp, open, high, low, close, volume "
                "FROM ohlcv WHERE symbol = ? AND timestamp >= ? AND timestamp <= ? "
                "ORDER BY timestamp ASC",
                (symbol, start, end),
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def get_latest_timestamp(self, symbol: str) -> Optional[str]:
        """返回某 symbol 最新 bar 的时间戳。"""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT MAX(timestamp) FROM ohlcv WHERE symbol = ?", (symbol,)
            )
            row = cur.fetchone()
            return row[0] if row and row[0] else None

    def download(self, symbol: str, start: datetime, end: datetime,
                 interval: str = "1m", batch_size: int = 1000) -> int:
        """从 Binance REST API 下载 K 线并写入 DB。"""
        start_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)
        current_start = start_ms
        total = 0
        ival_ms = self._INTERVAL_MS.get(interval, self._interval_ms)

        logger.info("[OHLCV] 下载 %s %s: %s → %s", symbol, interval,
                     start.isoformat(), end.isoformat())

        while current_start < end_ms:
            try:
                url = (
                    f"{self._klines_base_url()}"
                    f"?symbol={symbol.upper()}&interval={interval}"
                    f"&startTime={current_start}&endTime={end_ms}&limit={int(batch_size)}"
                )
                raw = Database._http_get(url, timeout=30)
            except Exception as e:
                logger.error("[OHLCV] K 线请求失败 %s: %s", symbol, e)
                break

            if not raw:
                break

            bars: List[dict] = []
            for k in raw:
                bars.append({
                    "timestamp": self._ts_ms_to_str(k[0]),
                    "open": float(k[1]), "high": float(k[2]),
                    "low": float(k[3]), "close": float(k[4]),
                    "volume": float(k[5]),
                })
            self.upsert(symbol, bars)
            total += len(bars)

            last_open_ms = raw[-1][0]
            if last_open_ms <= current_start:
                break
            current_start = last_open_ms + int(ival_ms)
            if len(raw) < batch_size:
                break
            time.sleep(0.1)

        logger.info("[OHLCV] %s: 已保存 %d 条 bar", symbol, total)
        return total

    # ------------------------------------------------------------------
    # 采集器接口
    # ------------------------------------------------------------------

    def streams(self, symbols: List[str]) -> List[str]:
        return [f"{s.lower()}@kline_{self.interval}" for s in symbols]

    def handle_ws(self, data: dict):
        if data.get("e") != "kline":
            return
        kline = data["k"]
        if not kline.get("x"):
            return
        symbol = kline["s"].upper()
        bar = {
            "timestamp": self._ts_ms_to_str(kline["t"]),
            "open": float(kline["o"]),
            "high": float(kline["h"]),
            "low": float(kline["l"]),
            "close": float(kline["c"]),
            "volume": float(kline["v"]),
        }
        self.upsert(symbol, [bar])

    def backfill(self, symbols: List[str]):
        for symbol in symbols:
            try:
                self._backfill_symbol(symbol.upper())
            except Exception as e:
                logger.error("[OHLCV] %s 回填失败: %s", symbol, e)

    def _backfill_symbol(self, symbol: str):
        latest_ts = self.get_latest_timestamp(symbol)
        now = datetime.now(tz=timezone.utc)

        if latest_ts is None:
            url = (
                f"{self._klines_base_url()}"
                f"?symbol={symbol.upper()}&interval={self.interval}&limit=1000"
            )
            raw = Database._http_get(url, timeout=20)
            if raw:
                self.upsert(symbol, self._parse_klines(raw))
                logger.info("[OHLCV] %s: 首次回填 %d 条", symbol, len(raw))
            return

        db_latest = datetime.strptime(latest_ts, "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=timezone.utc
        )
        # db_latest 是 K 线开盘时间，真正的"数据截止时间"是开盘 + 1个interval
        # 用这个时间算缺口，避免把"当前 K 线还没收盘"误判为缺口
        bar_end = db_latest + timedelta(milliseconds=self._interval_ms)
        gap_ms = (now - bar_end).total_seconds() * 1000
        if gap_ms <= self._interval_ms * 2:
            return

        logger.info("[OHLCV] %s: 检测到缺口 ~%d min，回填中...",
                     symbol, int(gap_ms / 60_000))
        start_ms = int(db_latest.timestamp() * 1000) + self._interval_ms
        end_ms = int(now.timestamp() * 1000)
        all_bars: list = []
        current = start_ms
        while current < end_ms:
            url = (
                f"{self._klines_base_url()}"
                f"?symbol={symbol.upper()}&interval={self.interval}"
                f"&startTime={current}&endTime={end_ms}&limit=1000"
            )
            raw = Database._http_get(url, timeout=20)
            if not raw:
                break
            all_bars.extend(self._parse_klines(raw))
            last_ms = raw[-1][0]
            if last_ms <= current or len(raw) < 1000:
                break
            current = last_ms + self._interval_ms

        if all_bars:
            self.upsert(symbol, all_bars)
            logger.info("[OHLCV] %s: 回填 %d 条", symbol, len(all_bars))

    def _parse_klines(self, raw: list) -> List[dict]:
        return [
            {
                "timestamp": self._ts_ms_to_str(k[0]),
                "open": float(k[1]), "high": float(k[2]),
                "low": float(k[3]), "close": float(k[4]),
                "volume": float(k[5]),
            }
            for k in raw
        ]