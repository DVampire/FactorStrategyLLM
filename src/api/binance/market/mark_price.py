import sqlite3
import time
from datetime import datetime, timezone, timedelta
from typing import List, Optional

from src.logger import logger
from src.api.binance.types import Database


# ======================================================================
# 标记价格 (Mark Price) — 资金费率 + 指数价格 + 基差
# ======================================================================

class MarkPriceDatabase(Database):
    """Binance @markPrice 流统一数据层。

    一个 WS 流同时产出三类数据，管理两张表：
      - funding_rates  : 资金费率（每 8h 结算一次，由 r / T 字段写入）
      - basis          : 标记价格、指数价格、基差（由 p / i 字段计算，1 分钟采样）

    WS stream: <symbol>@markPrice (3s)
    """

    WS_TYPE = "futures"
    POLL_INTERVAL = 0

    def __init__(self, connect):
        super().__init__(connect)
        self._last_basis_minute: dict = {}  # symbol -> "YYYY-MM-DD HH:MM"

    # ==================================================================
    # 建表
    # ==================================================================

    def create_table(self, conn: sqlite3.Connection):
        conn.execute("""
            CREATE TABLE IF NOT EXISTS funding_rates (
                symbol       TEXT NOT NULL,
                funding_time TEXT NOT NULL,
                funding_rate REAL NOT NULL,
                mark_price   REAL DEFAULT 0,
                PRIMARY KEY (symbol, funding_time)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_funding_symbol_ts
            ON funding_rates (symbol, funding_time DESC)
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS basis (
                symbol         TEXT NOT NULL,
                timestamp      TEXT NOT NULL,
                index_price    REAL DEFAULT 0,
                contract_price REAL DEFAULT 0,
                basis          REAL NOT NULL,
                basis_rate     REAL DEFAULT 0,
                PRIMARY KEY (symbol, timestamp)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_basis_symbol_ts
            ON basis (symbol, timestamp DESC)
        """)

    # ==================================================================
    # Funding Rate 存储
    # ==================================================================

    def upsert(self, symbol: str, records: List[dict]):
        """写入资金费率记录。"""
        if not records:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO funding_rates
                    (symbol, funding_time, funding_rate, mark_price)
                VALUES (:symbol, :funding_time, :funding_rate, :mark_price)
                """,
                [
                    {
                        "symbol": symbol,
                        "funding_time": r["funding_time"],
                        "funding_rate": float(r["funding_rate"]),
                        "mark_price": float(r.get("mark_price", 0)),
                    }
                    for r in records
                ],
            )
            conn.commit()

    def get_at(self, symbol: str, timestamp: str) -> Optional[float]:
        """返回 <= timestamp 的最近一条资金费率。"""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT funding_rate FROM funding_rates "
                "WHERE symbol = ? AND funding_time <= ? "
                "ORDER BY funding_time DESC LIMIT 1",
                (symbol.upper(), timestamp),
            )
            row = cur.fetchone()
            return float(row[0]) if row else None

    def get_next(self, symbol: str, timestamp: str) -> Optional[float]:
        """返回 >= timestamp 的最近一条资金费率（前瞻）。"""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT funding_rate FROM funding_rates "
                "WHERE symbol = ? AND funding_time >= ? "
                "ORDER BY funding_time ASC LIMIT 1",
                (symbol.upper(), timestamp),
            )
            row = cur.fetchone()
            return float(row[0]) if row else None

    def get_latest_time(self, symbol: str) -> Optional[str]:
        """返回已存储的最新 funding_time。"""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT MAX(funding_time) FROM funding_rates WHERE symbol = ?",
                (symbol.upper(),),
            )
            row = cur.fetchone()
            return row[0] if row and row[0] else None

    # ==================================================================
    # Basis 存储
    # ==================================================================

    def upsert_basis(self, symbol: str, records: List[dict]):
        """写入基差记录。"""
        if not records:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO basis
                    (symbol, timestamp, index_price, contract_price, basis, basis_rate)
                VALUES (:symbol, :timestamp, :index_price, :contract_price, :basis, :basis_rate)
                """,
                [
                    {
                        "symbol": symbol,
                        "timestamp": r["timestamp"],
                        "index_price": float(r.get("index_price", 0)),
                        "contract_price": float(r.get("contract_price", 0)),
                        "basis": float(r["basis"]),
                        "basis_rate": float(r.get("basis_rate", 0)),
                    }
                    for r in records
                ],
            )
            conn.commit()

    # ==================================================================
    # Attach (enrich bars)
    # ==================================================================

    def attach(self, symbol: str, bars: List[dict]):
        """将 funding_rate 和 basis/basis_rate 附加到每个 bar。"""
        if not bars:
            return
        self._attach_funding(symbol, bars)
        self._attach_basis(symbol, bars)

    def _attach_funding(self, symbol: str, bars: List[dict]):
        sym = symbol.upper()
        start_ts = bars[0]["timestamp"]
        end_ts = bars[-1]["timestamp"]
        start_ts_minus = start_ts
        end_ts_plus = end_ts
        try:
            dt_s = datetime.strptime(start_ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            start_ts_minus = (dt_s - timedelta(hours=16)).strftime("%Y-%m-%d %H:%M:%S")
            dt_e = datetime.strptime(end_ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            end_ts_plus = (dt_e + timedelta(hours=16)).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            pass

        with self._connect() as conn:
            cur = conn.execute(
                "SELECT funding_time, funding_rate FROM funding_rates "
                "WHERE symbol = ? AND funding_time >= ? AND funding_time <= ? "
                "ORDER BY funding_time ASC",
                (sym, start_ts_minus, end_ts_plus),
            )
            records = [(row[0], float(row[1])) for row in cur.fetchall()]

        idx, n, last_rate = 0, len(records), None
        for bar in bars:
            ts = bar["timestamp"]
            while idx < n and records[idx][0] < ts:
                last_rate = records[idx][1]
                idx += 1
            bar["funding_rate"] = records[idx][1] if idx < n else last_rate

    def _attach_basis(self, symbol: str, bars: List[dict]):
        self._backward_fill(
            bars, symbol,
            sql="SELECT timestamp, index_price, contract_price, basis, basis_rate "
                "FROM basis WHERE symbol = ? AND timestamp <= ? "
                "ORDER BY timestamp ASC",
            fields=["index_price", "mark_price", "basis", "basis_rate"],
        )

    # ==================================================================
    # 历史下载（回测用；实时 basis 由 WS 计算，backfill 只补资金费率）
    # ==================================================================

    def download(self, symbol: str, start: datetime, end: datetime,
                 batch_size: int = 1000,
                 funding_rate: bool = True,
                 basis: bool = True) -> int:
        """下载历史资金费率 + 历史基差（回测需要，WS 无法回溯）。

        Args:
            funding_rate: 是否下载资金费率 (/fapi/v1/fundingRate)。
            basis: 是否下载基差数据 (/futures/data/basis)。两者均易触发 HTTP 418 限速。
        """
        n_fr = self._download_funding(symbol, start, end, batch_size) if funding_rate else 0
        n_basis = self._download_basis(symbol, start, end) if basis else 0
        return n_fr + n_basis

    def _download_funding(self, symbol: str, start: datetime, end: datetime,
                          batch_size: int = 1000) -> int:
        sym = symbol.upper()
        start_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)
        current_start = start_ms
        total = 0

        logger.info("[MarkPrice] 下载 %s 资金费率: %s → %s",
                     sym, start.isoformat(), end.isoformat())

        while current_start <= end_ms:
            url = (
                f"https://fapi.binance.com/fapi/v1/fundingRate"
                f"?symbol={sym}&startTime={current_start}"
                f"&endTime={end_ms}&limit={batch_size}"
            )
            raw = self._http_get(url)
            if not raw:
                break

            records = [
                {
                    "funding_time": self._ts_ms_to_str(int(item["fundingTime"])),
                    "funding_rate": float(item["fundingRate"]),
                    "mark_price": float(item.get("markPrice", 0)),
                }
                for item in raw
            ]
            self.upsert(sym, records)
            total += len(records)

            last_ms = int(raw[-1]["fundingTime"])
            if last_ms <= current_start or len(raw) < batch_size:
                break
            current_start = last_ms + 1
            time.sleep(0.3)

        logger.info("[MarkPrice] %s: 已保存 %d 条资金费率", sym, total)
        return total

    def _download_basis(self, symbol: str, start: datetime, end: datetime,
                        period: str = "5m") -> int:
        """下载历史基差（REST，最多 30 天）。仅 download 调用，backfill 不调。"""
        sym = symbol.upper()
        logger.info("[MarkPrice] 下载 %s 基差 (%s)", sym, period)

        max_lookback = datetime.now(tz=timezone.utc) - timedelta(days=29)
        effective_start = max(start, max_lookback)
        if effective_start > end:
            return 0

        start_ms = int(effective_start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)
        current_start = start_ms
        all_records: list = []

        while current_start <= end_ms:
            url = (
                f"https://fapi.binance.com/futures/data/basis"
                f"?pair={sym}&contractType=PERPETUAL&period={period}"
                f"&startTime={current_start}&endTime={end_ms}&limit=500"
            )
            raw = self._http_get(url)
            if not raw:
                break

            all_records.extend(raw)
            last_ms = int(raw[-1]["timestamp"])
            if last_ms <= current_start or len(raw) < 500:
                break
            current_start = last_ms + 1
            time.sleep(0.3)

        if not all_records:
            return 0

        records = [
            {
                "timestamp": self._ts_ms_to_str(int(item["timestamp"])),
                "index_price": float(item.get("indexPrice", 0)),
                "contract_price": float(item.get("futuresPrice", 0)),
                "basis": float(item.get("basis", 0)),
                "basis_rate": float(item.get("basisRate", 0)),
            }
            for item in all_records
        ]
        self.upsert_basis(sym, records)
        logger.info("[MarkPrice] %s: 已保存 %d 条基差", sym, len(records))
        return len(records)

    # ==================================================================
    # WebSocket 采集
    # ==================================================================

    def streams(self, symbols: List[str]) -> List[str]:
        return [f"{s.lower()}@markPrice" for s in symbols]

    def handle_ws(self, data: dict):
        if data.get("e") != "markPriceUpdate":
            return

        sym = data.get("s", "").upper()
        event_ms = data.get("E", 0)
        mark_price = float(data.get("p", 0))
        index_price = float(data.get("i", 0))

        # ── 资金费率（每条消息都带，但 funding_time 相同则自动去重）──
        funding_rate = data.get("r")
        next_funding_ms = data.get("T", 0)

        if funding_rate is not None and next_funding_ms != 0:
            self.upsert(sym, [{
                "funding_time": self._ts_ms_to_str(next_funding_ms),
                "funding_rate": float(funding_rate),
                "mark_price": mark_price,
            }])

        # ── 基差（1 分钟采样：每分钟只存第一条）──
        if mark_price <= 0 or index_price <= 0:
            return

        minute_key = self._ts_ms_to_str(event_ms)[:16]  # "YYYY-MM-DD HH:MM"
        if self._last_basis_minute.get(sym) == minute_key:
            return
        self._last_basis_minute[sym] = minute_key

        basis = round(mark_price - index_price, 8)
        basis_rate = round(basis / index_price, 8) if index_price else 0.0

        self.upsert_basis(sym, [{
            "timestamp": minute_key + ":00",
            "index_price": index_price,
            "contract_price": mark_price,
            "basis": basis,
            "basis_rate": basis_rate,
        }])

    # ==================================================================
    # 回填（仅资金费率；basis 由 WS 实时计算，无离线缺口需求）
    # ==================================================================

    def backfill(self, symbols: List[str]):
        now = datetime.now(tz=timezone.utc)
        for symbol in symbols:
            sym = symbol.upper()
            try:
                latest = self.get_latest_time(sym)
                if latest is None:
                    start = now - timedelta(days=90)
                else:
                    db_t = datetime.strptime(
                        latest, "%Y-%m-%d %H:%M:%S"
                    ).replace(tzinfo=timezone.utc)
                    if (now - db_t).total_seconds() < 8 * 3600:
                        logger.info("[MarkPrice] %s: 资金费率已是最新", sym)
                        continue
                    start = db_t + timedelta(hours=8)
                n = self._download_funding(sym, start, now)
                logger.info("[MarkPrice] %s: 回填 %d 条资金费率", sym, n)
            except Exception as e:
                logger.error("[MarkPrice] %s 资金费率回填失败: %s", sym, e)
