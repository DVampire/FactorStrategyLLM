import sqlite3
import time
import urllib.request
import json as _json
from datetime import datetime, timezone, timedelta
from typing import List

from src.logger import logger
from src.api.binance.types import Database


# ======================================================================
# 期现基差 (Basis)
# ======================================================================

class BasisDatabase(Database):
    """期现基差存储。数据源: GET /futures/data/basis。

    包含指数价格、合约价格、基差 (basis) 和年化基差率 (basisAnnualizedRate)。
    对套利策略有直接信号价值。
    """

    def create_table(self, conn: sqlite3.Connection):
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

    def upsert(self, symbol: str, records: List[dict]):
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

    def attach(self, symbol: str, bars: List[dict]):
        """Backward-fill: 附加基差和年化基差率。"""
        self._backward_fill(
            bars, symbol,
            sql="SELECT timestamp, basis, basis_rate "
                "FROM basis WHERE symbol = ? AND timestamp <= ? "
                "ORDER BY timestamp ASC",
            fields=["basis", "basis_rate"],
        )

    def download(self, symbol: str, start: datetime, end: datetime,
                 period: str = "5m") -> int:
        """下载期现基差数据。contractType 固定 PERPETUAL（永续合约）。"""
        sym = symbol.upper()
        pair = sym
        logger.info("[Basis] 下载 %s (%s)", sym, period)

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
                f"?pair={pair}&contractType=PERPETUAL&period={period}"
                f"&startTime={current_start}&endTime={end_ms}&limit=500"
            )
            try:
                with urllib.request.urlopen(url, timeout=15) as resp:
                    raw = _json.loads(resp.read())
            except Exception as e:
                logger.error("[Basis] 请求失败 %s: %s", sym, e)
                break

            if not raw:
                break

            all_records.extend(raw)
            last_ms = int(raw[-1]["timestamp"])
            if last_ms <= current_start or len(raw) < 500:
                break
            current_start = last_ms + 1
            time.sleep(0.05)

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
        self.upsert(sym, records)
        logger.info("[Basis] %s: 已保存 %d 条", sym, len(records))
        return len(records)

    # ------------------------------------------------------------------
    # 采集器接口（REST 轮询，无 WS 流）
    # ------------------------------------------------------------------

    POLL_INTERVAL = 300

    def poll(self, symbols: List[str]):
        for symbol in symbols:
            sym = symbol.upper()
            url = (
                f"https://fapi.binance.com/futures/data/basis"
                f"?pair={sym}&contractType=PERPETUAL&period=5m&limit=1"
            )
            raw = self._rest_get(url)
            if not raw or not isinstance(raw, list) or len(raw) == 0:
                continue
            item = raw[-1]
            record = {
                "timestamp": self._ts_ms_to_str(int(item["timestamp"])),
                "index_price": float(item.get("indexPrice", 0)),
                "contract_price": float(item.get("futuresPrice", 0)),
                "basis": float(item.get("basis", 0)),
                "basis_rate": float(item.get("basisRate", 0)),
            }
            self.upsert(sym, [record])
            logger.debug("[Basis-Poll] %s: basis=%.4f", sym, record["basis"])
