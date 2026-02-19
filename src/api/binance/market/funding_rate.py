import sqlite3
import time
import urllib.request
import json as _json
from datetime import datetime, timezone, timedelta
from typing import List, Optional

from src.logger import logger
from src.api.binance.types import Database


# ======================================================================
# 资金费率 (Funding Rate)
# ======================================================================

class FundingRateDatabase(Database):
    """Binance 永续合约资金费率存储。每 8 小时结算一次 (00/08/16 UTC)。"""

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

    def upsert(self, symbol: str, records: List[dict]):
        """写入资金费率记录。每条需含 funding_time, funding_rate, mark_price(可选)。"""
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

    def attach(self, symbol: str, bars: List[dict]):
        """将资金费率附加到每个 bar。

        优先使用前瞻值 (funding_time >= bar_ts)，
        若不存在（如实时场景下一次结算还未到）则 fallback 到最近历史值。
        """
        if not bars:
            return
        sym = symbol.upper()
        start_ts = bars[0]["timestamp"]
        end_ts = bars[-1]["timestamp"]

        # 向前后各扩展 16h 确保覆盖前后两次结算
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

    def download(self, symbol: str, start: datetime, end: datetime,
                 batch_size: int = 1000) -> int:
        """从 GET /fapi/v1/fundingRate 下载历史资金费率。"""
        sym = symbol.upper()
        start_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)
        current_start = start_ms
        total = 0

        logger.info("[FundingRate] 下载 %s: %s → %s", sym, start.isoformat(), end.isoformat())

        while current_start <= end_ms:
            url = (
                f"https://fapi.binance.com/fapi/v1/fundingRate"
                f"?symbol={sym}&startTime={current_start}"
                f"&endTime={end_ms}&limit={batch_size}"
            )
            try:
                with urllib.request.urlopen(url, timeout=15) as resp:
                    raw = _json.loads(resp.read())
            except Exception as e:
                logger.error("[FundingRate] 请求失败 %s: %s", sym, e)
                break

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
            time.sleep(0.05)

        logger.info("[FundingRate] %s: 已保存 %d 条", sym, total)
        return total

    # ------------------------------------------------------------------
    # 采集器接口
    # ------------------------------------------------------------------

    WS_TYPE = "futures"

    def streams(self, symbols: List[str]) -> List[str]:
        return [f"{s.lower()}@markPrice@3s" for s in symbols]

    def handle_ws(self, data: dict):
        if data.get("e") != "markPriceUpdate":
            return
        sym = data.get("s", "").upper()
        funding_rate = data.get("r")
        next_funding_ms = data.get("T", 0)
        mark_price = float(data.get("p", 0))

        if funding_rate is None or next_funding_ms == 0:
            return

        self.upsert(sym, [{
            "funding_time": self._ts_ms_to_str(next_funding_ms),
            "funding_rate": float(funding_rate),
            "mark_price": mark_price,
        }])

    def backfill(self, symbols: List[str]):
        from datetime import datetime, timezone, timedelta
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
                        logger.info("[FundingRate] %s: 已是最新", sym)
                        continue
                    start = db_t + timedelta(hours=8)
                n = self.download(sym, start, now)
                logger.info("[FundingRate] %s: 回填 %d 条", sym, n)
            except Exception as e:
                logger.error("[FundingRate] %s 回填失败: %s", sym, e)
