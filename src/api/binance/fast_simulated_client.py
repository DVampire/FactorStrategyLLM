"""
Binance 快速模拟环境 — 全内存, 零数据库

继承 BinanceFuturesSimulatedClient 的全部交易逻辑（仓位/订单/TP-SL/强平/资金费率），
把数据库依赖替换为纯内存:
  - market_db → 内置 _BarFeed（dict + bisect）
  - user_db   → 内置 list（trade_history / equity_history / position_history）

用法::

    from src.api.binance.fast_backtest import FastSimClient, download_bars

    # 1. 创建环境
    client = FastSimClient(initial_balance_usdt=1000, symbols=["BTCUSDT"])

    # 2. 加载数据
    bars = download_bars("BTCUSDT", start_dt, end_dt, interval="1m")
    client.load_bars("BTCUSDT", bars)

    # 3. 逐 bar 回测
    for bar in bars:
        client.set_current_bar("BTCUSDT", bar)
        filled = client.process_bar("BTCUSDT", bar)
        # ... 调用策略, place_order_with_tpsl 等 ...

    # 4. 查看结果
    print(client.get_simulated_stats())
    print(len(client.trade_history))   # 内存中的成交记录
"""

from __future__ import annotations

import time as _time
from bisect import bisect_left, bisect_right
from datetime import datetime, timezone
from typing import Dict, List, Optional

from src.api.binance.simulated_client import BinanceFuturesSimulatedClient
from src.logger import logger


# ======================================================================
# _BarFeed — 替代 MarketDatabaseManager 的极简内存实现
# ======================================================================

class _BarFeed:
    """SimClient 所需的 market_db 接口 (duck-type), 纯内存。

    SimClient 只用到两个方法:
      - get_funding_rate_at(symbol, timestamp) → Optional[float]
      - query_latest(symbol, window)           → List[dict]
    """

    def __init__(self):
        self._bars: Dict[str, List[dict]] = {}
        self._ts: Dict[str, List[str]] = {}
        self._funding: Dict[tuple, float] = {}
        self._cursor: Dict[str, int] = {}

    def load(self, symbol: str, bars: List[dict]):
        sym = symbol.upper()
        s = sorted(bars, key=lambda b: b["timestamp"])
        self._bars[sym] = s
        self._ts[sym] = [b["timestamp"] for b in s]

    def load_funding(self, symbol: str, rates: Dict[str, float]):
        sym = symbol.upper()
        for ts, r in rates.items():
            self._funding[(sym, ts)] = float(r)

    def advance_cursor(self, symbol: str):
        sym = symbol.upper()
        self._cursor[sym] = self._cursor.get(sym, 0) + 1

    # -- SimClient 调用的接口 --

    def get_funding_rate_at(self, symbol: str, timestamp: str) -> Optional[float]:
        return self._funding.get((symbol.upper(), timestamp))

    def query_latest(self, symbol: str, window: int = 60) -> List[dict]:
        sym = symbol.upper()
        bars = self._bars.get(sym, [])
        end = self._cursor.get(sym, len(bars))
        start = max(0, end - window)
        return bars[start:end]

    def query_range(self, symbol: str, start: str, end: str) -> List[dict]:
        sym = symbol.upper()
        ts = self._ts.get(sym, [])
        if not ts:
            return []
        lo = bisect_left(ts, start)
        hi = bisect_right(ts, end)
        return self._bars[sym][lo:hi]


# ======================================================================
# FastSimClient — 全内存模拟客户端
# ======================================================================

class FastSimClient(BinanceFuturesSimulatedClient):
    """全内存模拟环境, 继承 BinanceFuturesSimulatedClient 全部交易逻辑。

    与父类的区别:
      - 不需要外部 MarketDatabaseManager / UserDatabaseManager
      - 成交记录、权益快照、仓位快照存在内存 list 中
      - 内置 _BarFeed 提供 K 线和资金费率查询
      - 提供 load_bars / load_funding_rates 加载数据
    """

    def __init__(
        self,
        initial_balance_usdt: float = 10000.0,
        symbols: Optional[List[str]] = None,
        fee_rate: float = 0.0004,
        default_funding_rate: float = 0.0001,
        slippage_bps_market: float = 0.0,
        slippage_bps_conditional: float = 0.0,
    ):
        self._feed = _BarFeed()
        super().__init__(
            market_db=self._feed,
            initial_balance_usdt=initial_balance_usdt,
            symbols=symbols,
            fee_rate=fee_rate,
            default_funding_rate=default_funding_rate,
            slippage_bps_market=slippage_bps_market,
            slippage_bps_conditional=slippage_bps_conditional,
            user_db=None,
        )
        self.trade_history: List[dict] = []
        self.equity_history: List[dict] = []
        self.position_history: List[dict] = []

    # ------------------------------------------------------------------
    # 数据加载
    # ------------------------------------------------------------------

    def load_bars(self, symbol: str, bars: List[dict]):
        """加载 K 线数据到内存。bars: list of {timestamp, open, high, low, close, volume}"""
        self._feed.load(symbol, bars)

    def load_funding_rates(self, symbol: str, rates: Dict[str, float]):
        """加载资金费率。rates: {timestamp_str: rate_float}"""
        self._feed.load_funding(symbol, rates)

    def get_bars(self, symbol: str) -> List[dict]:
        """返回已加载的全部 K 线。"""
        return self._feed._bars.get(symbol.upper(), [])

    def query_bars(self, symbol: str, start: str, end: str) -> List[dict]:
        """按时间范围查询 K 线。"""
        return self._feed.query_range(symbol, start, end)

    # ------------------------------------------------------------------
    # Override: set_current_bar 自动推进 cursor
    # ------------------------------------------------------------------

    def set_current_bar(self, symbol: str, bar: dict):
        super().set_current_bar(symbol, bar)
        self._feed.advance_cursor(symbol)

    # ------------------------------------------------------------------
    # Override: _sync_* → 写入内存 list (替代写入 user_db)
    # ------------------------------------------------------------------

    def _sync_trade(self, record: dict):
        self.trade_history.append(dict(record))

    def _sync_equity(self, timestamp: Optional[str] = None):
        try:
            self._update_position_marks()
            unrealized = self._get_total_unrealized_pnl()
            wallet = self._balance_usdt
            equity = wallet + unrealized
            ret_pct = round(
                (equity - self._initial_balance) / self._initial_balance * 100
                if self._initial_balance > 0 else 0.0, 4,
            )
            ts = timestamp or self._current_timestamp
            for sym in self._symbols:
                self.equity_history.append({
                    "timestamp": ts,
                    "symbol": sym,
                    "balance_usdt": round(wallet, 4),
                    "equity": round(equity, 4),
                    "initial_equity": self._initial_balance,
                    "return_pct": ret_pct,
                    "unrealized_pnl": round(unrealized, 4),
                })
        except Exception:
            pass

    def _sync_positions(self, timestamp: Optional[str] = None):
        try:
            ts = timestamp or self._current_timestamp
            has_open = False
            for sym, pos in self._positions.items():
                size = float(pos.get("positionAmt", 0))
                if size == 0:
                    continue
                has_open = True
                mark = float(pos.get("markPrice", 0) or 0)
                entry_p = float(pos.get("entryPrice", 0) or 0)
                unrealized = float(pos.get("unRealizedProfit", 0) or 0)
                lev_val = max(1, int(pos.get("leverage", 1) or 1))
                notional = abs(size) * mark if mark > 0 else abs(size) * entry_p
                margin = notional / lev_val if lev_val > 0 else 0.0
                roi_pct = round(unrealized / margin * 100, 4) if margin > 0 else 0.0
                self.position_history.append({
                    "timestamp": ts, "symbol": sym,
                    "size": size, "entry_price": entry_p,
                    "mark_price": mark,
                    "liq_price": float(pos.get("liquidationPrice", 0) or 0),
                    "margin": round(margin, 4),
                    "pnl": round(unrealized, 4),
                    "pnl_roi_pct": roi_pct,
                    "leverage": lev_val,
                    "margin_type": pos.get("marginType", "ISOLATED") or "ISOLATED",
                })
            if not has_open:
                for sym in self._symbols:
                    bar = self._current_bars.get(sym)
                    close_p = float(bar.get("close", 0)) if bar else 0.0
                    self.position_history.append({
                        "timestamp": ts, "symbol": sym,
                        "size": 0.0, "entry_price": 0.0,
                        "mark_price": close_p, "liq_price": 0.0,
                        "margin": 0.0, "pnl": 0.0, "pnl_roi_pct": 0.0,
                        "leverage": 1, "margin_type": "ISOLATED",
                    })
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Override: reset 同时清空内存记录
    # ------------------------------------------------------------------

    def reset(self, initial_balance_usdt: Optional[float] = None):
        super().reset(initial_balance_usdt)
        self.trade_history.clear()
        self.equity_history.clear()
        self.position_history.clear()
        for sym in list(self._feed._cursor):
            self._feed._cursor[sym] = 0


# ======================================================================
# 数据下载工具 — Binance REST API → 内存
# ======================================================================

def download_bars(
    symbol: str,
    start: datetime,
    end: datetime,
    interval: str = "1m",
) -> List[dict]:
    """从 Binance Futures REST API 下载 K 线到内存 (无需 API Key)。"""
    import requests

    INTERVAL_MS = {
        "1m": 60_000, "3m": 180_000, "5m": 300_000,
        "15m": 900_000, "30m": 1_800_000,
        "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000,
    }

    sym = symbol.upper()
    ival_ms = INTERVAL_MS.get(interval, 60_000)
    cursor = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    bars: List[dict] = []

    logger.info("[FastSim] Downloading %s %s …", sym, interval)
    while cursor < end_ms:
        resp = requests.get(
            "https://fapi.binance.com/fapi/v1/klines",
            params={"symbol": sym, "interval": interval,
                    "startTime": cursor, "endTime": end_ms, "limit": 1500},
            timeout=30,
        )
        resp.raise_for_status()
        klines = resp.json()
        if not klines:
            break
        for k in klines:
            dt = datetime.fromtimestamp(k[0] / 1000, tz=timezone.utc)
            bars.append({
                "timestamp": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "open": float(k[1]), "high": float(k[2]),
                "low": float(k[3]), "close": float(k[4]),
                "volume": float(k[5]),
            })
        cursor = klines[-1][0] + ival_ms
        if len(klines) < 1500:
            break
        _time.sleep(0.08)

    logger.info("[FastSim] %s: %d bars", sym, len(bars))
    return bars


def download_funding_rates(
    symbol: str,
    start: datetime,
    end: datetime,
) -> Dict[str, float]:
    """从 Binance 下载资金费率到内存。"""
    import requests

    sym = symbol.upper()
    cursor = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    rates: Dict[str, float] = {}

    while cursor < end_ms:
        try:
            resp = requests.get(
                "https://fapi.binance.com/fapi/v1/fundingRate",
                params={"symbol": sym, "startTime": cursor,
                        "endTime": end_ms, "limit": 1000},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            if not data:
                break
            for item in data:
                dt = datetime.fromtimestamp(item["fundingTime"] / 1000, tz=timezone.utc)
                rates[dt.strftime("%Y-%m-%d %H:%M:%S")] = float(item["fundingRate"])
            cursor = data[-1]["fundingTime"] + 1
            if len(data) < 1000:
                break
            _time.sleep(0.2)
        except Exception as e:
            logger.warning("[FastSim] Funding download error: %s", e)
            break

    logger.info("[FastSim] %s: %d funding rates", sym, len(rates))
    return rates


def load_bars_from_sqlite(
    db_path: str,
    symbol: str,
    start: str,
    end: str,
) -> List[dict]:
    """从已有 SQLite 一次性读入内存 (读完即关, 回测不再访问 DB)。"""
    import sqlite3
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT timestamp, open, high, low, close, volume "
        "FROM ohlcv WHERE symbol = ? AND timestamp >= ? AND timestamp <= ? "
        "ORDER BY timestamp ASC",
        (symbol.upper(), start, end),
    ).fetchall()
    bars = [dict(r) for r in rows]
    conn.close()
    logger.info("[FastSim] %s: %d bars from %s", symbol.upper(), len(bars), db_path)
    return bars
