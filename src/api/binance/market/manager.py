"""
Binance API - 共享市场数据层

存储 + 实时采集所有公开市场数据:
  - OHLCV (K 线)                          — Spot / Futures WS
  - 标记价格 (Mark Price / Basis / 资金费率) — Futures WS (@markPrice@1s)
  - 爆仓订单 (Liquidation)                 — Futures WS
  - 持仓量 (Open Interest)                 — REST 轮询
  - 多空比 (Long/Short Ratio)              — REST 轮询
  - 主动买卖量 (Taker Volume)              — REST 轮询

每种数据由独立的 Database 类管理（含存储 + 采集接口），
MarketDatabaseManager 统一组合调度。
"""

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from typing import List, Optional

from src.logger import logger
from src.api.binance.types import Database
from src.api.binance.market import (
    OHLCVDatabase,
    MarkPriceDatabase,
    OpenInterestDatabase,
    LongShortRatioDatabase,
    TakerVolumeDatabase,
    LiquidationDatabase,
)

try:
    import websocket as _ws_module
except ImportError:
    _ws_module = None


# ======================================================================
# MarketDatabaseManager — 统一入口，组合所有 Database + 实时采集
# ======================================================================

class MarketDatabaseManager:
    """线程安全的 SQLite 市场数据库管理器。

    同时承担:
      1. 数据存储与查询（SQLite）
      2. 实时数据采集（WS + REST 轮询，仅 live=True 时）

    Args:
        live: 是否为实盘模式。
              False（默认）= 模拟/回测，仅下载 start~end 历史数据，不启动 WS。
              True = 实盘，下载历史数据后自动启动 WS + REST 轮询实时采集。

    示例::

        # 模拟回测：只下载历史
        db = MarketDatabaseManager("sim.db", symbols=["BTCUSDT"],
                                    start=..., end=...)

        # 实盘：下载 + 自动启动 WS
        db = MarketDatabaseManager("live.db", symbols=["BTCUSDT"],
                                    start=..., live=True)
    """

    def __init__(
        self,
        db_path: str = "market.db",
        symbols: Optional[List[str]] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        interval: str = "1m",
        api_key: Optional[str] = None,
        ohlcv_market: str = "futures",
        live: bool = False,
        # 下载开关 — 控制哪些辅助数据端点参与历史下载
        # basis / funding_rate 默认关闭：这两个端点频率限制严格，容易触发 HTTP 418
        download_funding_rate: bool = False,
        download_basis: bool = False,
        download_oi: bool = False,
        download_ls_ratio: bool = False,
        download_taker: bool = False,
        download_liquidation: bool = False,
    ):
        self.db_path = db_path
        self.symbols = [s.upper() for s in symbols] if symbols else []
        self.live = live
        self._local = threading.local()

        # 下载开关
        self._dl_funding_rate = download_funding_rate
        self._dl_basis = download_basis
        self._dl_oi = download_oi
        self._dl_ls_ratio = download_ls_ratio
        self._dl_taker = download_taker
        self._dl_liquidation = download_liquidation

        # 初始化各数据库
        self.ohlcv = OHLCVDatabase(self._connect, interval=interval, market=ohlcv_market)
        self.mark_price = MarkPriceDatabase(self._connect)
        self.oi = OpenInterestDatabase(self._connect)
        self.ls_ratio = LongShortRatioDatabase(self._connect)
        self.taker = TakerVolumeDatabase(self._connect)
        self.liquidation = LiquidationDatabase(self._connect, api_key=api_key)
        self.databases: List[Database] = [
            self.ohlcv, self.mark_price, self.oi,
            self.ls_ratio, self.taker, self.liquidation,
        ]

        # 建表
        with self._connect() as conn:
            for database in self.databases:
                database.create_table(conn)
            conn.commit()

        # 如果给了 symbols + start，自动下载
        if self.symbols and start is not None:
            self.download(
                self.symbols, start, end, interval=interval,
                funding_rate=self._dl_funding_rate,
                basis=self._dl_basis,
                oi=self._dl_oi,
                ls_ratio=self._dl_ls_ratio,
                taker=self._dl_taker,
                liquidation=self._dl_liquidation,
            )

        # 采集状态
        self._stop_event = threading.Event()
        self._threads: List[threading.Thread] = []
        self._spot_ws = None
        self._futures_ws = None

        # 实盘模式：自动启动 WS + REST 轮询
        if self.live and self.symbols:
            self.start_collecting()

    @contextmanager
    def _connect(self):
        """获取线程本地的 SQLite 连接。"""
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._local.conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield self._local.conn
        except Exception:
            self._local.conn.rollback()
            raise

    # ------------------------------------------------------------------
    # 批量下载
    # ------------------------------------------------------------------

    def download(
        self,
        symbols: List[str],
        start: datetime,
        end: Optional[datetime] = None,
        interval: str = "1m",
        funding_rate: bool = True,
        basis: bool = True,
        oi: bool = True,
        ls_ratio: bool = True,
        taker: bool = True,
        liquidation: bool = True,
    ):
        """批量下载市场数据。

        Args:
            funding_rate: 下载资金费率 (/fapi/v1/fundingRate)，默认 True。
            basis: 下载基差数据 (/futures/data/basis)，默认 True。
                   两者均易触发 HTTP 418，在 MarketDatabaseManager 实例化时默认为 False。
            oi: 下载持仓量。
            ls_ratio: 下载多空比。
            taker: 下载主动买卖量。
            liquidation: 下载爆仓订单。

        数据源间插入 1s 间隔，避免连续请求触发 Binance IP 限速（HTTP 418/429）。
        """
        import time as _time

        _end = end if end is not None else datetime.now(tz=timezone.utc)
        aux_start = start - timedelta(days=3)

        for sym in symbols:
            n = self.ohlcv.download(sym, start, _end, interval=interval)
            logger.info("[Database] %s: 已下载 %d 条 K 线", sym, n)

            # mark_price: 包含 funding_rate + basis 两个子端点
            if funding_rate or basis:
                _time.sleep(1.0)
                try:
                    n = self.mark_price.download(
                        sym, aux_start, _end,
                        funding_rate=funding_rate,
                        basis=basis,
                    )
                    logger.info("[Database] %s: 已下载 %d 条资金费率/基差", sym, n)
                except Exception as e:
                    logger.warning("[Database] %s 下载资金费率/基差失败: %s", sym, e)

            for enabled, name, store in [
                (oi,          "持仓量",     self.oi),
                (ls_ratio,    "多空比",     self.ls_ratio),
                (taker,       "主动买卖量", self.taker),
                (liquidation, "爆仓订单",   self.liquidation),
            ]:
                if not enabled:
                    continue
                _time.sleep(1.0)  # 数据源切换间隔，防止 418
                try:
                    n = store.download(sym, aux_start, _end)
                    logger.info("[Database] %s: 已下载 %d 条%s", sym, n, name)
                except Exception as e:
                    logger.warning("[Database] %s 下载%s失败: %s", sym, name, e)

    # ------------------------------------------------------------------
    # 查询（enrich: 自动附加所有辅助数据）
    # ------------------------------------------------------------------

    def query_latest(self, symbol: str, window: int = 60) -> List[dict]:
        """查询最近 window 分钟的 bar，附带全部辅助数据。"""
        bars = self.ohlcv.query_latest(symbol, window)
        return self._enrich(symbol, bars)

    def query_last(self, symbol: str, limit: int = 400) -> List[dict]:
        """按条数返回最新 N 根 bar，附带全部辅助数据（对齐回测滑窗）。"""
        bars = self.ohlcv.query_last(symbol, limit)
        return self._enrich(symbol, bars)

    def query_range(self, symbol: str, start: str, end: str) -> List[dict]:
        """查询 [start, end] 范围内的 bar，附带全部辅助数据。"""
        bars = self.ohlcv.query_range(symbol, start, end)
        return self._enrich(symbol, bars)

    def _enrich(self, symbol: str, bars: List[dict]) -> List[dict]:
        """对 bar 列表附加所有辅助数据。"""
        if not bars:
            return bars
        for database in self.databases:
            database.attach(symbol, bars)
        return bars

    # ==================================================================
    # 实时采集（WS + REST 轮询）
    # ==================================================================

    def start_collecting(self, symbols: Optional[List[str]] = None,
                         health_check_interval: int = 300):
        """启动实时采集：回填 → WS → REST 轮询 → 健康检查。"""
        syms = [s.upper() for s in symbols] if symbols else self.symbols
        if not syms:
            logger.warning("[MarketData] 无 symbol，跳过采集")
            return

        self._stop_event.clear()

        # 1. 回填历史缺失数据
        for db in self.databases:
            try:
                db.backfill(syms)
            except Exception as e:
                logger.error("[MarketData] %s 回填失败: %s",
                             db.__class__.__name__, e)

        spot_streams: list = []
        futures_streams: list = []

        ohlcv_ws_type = getattr(self.ohlcv, "WS_TYPE", "spot")

        # 2/3. WS：OHLCV 走 spot 或 futures（永续）取决于 ohlcv_market
        if ohlcv_ws_type == "spot":
            # Spot WS — K 线
            spot_streams = self.ohlcv.streams(syms)
            if spot_streams and _ws_module:
                self._start_thread(
                    self._run_ws,
                    args=("wss://stream.binance.com:9443/stream",
                          spot_streams, [self.ohlcv], "Spot"),
                    name="spot-ws",
                )
            futures_dbs = [self.mark_price, self.liquidation]
        else:
            # Futures WS — K 线 + 标记价格 + 爆仓
            futures_dbs = [self.ohlcv, self.mark_price, self.liquidation]

        for db in futures_dbs:
            futures_streams.extend(db.streams(syms))
        futures_streams = list(dict.fromkeys(futures_streams))
        if futures_streams and _ws_module:
            self._start_thread(
                self._run_ws,
                args=("wss://fstream.binance.com/stream",
                      futures_streams, futures_dbs, "Futures"),
                name="futures-ws",
            )

        # 4. REST 轮询
        for db in self.databases:
            if db.POLL_INTERVAL > 0:
                self._start_thread(
                    self._poll_loop, args=(db, syms),
                    name=f"poll-{db.__class__.__name__}",
                )

        # 5. 健康检查（K 线缺口回填）
        self._start_thread(
            self._health_loop, args=(syms, health_check_interval),
            name="health-check",
        )

        n_ws = len(spot_streams) + len(futures_streams)
        n_poll = sum(1 for db in self.databases if db.POLL_INTERVAL > 0)
        logger.info("[MarketData] 已启动: %d 个 WS 流, %d 个轮询, %d 个 symbol",
                     n_ws, n_poll, len(syms))

    def stop_collecting(self):
        """停止所有采集线程。"""
        self._stop_event.set()
        for ws in (self._spot_ws, self._futures_ws):
            if ws:
                try:
                    ws.close()
                except Exception:
                    pass
        for t in self._threads:
            t.join(timeout=10)
        self._threads.clear()
        logger.info("[MarketData] 已停止")

    # ------ 内部：线程管理 ------

    def _start_thread(self, target, args=(), name=""):
        t = threading.Thread(target=target, args=args, daemon=True, name=name)
        t.start()
        self._threads.append(t)

    # ------ 内部：WS 运行循环 ------

    def _run_ws(self, base_url: str, streams: List[str],
                dbs: List[Database], name: str):
        """通用 WS 重连循环：连接 → 分发消息 → 断线重连。"""
        url = f"{base_url}?streams={'/'.join(streams)}"
        reconnect_delay = 5

        def on_message(ws, msg):
            try:
                data = json.loads(msg)
                if "data" in data:
                    data = data["data"]
                for db in dbs:
                    try:
                        db.handle_ws(data)
                    except Exception as e:
                        logger.error("[%s-WS] %s 处理错误: %s",
                                     name, db.__class__.__name__, e)
                if data.get("e") == "kline" and data.get("k", {}).get("x"):
                    sym = data["k"]["s"].upper()
                    bars = self.query_last(sym, limit=1)
                    if bars:
                        self._log_bar(bars[0])
            except Exception as e:
                logger.error("[%s-WS] JSON 解析错误: %s", name, e)

        def on_open(ws):
            nonlocal reconnect_delay
            reconnect_delay = 5
            logger.info("[%s-WS] 已连接 (%d 个流)", name, len(streams))

        while not self._stop_event.is_set():
            try:
                ws_app = _ws_module.WebSocketApp(
                    url,
                    on_message=on_message,
                    on_error=lambda ws, e: logger.error("[%s-WS] 错误: %s", name, e),
                    on_close=lambda ws, *a, **kw: logger.warning("[%s-WS] 断开", name),
                    on_open=on_open,
                )
                if name == "Spot":
                    self._spot_ws = ws_app
                else:
                    self._futures_ws = ws_app

                ws_app.run_forever(ping_interval=30, ping_timeout=10)

                if self._stop_event.is_set():
                    break
                logger.warning("[%s-WS] 断开，%ds 后重连", name, reconnect_delay)
                self._stop_event.wait(timeout=reconnect_delay)
                reconnect_delay = min(reconnect_delay * 2, 300)
            except Exception as e:
                logger.error("[%s-WS] 意外错误: %s", name, e)
                if self._stop_event.is_set():
                    break
                self._stop_event.wait(timeout=reconnect_delay)
                reconnect_delay = min(reconnect_delay * 2, 300)

    # ------ 内部：REST 轮询 ------

    def _poll_loop(self, db: Database, symbols: List[str]):
        cls_name = db.__class__.__name__
        while not self._stop_event.is_set():
            try:
                db.poll(symbols)
            except Exception as e:
                logger.error("[Poll-%s] 错误: %s", cls_name, e)
            self._stop_event.wait(timeout=db.POLL_INTERVAL)

    # ------ 内部：健康检查 ------

    def _health_loop(self, symbols: List[str], interval: int):
        while not self._stop_event.is_set():
            try:
                self.ohlcv.backfill(symbols)
            except Exception as e:
                logger.error("[HealthCheck] K 线回填失败: %s", e)
            self._stop_event.wait(timeout=interval)
            if self._stop_event.is_set():
                break

    # ------ 内部：enriched bar 日志 ------

    @staticmethod
    def _log_bar(bar: dict):
        def _f(v, fmt=".2f"):
            return f"{v:{fmt}}" if v is not None else "—"

        sym = bar.get("symbol", "?")
        ts = bar.get("timestamp", "?")
        K, V = 26, 30
        W = K + V + 2  # inner width = "│ " + key + value + " │"
        sep = "─" * W

        def row(key, val):
            return f"│ {key:<{K}}{val:>{V}} │"

        title = f"{sym}  {ts}"
        lines = [
            f"┌{sep}┐",
            f"│ {title:<{W - 2}} │",
            f"├{sep}┤",
            row("open",                 _f(bar.get("open"))),
            row("high",                 _f(bar.get("high"))),
            row("low",                  _f(bar.get("low"))),
            row("close",                _f(bar.get("close"))),
            row("volume",               _f(bar.get("volume"), ".3f")),
            f"├{sep}┤",
            row("funding_rate",         _f(bar.get("funding_rate"), ".6f")),
            row("index_price",          _f(bar.get("index_price"))),
            row("mark_price",           _f(bar.get("mark_price"))),
            row("basis",                _f(bar.get("basis"), ".8f")),
            row("basis_rate",           _f(bar.get("basis_rate"), ".8f")),
            f"├{sep}┤",
            row("open_interest",        _f(bar.get("open_interest"), ".3f")),
            row("open_interest_value",  _f(bar.get("open_interest_value"), ".2f")),
            f"├{sep}┤",
            row("long_short_ratio",     _f(bar.get("long_short_ratio"), ".4f")),
            row("long_account",         _f(bar.get("long_account"), ".4f")),
            row("short_account",        _f(bar.get("short_account"), ".4f")),
            f"├{sep}┤",
            row("taker_buy_sell_ratio", _f(bar.get("taker_buy_sell_ratio"), ".4f")),
            row("taker_buy_vol",        _f(bar.get("taker_buy_vol"), ".3f")),
            row("taker_sell_vol",       _f(bar.get("taker_sell_vol"), ".3f")),
            f"├{sep}┤",
            row("liq_long_usd",         _f(bar.get("liq_long_usd"), ".2f")),
            row("liq_short_usd",        _f(bar.get("liq_short_usd"), ".2f")),
            f"└{sep}┘",
        ]
        logger.info("[MarketData]\n%s", "\n".join(lines))

    # ------------------------------------------------------------------
    # 代理方法（保持与外部代码兼容）
    # ------------------------------------------------------------------

    def upsert_bars(self, symbol: str, bars: List[dict]):
        self.ohlcv.upsert(symbol, bars)

    def get_latest_timestamp(self, symbol: str) -> Optional[str]:
        return self.ohlcv.get_latest_timestamp(symbol)

    def upsert_funding_rates(self, symbol: str, records: List[dict]):
        self.mark_price.upsert(symbol, records)

    def get_funding_rate_at(self, symbol: str, timestamp: str) -> Optional[float]:
        return self.mark_price.get_at(symbol, timestamp)

    def get_next_funding_rate(self, symbol: str, timestamp: str) -> Optional[float]:
        return self.mark_price.get_next(symbol, timestamp)

    def get_latest_funding_time(self, symbol: str) -> Optional[str]:
        return self.mark_price.get_latest_time(symbol)

    def download_funding_rates(self, symbol: str, start: datetime, end: datetime,
                               batch_size: int = 1000) -> int:
        return self.mark_price.download(symbol, start, end, batch_size=batch_size)

    def upsert_open_interest(self, symbol: str, records: List[dict]):
        self.oi.upsert(symbol, records)

    def get_open_interest_at(self, symbol: str, timestamp: str) -> Optional[dict]:
        return self.oi.get_at(symbol, timestamp)

    def download_klines(self, symbol: str, start: datetime, end: datetime,
                        interval: str = "1m", batch_size: int = 1000) -> int:
        return self.ohlcv.download(symbol, start, end, interval=interval, batch_size=batch_size)
