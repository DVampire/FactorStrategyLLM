import sqlite3
from datetime import datetime, timezone, timedelta
from enum import Enum
from typing import Callable, ContextManager, List, Literal, Optional
import time
import json
import urllib.request

from pydantic import BaseModel, Field

from src.logger import logger


# ======================================================================
# Pydantic Models & Enums
# ======================================================================

# ---------- OHLCV ----------

class OHLCVRecord(BaseModel):
    symbol: str
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float


class OHLCVResponse(BaseModel):
    symbol: str
    interval: str
    count: int
    data: List[OHLCVRecord]


# ---------- trade_log ----------

class TradeLogRecord(BaseModel):
    id: Optional[int] = None
    timestamp: str = Field(..., description="UTC 时间")
    symbol: str = Field(..., description="交易对")
    signal: str = Field(..., description="BUY / SELL / HOLD / CLOSE")
    mark_price: float = Field(default=0.0, description="当时标记价")
    strategy_name: str = Field(default="", description="策略名称")
    quantity: float = Field(default=0.0, description="拟下单数量")
    order_id: Optional[int] = Field(None, description="关联订单 ID")
    note: str = Field(default="", description="备注")


# ---------- positions ----------

class PositionSnapshot(BaseModel):
    id: Optional[int] = None
    timestamp: str = Field(..., description="UTC 时间")
    symbol: str = Field(..., description="交易对")
    size: float = Field(..., description="仓位数量，正=多负=空")
    entry_price: float = Field(default=0.0, description="入场价")
    break_even_price: float = Field(default=0.0, description="breakeven 价")
    mark_price: float = Field(default=0.0, description="标记价")
    liq_price: float = Field(default=0.0, description="强平价")
    margin_ratio: float = Field(default=0.0, description="保证金率")
    margin: float = Field(default=0.0, description="保证金 (USDT)")
    pnl: float = Field(default=0.0, description="未实现盈亏")
    pnl_roi_pct: float = Field(default=0.0, description="收益率 %")
    est_funding_fee: float = Field(default=0.0, description="预估资金费")
    take_profit: Optional[float] = Field(None, description="止盈价")
    stop_loss: Optional[float] = Field(None, description="止损价")
    leverage: int = Field(default=1, description="杠杆")
    margin_type: str = Field(default="ISOLATED", description="ISOLATED / CROSSED")


# ---------- strategy_decisions ----------

class StrategyDecisionRecord(BaseModel):
    id: Optional[int] = None
    timestamp: str = Field(..., description="UTC 时间")
    symbol: str = Field(default="", description="交易对")
    selected_strategy: str = Field(default="", description="选中的子策略名")
    signal: str = Field(default="", description="信号: BUY / SELL / CLOSE / HOLD")
    price: float = Field(default=0, description="当前价格")
    current_pos: float = Field(default=0, description="当前仓位")
    equity: float = Field(default=0, description="权益")
    atr: float = Field(default=0, description="ATR")
    leverage: int = Field(default=1, description="杠杆")
    quantity: float = Field(default=0, description="下单数量")
    notional: float = Field(default=0, description="名义价值")
    take_profit: Optional[float] = Field(default=None, description="止盈价")
    stop_loss: Optional[float] = Field(default=None, description="止损价")
    score: float = Field(default=0, description="策略评分")
    hold_bars: int = Field(default=0, description="持仓 bars")
    cooldown: int = Field(default=0, description="冷却剩余")
    consecutive_losses: int = Field(default=0, description="连续亏损次数")
    status: str = Field(default="", description="状态")
    note: str = Field(default="", description="备注")
    reasoning: str = Field(default="", description="决策理由")
    agent_active_strategy: str = Field(default="", description="Agent 当前激活子策略")
    agent_reasoning: str = Field(default="", description="Agent 选择理由")
    agent_hold_bars_remaining: int = Field(default=0, description="Agent 剩余持仓 bars")
    agent_period_pnl_pct: float = Field(default=0, description="Agent 周期 PnL%")
    agent_period_trades: int = Field(default=0, description="Agent 周期交易数")
    agent_pending_switch: int = Field(default=0, description="Agent 是否待切换")


# ---------- executed_trades ----------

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
    PRICE = "PRICE"
    ROI = "ROI"
    PNL = "PNL"


class FuturesOrderWithTPSLRequest(BaseModel):
    symbol: str = Field(..., description="Trading pair, e.g. BTCUSDT")
    side: OrderSide = Field(..., description="BUY or SELL")
    order_type: OrderType = Field(OrderType.MARKET, alias="type", description="Main order type")
    quantity: float = Field(..., description="Order quantity (base asset)")
    price: Optional[float] = Field(None, description="Limit price (for LIMIT main order)")
    time_in_force: Optional[str] = Field(None, description="GTC, IOC, FOK")
    position_side: PositionSide = Field(PositionSide.BOTH, description="Position side for hedge mode")
    reduce_only: Optional[bool] = Field(None, description="Reduce-only flag")
    leverage: Optional[int] = Field(None, ge=1, le=125, description="Leverage (1-125), auto-set before order")
    margin_type: Optional[str] = Field("ISOLATED", description="ISOLATED or CROSSED, auto-set before order")
    tp_sl_mode: TPSLMode = Field(TPSLMode.PRICE, description="PRICE / ROI / PNL")
    take_profit: Optional[float] = Field(None, description="TP value")
    stop_loss: Optional[float] = Field(None, description="SL value")
    signal: Optional[str] = Field(None, description="策略信号名称 (LONG / SHORT / CLOSE / HOLD)")

    class Config:
        populate_by_name = True


class TradeRecord(BaseModel):
    id: Optional[int] = None
    timestamp: str = Field(..., description="成交时间 (UTC)")
    symbol: str = Field(..., description="交易对")
    side: str = Field(..., description="BUY / SELL")
    signal: str = Field(default="", description="策略信号")
    order_type: str = Field(default="MARKET", description="订单类型")
    quantity: float = Field(..., description="成交数量")
    price: float = Field(default=0.0, description="成交价")
    leverage: int = Field(default=1, description="杠杆")
    notional: float = Field(default=0.0, description="名义价值 (USDT)")
    take_profit: Optional[float] = Field(None, description="止盈价")
    stop_loss: Optional[float] = Field(None, description="止损价")
    position_before: float = Field(default=0.0, description="下单前仓位")
    position_after: float = Field(default=0.0, description="下单后仓位")
    entry_price: Optional[float] = Field(None, description="入场价")
    exit_price: Optional[float] = Field(None, description="离场价")
    realized_pnl: Optional[float] = Field(None, description="已实现盈亏 (USDT)")
    pnl_pct: Optional[float] = Field(None, description="收益率 (%)")
    fee: float = Field(default=0.0, description="手续费 (USDT)")
    strategy_name: str = Field(default="", description="策略名称")
    order_id: Optional[int] = Field(None, description="Binance 订单 ID")
    status: str = Field(default="", description="订单状态")
    note: str = Field(default="", description="备注")


class TradeStatsResponse(BaseModel):
    total_trades: int
    buy_count: int
    sell_count: int
    close_count: int
    total_pnl: float
    win_count: int
    loss_count: int
    win_rate: float
    avg_pnl: float
    max_win: float
    max_loss: float
    total_fee: float
    net_pnl: float


# ---------- Session ----------

class SessionRegisterRequest(BaseModel):
    session_id: str = Field(..., description="Unique session identifier")
    mode: Literal["online", "sim"] = Field(..., description="Trading mode")
    api_key: Optional[str] = Field(None, description="Binance API key (required for online)")
    api_secret: Optional[str] = Field(None, description="Binance API secret (required for online)")
    initial_balance: float = Field(10000.0, description="Initial balance for sim mode (USDT)")
    symbols: Optional[List[str]] = Field(None, description="Symbols to trade")

class Database:
    """Database 基类，持有共享的 _connect 上下文管理器。

    子类可同时实现:
      - 存储接口: create_table / upsert / query / download / attach
      - 采集接口: streams / handle_ws / backfill / poll (用于实时数据推送)
    """

    WS_TYPE: str = ""       # "spot" | "futures" | ""（仅 REST 轮询）
    POLL_INTERVAL: int = 0  # 轮询间隔秒数，0 = 不轮询

    def __init__(self, connect: Callable[[], ContextManager]):
        self._connect = connect

    def create_table(self, conn: sqlite3.Connection):
        raise NotImplementedError

    def attach(self, symbol: str, bars: List[dict]):
        """将数据附加到 bars 上（enrich），子类可重写。"""
        pass

    # ------------------------------------------------------------------
    # 采集器接口（子类按需重写）
    # ------------------------------------------------------------------

    def streams(self, symbols: List[str]) -> List[str]:
        """返回要订阅的 WS stream 名列表。"""
        return []

    def handle_ws(self, data: dict):
        """处理一条 WS 推送消息。"""

    def backfill(self, symbols: List[str]):
        """启动时回填历史缺失数据。"""

    def poll(self, symbols: List[str]):
        """REST 轮询一次最新数据。"""

    # ------------------------------------------------------------------
    # 通用工具
    # ------------------------------------------------------------------

    @staticmethod
    def _build_where(clauses: List[str]) -> str:
        """根据条件列表构建 WHERE 子句。"""
        return ("WHERE " + " AND ".join(clauses)) if clauses else ""

    def _generic_insert(self, table: str, allowed_cols: List[str],
                        record: dict) -> int:
        """通用 INSERT 方法，自动过滤 record 中的有效列。"""
        cols = [c for c in allowed_cols if c in record]
        placeholders = ", ".join(f":{c}" for c in cols)
        col_names = ", ".join(cols)
        with self._connect() as conn:
            cur = conn.execute(
                f"INSERT INTO {table} ({col_names}) VALUES ({placeholders})",
                {c: record[c] for c in cols},
            )
            conn.commit()
            return cur.lastrowid  # type: ignore[return-value]

    # Binance 公开接口可接受的 User-Agent（模拟主流 SDK 风格，避免裸 Python 被 418 拦截）
    _UA = "Mozilla/5.0 (compatible; BinanceClient/1.0; +https://github.com/binance)"

    @staticmethod
    def _http_get(url: str, timeout: int = 15,
                  retries: int = 3, backoff: float = 2.0):
        """带 User-Agent + 指数退避重试的 GET 请求。

        Binance 返回 418（IP 限速）或 429（频率超限）时自动等待后重试。
        """
        req = urllib.request.Request(url, headers={"User-Agent": Database._UA})
        last_exc: Exception = RuntimeError("no attempt")
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as e:
                last_exc = e
                if e.code in (418, 429):
                    wait = backoff * (2 ** attempt)
                    logger.warning(
                        "[Database] HTTP %d 限速，%.1fs 后重试 (attempt %d/%d): %s",
                        e.code, wait, attempt + 1, retries, url,
                    )
                    time.sleep(wait)
                else:
                    logger.error("[Database] HTTP %d: %s", e.code, url)
                    break
            except Exception as e:
                last_exc = e
                logger.error("[Database] 请求失败: %s — %s", e, url)
                break
        logger.error("[Database] 放弃请求 (最终错误: %s): %s", last_exc, url)
        return None

    @staticmethod
    def _rest_get(url: str, timeout: int = 15):
        """通用 REST GET 请求，返回解析后的 JSON 或 None。"""
        return Database._http_get(url, timeout=timeout)

    @staticmethod
    def _ts_ms_to_str(ms: int) -> str:
        """毫秒时间戳 → UTC 字符串。"""
        return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    def _backward_fill(
        self,
        bars: List[dict],
        symbol: str,
        sql: str,
        fields: List[str],
    ):
        """通用 backward-fill：对每个 bar，取最近一条 timestamp <= bar_ts 的记录。

        Args:
            bars:   bar 列表（就地修改）。
            symbol: 交易对。
            sql:    SELECT 查询，返回 (timestamp, val1, val2, ...)，
                    需有两个 ? 占位符：symbol 和 end_ts。
            fields: 要设置到 bar 上的字段名（对应 SELECT 列顺序，跳过 timestamp）。
        """
        sym = symbol.upper()
        end_ts = bars[-1]["timestamp"]

        with self._connect() as conn:
            cur = conn.execute(sql, (sym, end_ts))
            records = [tuple(row) for row in cur.fetchall()]

        num_vals = len(fields)

        if not records:
            for bar in bars:
                for f in fields:
                    bar[f] = None
            return

        idx = 0
        n = len(records)
        last_vals = [None] * num_vals
        for bar in bars:
            ts = bar["timestamp"]
            while idx < n - 1 and records[idx + 1][0] <= ts:
                idx += 1
            if records[idx][0] <= ts:
                last_vals = [float(records[idx][i + 1]) for i in range(num_vals)]
            for i, f in enumerate(fields):
                bar[f] = last_vals[i]

    @staticmethod
    def _download_futures_hist(
        endpoint: str,
        symbol: str,
        start: datetime,
        end: datetime,
        period: str = "5m",
        batch_size: int = 500,
    ) -> list:
        """通用分页下载器，适用于所有 /futures/data/* 接口。

        这些接口共享相同参数格式：symbol, period, startTime, endTime, limit，
        返回 JSON 数组，每条记录含 timestamp 字段（毫秒）。
        Binance 限制最多回溯 ~30 天。

        返回原始 JSON dict 列表。
        """
        sym = symbol.upper()
        max_lookback = datetime.now(tz=timezone.utc) - timedelta(days=29)
        effective_start = max(start, max_lookback)
        if effective_start > end:
            return []

        start_ms = int(effective_start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)
        current_start = start_ms
        all_records: list = []

        while current_start <= end_ms:
            url = (
                f"https://fapi.binance.com{endpoint}"
                f"?symbol={sym}&period={period}"
                f"&startTime={current_start}&endTime={end_ms}"
                f"&limit={batch_size}"
            )
            raw = Database._http_get(url)
            if not raw:
                break

            all_records.extend(raw)

            last_ms = int(raw[-1]["timestamp"])
            if last_ms <= current_start or len(raw) < batch_size:
                break
            current_start = last_ms + 1
            time.sleep(0.3)  # 300ms 间隔，避免触发 Binance 频率限制

        return all_records