"""
Binance API - Pydantic models and enums

Shared by binance_client (order requests) and binance_app (API schemas).
与 database 5 张表对应：ohlcv, trade_log, positions, strategy_decisions, executed_trades.
"""

from enum import Enum
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


# ===========================================================================
# OHLCV
# ===========================================================================

class OHLCVRecord(BaseModel):
    """Single OHLCV bar."""
    symbol: str
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float


class OHLCVResponse(BaseModel):
    """Response for OHLCV query."""
    symbol: str
    interval: str
    count: int
    data: List[OHLCVRecord]


# ===========================================================================
# 2. trade_log - 策略行为表
# ===========================================================================

class TradeLogRecord(BaseModel):
    """策略行为：每个 tick 的 BUY/SELL/HOLD/CLOSE。"""
    id: Optional[int] = None
    timestamp: str = Field(..., description="UTC 时间")
    symbol: str = Field(..., description="交易对")
    signal: str = Field(..., description="BUY / SELL / HOLD / CLOSE")
    mark_price: float = Field(default=0.0, description="当时标记价")
    strategy_name: str = Field(default="", description="策略名称")
    quantity: float = Field(default=0.0, description="拟下单数量")
    order_id: Optional[int] = Field(None, description="若已下单则关联订单 ID")
    note: str = Field(default="", description="备注")


# ===========================================================================
# 3. positions - 仓位快照表
# ===========================================================================

class PositionSnapshot(BaseModel):
    """仓位快照：Binance 前端展示的仓位信息。"""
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
    margin_type: str = Field(default="CROSSED", description="CROSSED / ISOLATED")


# ===========================================================================
# 4. strategy_decisions - LLM 路由决策
# ===========================================================================

class StrategyDecisionRecord(BaseModel):
    """策略决策记录：平铺结构，所有字段直接对应数据库列。"""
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


# ===========================================================================
# 5. executed_trades - 成交记录
# ===========================================================================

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
    """TP/SL input mode – matches Binance app settings."""
    PRICE = "PRICE"  # absolute trigger price
    ROI = "ROI"      # return-on-investment percentage (uses leverage)
    PNL = "PNL"      # profit / loss in USDT


class FuturesOrderWithTPSLRequest(BaseModel):
    """Place a main order with optional Take-Profit and Stop-Loss in one call."""
    symbol: str = Field(..., description="Trading pair, e.g. BTCUSDT")
    side: OrderSide = Field(..., description="BUY or SELL")
    order_type: OrderType = Field(OrderType.MARKET, alias="type", description="Main order type")
    quantity: float = Field(..., description="Order quantity (base asset)")
    price: Optional[float] = Field(None, description="Limit price (for LIMIT main order)")
    time_in_force: Optional[str] = Field(None, description="GTC, IOC, FOK (for LIMIT main order)")
    position_side: PositionSide = Field(PositionSide.BOTH, description="Position side for hedge mode")
    reduce_only: Optional[bool] = Field(None, description="Reduce-only flag (close position)")
    tp_sl_mode: TPSLMode = Field(TPSLMode.ROI, description="PRICE / ROI / PNL (default: ROI)")
    take_profit: Optional[float] = Field(None, description="TP value")
    stop_loss: Optional[float] = Field(None, description="SL value")

    class Config:
        populate_by_name = True


class TradeRecord(BaseModel):
    """成交记录 (executed_trades)：订单成交后的明细，用于 Trade History / PnL 统计。"""
    id: Optional[int] = None
    timestamp: str = Field(..., description="成交时间 (UTC)")
    symbol: str = Field(..., description="交易对")
    side: str = Field(..., description="BUY / SELL")
    signal: str = Field(default="", description="策略信号: BUY / SELL / CLOSE")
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
    exit_price: Optional[float] = Field(None, description="离场价（平仓时）")
    realized_pnl: Optional[float] = Field(None, description="已实现盈亏 (USDT)")
    pnl_pct: Optional[float] = Field(None, description="收益率 (%)")
    fee: float = Field(default=0.0, description="预估手续费 (USDT)")
    strategy_name: str = Field(default="", description="策略名称")
    order_id: Optional[int] = Field(None, description="Binance 订单 ID")
    status: str = Field(default="", description="订单状态")
    note: str = Field(default="", description="备注")


class TradeStatsResponse(BaseModel):
    """交易统计汇总。"""
    total_trades: int = Field(description="总交易次数")
    buy_count: int = Field(description="买入次数")
    sell_count: int = Field(description="卖出次数")
    close_count: int = Field(description="平仓次数")
    total_pnl: float = Field(description="总已实现盈亏 (USDT)")
    win_count: int = Field(description="盈利次数")
    loss_count: int = Field(description="亏损次数")
    win_rate: float = Field(description="胜率 (%)")
    avg_pnl: float = Field(description="平均每笔盈亏 (USDT)")
    max_win: float = Field(description="单笔最大盈利 (USDT)")
    max_loss: float = Field(description="单笔最大亏损 (USDT)")
    total_fee: float = Field(description="总手续费 (USDT)")
    net_pnl: float = Field(description="净盈亏 (扣手续费)")


# ===========================================================================
# Session registration (multi-session support)
# ===========================================================================

class SessionRegisterRequest(BaseModel):
    """Register a new trading session."""
    session_id: str = Field(..., description="Unique session identifier (e.g. Langflow session_id)")
    mode: Literal["online", "sim"] = Field(..., description="Trading mode")
    api_key: Optional[str] = Field(None, description="Binance API key (required for online)")
    api_secret: Optional[str] = Field(None, description="Binance API secret (required for online)")
    initial_balance: float = Field(10000.0, description="Initial balance for sim mode (USDT)")
    symbols: Optional[List[str]] = Field(None, description="Symbols to trade (uses app default if not set)")
