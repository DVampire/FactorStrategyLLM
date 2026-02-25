"""
动量突破策略 (Momentum Breakout) — v3
适用市场：Binance USDT-M 永续合约（默认 BTCUSDT）

═══════════════════════════════════════════════════════════════════════
整体流水线
═══════════════════════════════════════════════════════════════════════
  FeatureEngine → EnterController → ExitController → PositionSizer → OrderRouter

  · FeatureEngine    提取 BB / MACD / ADX / ATR / EMA / OBV / RSI / MFI / ROC 等指标，
                     计算 Keltner Channel Squeeze 状态
  · EnterController  前置硬性门控（BB 突破 + KC Squeeze + ATR + EMA 趋势）+
                     多因子评分系统（≥ 3.5 分方可入场）
  · ExitController   两阶段退出（追踪止损 / 固定 TP+SL）+ 最大持仓时间 + 风控状态管理
  · PositionSizer    按 risk_per_trade / ATR 止损距离计算下单数量
  · OrderRouter      信号合并、附加 TP/SL 条件单、构建最终订单

═══════════════════════════════════════════════════════════════════════
入场逻辑
═══════════════════════════════════════════════════════════════════════

  前置硬性条件（必须全部通过）:
    1. BB 外轨突破（price > BB_upper 或 price < BB_lower）
    2. KC-BB Squeeze 在最近 3 bar 内发生过
    3. ATR ≥ ATR_MA × 0.85 且 ATR 正在扩张（squeeze 释放阶段）
    4. ATR 绝对值在 [atr_entry_min, atr_entry_max] 区间内
    5. BB 突破新鲜度（最近 N bar 内价格曾在 BB 内部）
    6. BB 超涨/超跌过滤（偏离 BB 外轨 ≤ bb_extension_max × ATR）
    7. 不追价过滤（偏离 EMA50 ≤ max_chase_pct）
    8. EMA50/200 双均线方向与入场方向一致

  评分（需 ≥ 3.5 分，满分 5.0）:
    - BB 突破确认                             → 1.0 分
    - 成交量 > 1.5× 均值                      → 0.5 分
    - OBV 斜率方向一致                         → 0.5 分
    - MACD 柱状图方向一致且递增               → 1.0 分
    - RSI > 55 (做多) / < 45 (做空)           → 0.5 分
    - ROC(5) > 0.4%（p93-p95 级别动量）       → 0.5 分
    - MFI > 50 (做多) / < 50 (做空)           → 0.5 分
    - ADX > 20 + DI 方向一致                  → 0.5 分

═══════════════════════════════════════════════════════════════════════
出场逻辑（两种模式可选）
═══════════════════════════════════════════════════════════════════════

  模式 A — 固定 TP+SL（默认，use_trailing_stop_mode=False）:
    · SL = 1.5× ATR，TP = 3.0× ATR → R:R = 2.0
    · 由交易所条件单（STOP_MARKET / TAKE_PROFIT_MARKET）执行

  模式 B — 策略层追踪止损（use_trailing_stop_mode=True）:
    · Phase 1: 等待盈利 ≥ 2.0× ATR 激活追踪
    · Phase 2: 追踪最高/最低价，回撤 1.2× ATR 即止盈
    · 保底 TP: 4× ATR（极端跳空保护）

  通用:
    · 最大持仓 120 bar（2 小时）→ 强制平仓

═══════════════════════════════════════════════════════════════════════
风控
═══════════════════════════════════════════════════════════════════════
  · 亏损冷却 20 bar / 盈利冷却 8 bar
  · 连续 2 次亏损 → 暂停 200 bar（3.3 小时）
  · close_then_wait 反向冷却 60 bar
  · long_only 模式（默认开启）：禁用所有空头信号
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import Field

from src.strategy.types import Strategy
from src.factor import factor_manager
from src.strategy.futures._utils import (
    PRICE_COL, VOL_COL, DEFAULT_TAKER_FEE, safe_float,
    calc_position_size, build_order, compute_trailing_stop, build_factors_json,
)


# ===========================================================================
# TradeState — 交易状态跟踪
# ===========================================================================

@dataclass
class TradeState:
    """跟踪当前交易的实时状态。"""
    hold_bars:         int             = 0
    last_side:         int             = 0
    cooldown_remaining: int            = 0
    consecutive_losses: int            = 0
    loss_pause_bars:   int             = 0
    last_position:     float           = 0.0
    entry_price:       Optional[float] = None
    best_price:        Optional[float] = None
    trailing_active:   bool            = False
    reverse_cooldown:  int             = 0
    tpsl_closed:       bool            = False


# ===========================================================================
# FeatureEngine — 指标提取
# ===========================================================================

class FeatureEngine:
    """从 DataFrame 提取 BB / MACD / ADX / ATR / EMA / OBV / RSI / MFI / ROC，
    并计算 Keltner Channel Squeeze 状态。"""

    def __init__(self, cfg: Any) -> None:
        self._c = cfg

    def __call__(self, df: pd.DataFrame, info: Dict) -> Tuple[pd.DataFrame, Dict]:
        c = self._c

        def _last(col: str, default: float = float("nan")) -> float:
            if col not in df.columns:
                return default
            try:
                v = df[col].iloc[-1]
                return float(v) if v is not None and not pd.isna(v) else default
            except (TypeError, ValueError, IndexError):
                return default

        def _prev(col: str, default: float = float("nan")) -> float:
            if col not in df.columns or len(df) < 2:
                return default
            try:
                v = df[col].iloc[-2]
                return float(v) if v is not None and not pd.isna(v) else default
            except (TypeError, ValueError, IndexError):
                return default

        price = float(df[PRICE_COL].iloc[-1])
        atr = _last(f"atr_{c.atr_period}")

        # OBV 斜率方向（比 SMA 均值更灵敏）
        obv_bull = obv_bear = False
        if "obv" in df.columns and len(df) > c.obv_slope_period:
            obv_now = _last("obv", 0.0)
            n = min(c.obv_slope_period, len(df) - 1)
            obv_prev = safe_float(df["obv"].iloc[-n - 1])
            obv_bull = obv_now > obv_prev
            obv_bear = obv_now < obv_prev

        # KC-BB Squeeze 状态序列
        bb_mid_col = f"bb_middle_{c.bb_period}"
        had_recent_squeeze = False
        if bb_mid_col in df.columns and len(df) >= c.squeeze_recent_bars + 1:
            bb_upper_s = df[f"bb_upper_{c.bb_period}"]
            bb_lower_s = df[f"bb_lower_{c.bb_period}"]
            bb_mid_s = df[bb_mid_col]
            atr_s = df[f"atr_{c.atr_period}"]
            kc_upper_s = bb_mid_s + c.kc_atr_mult * atr_s
            kc_lower_s = bb_mid_s - c.kc_atr_mult * atr_s
            squeeze_s = (bb_upper_s < kc_upper_s) & (bb_lower_s > kc_lower_s)
            recent_n = min(c.squeeze_recent_bars, len(squeeze_s))
            had_recent_squeeze = bool(squeeze_s.iloc[-recent_n:].any())

        # ROC → price_change_pct
        roc_val = _last(f"roc_{c.roc_period}", 1.0)
        price_change_pct = (1.0 - roc_val) * 100 if roc_val > 0 else 0.0

        info["features"] = {
            "price":           price,
            "atr":             atr,
            "atr_prev":        _prev(f"atr_{c.atr_period}"),
            "bb_upper":        _last(f"bb_upper_{c.bb_period}"),
            "bb_lower":        _last(f"bb_lower_{c.bb_period}"),
            "macd_hist":       _last("macd_hist", 0.0),
            "macd_hist_prev":  _prev("macd_hist", 0.0),
            "adx":             _last(f"adx_{c.adx_period}", 15.0),
            "plus_di":         _last(f"plus_di_{c.adx_period}", 0.0),
            "minus_di":        _last(f"minus_di_{c.adx_period}", 0.0),
            "rsi":             _last(f"rsi_{c.rsi_period}", 50.0),
            "mfi":             _last(f"mfi_{c.mfi_period}", 50.0),
            "obv_bull":        obv_bull,
            "obv_bear":        obv_bear,
            "ema_slow":        _last(f"ema_{c.ema_trend_period}", 0.0),
            "ema_fast":        _last(f"ema_{c.ema_fast_period}", 0.0),
            "price_change_pct": price_change_pct,
            "had_recent_squeeze": had_recent_squeeze,
        }
        return df, info


# ===========================================================================
# EnterController — 入场信号
# ===========================================================================

class EnterController:
    """
    动量突破入场系统。

    流程：
      § 1  守卫检查   — 冷却 / 暂停 / 已持仓 / 反向冷却
      § 2  门控检查   — ATR 活跃度 / ATR 绝对值窗口 / KC-BB Squeeze / BB 突破 /
                        BB 新鲜度 / BB 超涨超跌 / 不追价
      § 3  多因子评分 — 8 项因子累加（满分 5.0）
      § 4  EMA 趋势过滤 + 方向确认
    """

    def __init__(self, cfg: Any) -> None:
        self._c = cfg

    def __call__(self, df: pd.DataFrame, info: Dict) -> Tuple[pd.DataFrame, Dict]:
        c = self._c
        ft = info["features"]
        ts: TradeState = info["trade_state"]

        info["signal_direction"] = 0
        info["entry_score"] = None

        # ══════════════════════════════════════════════════════════════
        # § 1  守卫检查
        # ══════════════════════════════════════════════════════════════

        if ts.last_side != 0:
            return df, info

        if ts.reverse_cooldown > 0:
            ts.reverse_cooldown -= 1
            return df, info

        if ts.cooldown_remaining > 0:
            ts.cooldown_remaining -= 1
            return df, info

        if ts.consecutive_losses >= c.max_consecutive_losses:
            ts.loss_pause_bars += 1
            if ts.loss_pause_bars >= c.loss_pause_timeout:
                ts.consecutive_losses = 0
                ts.loss_pause_bars = 0
            else:
                return df, info

        price = ft["price"]
        atr = ft["atr"]
        if price <= 0 or np.isnan(atr):
            return df, info

        # ══════════════════════════════════════════════════════════════
        # § 2  门控检查
        # ══════════════════════════════════════════════════════════════

        # ── ATR 活跃度门控 ────────────────────────────────────────
        if c.atr_filter_enabled and len(df) >= c.atr_filter_period + 1:
            atr_series = df[f"atr_{c.atr_period}"]
            atr_ma = float(atr_series.iloc[-c.atr_filter_period:].mean())
            atr_prev = ft["atr_prev"]
            atr_expanding = atr > atr_prev
            atr_above_floor = atr_ma > 0 and atr >= atr_ma * c.atr_filter_slack
            if not (atr_above_floor and atr_expanding):
                return df, info

        # ── ATR 绝对值窗口 ───────────────────────────────────────
        if c.atr_entry_min > 0 and atr < c.atr_entry_min:
            return df, info
        if c.atr_entry_max > 0 and atr > c.atr_entry_max:
            return df, info

        # ── KC-BB Squeeze ────────────────────────────────────────
        if not ft["had_recent_squeeze"]:
            return df, info

        # ── BB 突破前置条件 ──────────────────────────────────────
        bb_upper = ft["bb_upper"]
        bb_lower = ft["bb_lower"]
        bb_bull_break = price > bb_upper
        bb_bear_break = price < bb_lower
        if not bb_bull_break and not bb_bear_break:
            return df, info

        # ── BB 突破新鲜度 ────────────────────────────────────────
        if c.bb_freshness_bars > 0 and len(df) > c.bb_freshness_bars + 1:
            n = min(c.bb_freshness_bars, len(df) - 1)
            prev_close = df[PRICE_COL].iloc[-n - 1:-1]
            prev_upper = df[f"bb_upper_{c.bb_period}"].iloc[-n - 1:-1]
            prev_lower = df[f"bb_lower_{c.bb_period}"].iloc[-n - 1:-1]
            was_inside = ((prev_close <= prev_upper) & (prev_close >= prev_lower)).any()
            if not was_inside:
                return df, info

        # ── BB 超涨/超跌过滤 ────────────────────────────────────
        if c.bb_extension_max > 0 and atr > 0:
            if bb_bull_break and price > bb_upper + c.bb_extension_max * atr:
                return df, info
            if bb_bear_break and price < bb_lower - c.bb_extension_max * atr:
                return df, info

        # ── 不追价过滤 ──────────────────────────────────────────
        ema_fast = ft["ema_fast"]
        if c.use_no_chase_filter and ema_fast > 0:
            if bb_bull_break:
                chase = (price - ema_fast) / ema_fast
                if chase > c.max_chase_pct:
                    return df, info
            if bb_bear_break:
                chase = (ema_fast - price) / ema_fast
                if chase > c.max_chase_pct:
                    return df, info

        # ══════════════════════════════════════════════════════════════
        # § 3  多因子评分（满分 5.0，阈值 min_entry_score）
        # ══════════════════════════════════════════════════════════════

        bull_score = 0.0
        bear_score = 0.0

        # [1] BB 突破（已确认通过前置条件）
        if bb_bull_break:
            bull_score += 1.0
        if bb_bear_break:
            bear_score += 1.0

        # [2] 成交量放大（0.5 分）
        if VOL_COL in df.columns and len(df) > c.vol_lookback + 1:
            volumes = df[VOL_COL].astype(float)
            curr_vol = safe_float(volumes.iloc[-1])
            vol_avg = float(volumes.iloc[-c.vol_lookback - 1:-1].mean())
            if vol_avg > 0 and curr_vol >= vol_avg * c.vol_surge_mult:
                bull_score += 0.5
                bear_score += 0.5

        # [3] OBV 趋势（0.5 分）
        if ft["obv_bull"]:
            bull_score += 0.5
        if ft["obv_bear"]:
            bear_score += 0.5

        # [4] MACD 方向一致且递增（1.0 分）
        macd_hist = ft["macd_hist"]
        macd_hist_prev = ft["macd_hist_prev"]
        if macd_hist > 0 and macd_hist > macd_hist_prev:
            bull_score += 1.0
        if macd_hist < 0 and macd_hist < macd_hist_prev:
            bear_score += 1.0

        # [5] RSI 动量（0.5 分）
        rsi = ft["rsi"]
        if rsi > c.rsi_long_threshold:
            bull_score += 0.5
        if rsi < c.rsi_short_threshold:
            bear_score += 0.5

        # [6] ROC 加速（0.5 分）
        pcp = ft["price_change_pct"]
        if pcp > c.roc_threshold:
            bull_score += 0.5
        if pcp < -c.roc_threshold:
            bear_score += 0.5

        # [7] MFI 资金流向（0.5 分）
        mfi = ft["mfi"]
        if mfi > c.mfi_long_threshold:
            bull_score += 0.5
        if mfi < c.mfi_short_threshold:
            bear_score += 0.5

        # [8] ADX 趋势强度 + DI 方向（0.5 分）
        adx = ft["adx"]
        if adx > c.adx_threshold:
            plus_di = ft["plus_di"]
            minus_di = ft["minus_di"]
            if plus_di > 0 and minus_di > 0:
                if plus_di > minus_di:
                    bull_score += 0.5
                else:
                    bear_score += 0.5

        # ══════════════════════════════════════════════════════════════
        # § 4  EMA 趋势过滤 + 方向确认
        # ══════════════════════════════════════════════════════════════

        ema_slow = ft["ema_slow"]
        htf_bull = ema_fast > 0 and ema_slow > 0 and ema_fast > ema_slow
        htf_bear = ema_fast > 0 and ema_slow > 0 and ema_fast < ema_slow

        if bull_score >= c.min_entry_score:
            if c.ema_trend_filter and ema_slow > 0 and price <= ema_slow:
                pass
            elif c.ema_crossover_filter and ema_fast > 0 and ema_slow > 0 and not htf_bull:
                pass
            else:
                info["signal_direction"] = 1
                info["entry_score"] = float(bull_score)
                return df, info

        if bear_score >= c.min_entry_score and not c.long_only:
            if c.ema_trend_filter and ema_slow > 0 and price >= ema_slow:
                pass
            elif c.ema_crossover_filter and ema_fast > 0 and ema_slow > 0 and not htf_bear:
                pass
            else:
                info["signal_direction"] = -1
                info["entry_score"] = float(bear_score)
                return df, info

        return df, info


# ===========================================================================
# ExitController — 出场信号 + 风控状态管理
# ===========================================================================

class ExitController:
    """
    持仓管理 & 风控:
      1. 最大持仓时间 → 强制平仓
      2. 两阶段追踪止损（use_trailing_stop_mode=True 时）
      3. 保底 TP（跳空等极端情况）
      4. 盈亏推断 → 冷却/暂停状态更新
    """

    def __init__(self, cfg: Any) -> None:
        self._c = cfg

    def update_risk_state(
        self, ts: TradeState, current_pos: float,
        price: float, exit_price: Optional[float] = None,
    ) -> None:
        """推断盈亏并更新风控状态（冷却/连续亏损等）。"""
        c = self._c
        old_exited = (
            (ts.last_position != 0.0 and current_pos == 0.0)
            or (ts.last_position > 0 and current_pos < 0)
            or (ts.last_position < 0 and current_pos > 0)
        )

        if old_exited and ts.entry_price is not None:
            fill = exit_price if exit_price is not None else price
            if ts.last_position > 0:
                pnl = (fill - ts.entry_price) * abs(ts.last_position)
            else:
                pnl = (ts.entry_price - fill) * abs(ts.last_position)

            if pnl < 0:
                ts.consecutive_losses += 1
                ts.cooldown_remaining = c.cooldown_bars
                ts.loss_pause_bars = 0
            else:
                ts.consecutive_losses = 0
                ts.loss_pause_bars = 0
                ts.cooldown_remaining = c.win_cooldown_bars

        if current_pos != 0 and ts.last_position == 0:
            ts.best_price = None
            ts.trailing_active = False
        elif old_exited:
            ts.best_price = None
            ts.entry_price = None
            ts.trailing_active = False

        # 检测 TP/SL 外部平仓
        ts.tpsl_closed = old_exited and ts.last_position != 0.0
        ts.last_position = current_pos

    def __call__(self, df: pd.DataFrame, info: Dict) -> Tuple[pd.DataFrame, Dict]:
        c = self._c
        ts: TradeState = info["trade_state"]
        curr_side = int(info["curr_side"])

        info["exit_signal"] = None

        if curr_side == 0:
            return df, info

        ft = info["features"]
        price = ft["price"]
        atr = ft["atr"]

        # ── 最大持仓 → 平仓 ──────────────────────────────────
        if ts.hold_bars >= c.max_hold_bars:
            info["exit_signal"] = float(-curr_side)
            return df, info

        # ── 两阶段追踪止损（仅 use_trailing_stop_mode=True 时由策略层管理）──
        if c.use_trailing_stop_mode and ts.entry_price is not None and atr > 0:
            if curr_side == 1:
                unrealized = price - ts.entry_price
            else:
                unrealized = ts.entry_price - price

            if not ts.trailing_active:
                if unrealized >= c.trailing_activation * atr:
                    ts.trailing_active = True
                    if ts.best_price is None:
                        ts.best_price = price
                elif unrealized >= c.atr_tp_multiplier * atr:
                    info["exit_signal"] = float(-curr_side)
                    return df, info

            if ts.trailing_active:
                if curr_side == 1:
                    if ts.best_price is None or price > ts.best_price:
                        ts.best_price = price
                    trail_sl = ts.best_price - c.trailing_atr_mult * atr
                    if price <= trail_sl and ts.hold_bars >= c.min_hold_bars:
                        info["exit_signal"] = float(-curr_side)
                else:
                    if ts.best_price is None or price < ts.best_price:
                        ts.best_price = price
                    trail_sl = ts.best_price + c.trailing_atr_mult * atr
                    if price >= trail_sl and ts.hold_bars >= c.min_hold_bars:
                        info["exit_signal"] = float(-curr_side)

        return df, info


# ===========================================================================
# PositionSizer — 仓位计算
# ===========================================================================

class PositionSizer:
    """按 risk_per_trade / ATR 止损距离计算下单数量。"""

    def __init__(self, cfg: Any) -> None:
        self._c = cfg

    def __call__(self, df: pd.DataFrame, info: Dict) -> Tuple[pd.DataFrame, Dict]:
        c = self._c
        equity = float(info.get("equity") or 0.0)
        price = info["features"]["price"]
        atr = info["features"]["atr"]

        sizing = calc_position_size(
            equity=equity, price=price, atr=atr,
            risk_pct=c.risk_per_trade, atr_sl_mult=c.atr_sl_multiplier,
            min_leverage=c.min_leverage, max_leverage=c.max_leverage,
            min_notional_pct=c.min_notional_pct, max_notional_pct=c.max_notional_pct,
            min_quantity=c.min_quantity, quantity_precision=c.quantity_precision,
        )
        info["sizing"] = sizing
        return df, info


# ===========================================================================
# MomentumBreakoutStrategy — 配置 + 主流程
# ===========================================================================

class MomentumBreakoutStrategy(Strategy):
    """动量突破策略 — 波动率压缩突破 + 策略层追踪止损。"""

    # ── 策略元信息 ────────────────────────────────────────────
    name: str = Field(default="momentum_breakout", description="策略名称")
    description: str = Field(
        default="动量突破策略 — 波动率压缩突破、策略层追踪止损",
    )
    factor_names: List[str] = Field(
        default=["bb", "macd", "roc", "atr", "adx", "ema", "rsi", "obv", "mfi"],
    )

    # ── 交易参数 ──────────────────────────────────────────────
    symbol: str = Field(default="BTCUSDT")
    quantity_precision: int = Field(default=3)
    min_quantity: float = Field(default=0.02)

    # ── 仓位管理 ──────────────────────────────────────────────
    risk_per_trade: float = Field(default=0.02, description="每笔风险 2% 权益")
    atr_sl_multiplier: float = Field(default=1.5, description="止损 = 1.5× ATR")
    atr_tp_multiplier: float = Field(default=3.0, description="固定 TP = 3.0× ATR")
    use_trailing_stop_mode: bool = Field(
        default=False,
        description="False = 固定 TP+SL（R:R=2.0）；True = 策略内追踪止损管理退出",
    )
    trailing_activation: float = Field(default=2.0, description="盈利 ≥ 2.0× ATR 后激活追踪")
    trailing_atr_mult: float = Field(default=1.2, description="追踪止损间距 = 1.2× ATR")
    min_leverage: int = Field(default=5)
    max_leverage: int = Field(default=10)
    min_notional_pct: float = Field(default=1.0)
    max_notional_pct: float = Field(default=1.0)
    fee_rate: float = Field(default=DEFAULT_TAKER_FEE)

    # ── Squeeze / Keltner Channel ─────────────────────────────
    bb_period: int = Field(default=20)
    kc_atr_mult: float = Field(default=1.5, description="KC = BB_middle ± kc_atr_mult × ATR")
    squeeze_recent_bars: int = Field(default=3, description="最近 3 bar 内发生过 squeeze 即可")
    bb_freshness_bars: int = Field(default=2, description="BB 突破新鲜度窗口")

    # ── MACD ──────────────────────────────────────────────────
    macd_fast: int = Field(default=12)
    macd_slow: int = Field(default=26)
    macd_signal: int = Field(default=9)

    # ── ROC ───────────────────────────────────────────────────
    roc_period: int = Field(default=5)
    roc_threshold: float = Field(default=0.4, description="ROC 阈值 (%)，5-bar > 0.4% ≈ p93-p95")

    # ── ATR & 活跃度 ─────────────────────────────────────────
    atr_period: int = Field(default=14)
    atr_filter_enabled: bool = Field(default=True)
    atr_filter_period: int = Field(default=20)
    atr_filter_slack: float = Field(default=0.85, description="ATR ≥ ATR_MA × 0.85")
    atr_entry_min: float = Field(default=70.0, description="ATR 绝对值下限(USD)")
    atr_entry_max: float = Field(default=120.0, description="ATR 绝对值上限(USD)")

    # ── ADX ───────────────────────────────────────────────────
    adx_period: int = Field(default=14)
    adx_threshold: float = Field(default=20.0)

    # ── 成交量 ────────────────────────────────────────────────
    vol_lookback: int = Field(default=20)
    vol_surge_mult: float = Field(default=1.5)

    # ── OBV ───────────────────────────────────────────────────
    obv_ma_period: int = Field(default=21)
    obv_slope_period: int = Field(default=5, description="OBV 斜率回看周期")

    # ── RSI ───────────────────────────────────────────────────
    rsi_period: int = Field(default=14)
    rsi_long_threshold: float = Field(default=55.0, description="做多需 RSI > 55")
    rsi_short_threshold: float = Field(default=45.0, description="做空需 RSI < 45")

    # ── MFI ───────────────────────────────────────────────────
    mfi_period: int = Field(default=14)
    mfi_long_threshold: float = Field(default=50.0, description="做多需 MFI > 50")
    mfi_short_threshold: float = Field(default=50.0, description="做空需 MFI < 50")

    # ── 评分 & EMA 趋势 ──────────────────────────────────────
    min_entry_score: float = Field(default=3.5, description="最低入场分数（满分 5.0）")
    ema_trend_period: int = Field(default=200, description="EMA 宏观趋势周期")
    ema_trend_filter: bool = Field(default=True)
    ema_fast_period: int = Field(default=50, description="短期 EMA 周期")
    ema_crossover_filter: bool = Field(default=True, description="EMA50/200 双均线趋势过滤")
    long_only: bool = Field(default=True, description="只做多模式")
    bb_extension_max: float = Field(default=0.5, description="BB 突破后最大超涨/超跌(ATR 倍数)")

    # ── 风控 ──────────────────────────────────────────────────
    min_hold_bars: int = Field(default=5)
    max_hold_bars: int = Field(default=120)
    cooldown_bars: int = Field(default=20)
    win_cooldown_bars: int = Field(default=8)
    max_consecutive_losses: int = Field(default=2)
    loss_pause_timeout: int = Field(default=200)

    # ── 反向处理 ──────────────────────────────────────────────
    flip_mode: str = Field(default="close_then_wait")
    reverse_cooldown_bars: int = Field(default=60)

    # ── 反追价 ────────────────────────────────────────────────
    use_no_chase_filter: bool = Field(default=True)
    max_chase_pct: float = Field(default=0.008, description="相对 EMA50 最大追价偏离 0.8%")

    # ==================================================================
    # 初始化
    # ==================================================================

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._trade_state = TradeState()
        self._feature_engine = FeatureEngine(self)
        self._enter_controller = EnterController(self)
        self._exit_controller = ExitController(self)
        self._position_sizer = PositionSizer(self)

    # ==================================================================
    # __call__ — 主流程
    # ==================================================================

    async def __call__(
        self,
        df: pd.DataFrame,
        current_pos: float = 0.0,
        equity: float = 0.0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """动量突破策略主入口。"""

        # ── Step 0: 因子计算 ───────────────────────────────────
        await factor_manager("bb", df)
        await factor_manager("macd", df)
        await factor_manager("roc", df)
        await factor_manager("atr", df)
        await factor_manager("adx", df)
        await factor_manager("ema", df, periods=[self.ema_trend_period, self.ema_fast_period])
        await factor_manager("obv", df)
        await factor_manager("rsi", df)
        await factor_manager("mfi", df)

        # ── Step 1: 特征提取 ──────────────────────────────────
        ts = self._trade_state
        curr_side = 1 if current_pos > 0 else (-1 if current_pos < 0 else 0)
        info: Dict[str, Any] = {
            "current_pos": current_pos,
            "equity": equity,
            "curr_side": curr_side,
            "trade_state": ts,
        }

        df, info = self._feature_engine(df, info)
        ft = info["features"]
        price = ft["price"]
        atr = ft["atr"]

        # ── Step 2: 风控状态更新 ──────────────────────────────
        last_exit_price: Optional[float] = kwargs.get("last_exit_price")
        self._exit_controller.update_risk_state(ts, current_pos, price, exit_price=last_exit_price)

        # ── Step 3: 更新 hold_bars / last_side ────────────────
        if curr_side != 0:
            if ts.last_side == curr_side:
                ts.hold_bars += 1
            else:
                ts.hold_bars = 1
                ts.last_side = curr_side
        else:
            ts.hold_bars = 0
            ts.last_side = 0

        # ── Step 4: 出场检查（持仓中）────────────────────────
        df, info = self._exit_controller(df, info)
        exit_sig = info.get("exit_signal")

        # ── Step 5: 入场信号（无持仓时）──────────────────────
        df, info = self._enter_controller(df, info)
        new_sig = int(info.get("signal_direction", 0))

        # ── Step 6: 仓位计算 ─────────────────────────────────
        df, info = self._position_sizer(df, info)
        sizing = info["sizing"]

        # ── Step 7: 信号合并 + 构建订单 ──────────────────────
        signal_name = "CLOSE" if ts.tpsl_closed else "HOLD"
        order: Optional[Dict] = None
        result: Optional[Dict] = None

        if curr_side != 0 and exit_sig is not None:
            sig_int = int(np.sign(exit_sig))
            result = build_order(
                symbol=self.symbol, signal=sig_int, current_pos=current_pos,
                sizing=sizing, price=price, atr=atr,
                atr_sl_multiplier=self.atr_sl_multiplier,
                atr_tp_multiplier=self.atr_tp_multiplier,
                use_trailing_stop=self.use_trailing_stop_mode,
                flip_mode=self.flip_mode,
                tp_sl_mode=("PRICE" if self.use_trailing_stop_mode else "ROI"),
                fee_rate=self.fee_rate,
                quantity_precision=self.quantity_precision,
            )
            signal_name = result["signal"]
            order = result["order"]

        elif curr_side == 0 and new_sig != 0:
            result = build_order(
                symbol=self.symbol, signal=new_sig, current_pos=current_pos,
                sizing=sizing, price=price, atr=atr,
                atr_sl_multiplier=self.atr_sl_multiplier,
                atr_tp_multiplier=self.atr_tp_multiplier,
                use_trailing_stop=self.use_trailing_stop_mode,
                flip_mode=self.flip_mode,
                tp_sl_mode=("PRICE" if self.use_trailing_stop_mode else "ROI"),
                fee_rate=self.fee_rate,
                quantity_precision=self.quantity_precision,
            )
            signal_name = result["signal"]
            order = result["order"]

            if signal_name in ("LONG", "SHORT"):
                ts.entry_price = price
                ts.best_price = price

        if signal_name == "CLOSE" and self.flip_mode == "close_then_wait":
            ts.reverse_cooldown = int(self.reverse_cooldown_bars)

        # ── Step 8: 追踪止损信息 ─────────────────────────────
        effective_pos = current_pos
        if signal_name == "LONG":
            effective_pos = sizing["quantity"]
        elif signal_name == "SHORT":
            effective_pos = -sizing["quantity"]

        trailing_info, ts.best_price = compute_trailing_stop(
            effective_pos, price, atr, self.trailing_atr_mult,
            ts.entry_price, ts.best_price,
        )
        trailing_info["trailing_active"] = ts.trailing_active

        # ── Step 9: 日志字段 ─────────────────────────────────
        factors_json = build_factors_json(df, [
            f"rsi_{self.rsi_period}",
            f"adx_{self.adx_period}", f"plus_di_{self.adx_period}", f"minus_di_{self.adx_period}",
            f"atr_{self.atr_period}",
            f"bb_upper_{self.bb_period}", f"bb_lower_{self.bb_period}", f"bb_middle_{self.bb_period}",
            "macd_hist",
            f"roc_{self.roc_period}",
            f"ema_{self.ema_trend_period}", f"ema_{self.ema_fast_period}",
            "obv",
            f"mfi_{self.mfi_period}",
        ], extra={
            "hold_bars": ts.hold_bars,
            "consecutive_losses": ts.consecutive_losses,
            "cooldown_remaining": ts.cooldown_remaining,
            "entry_score": info.get("entry_score"),
        })

        meta = result.get("meta", {}) if result is not None else {}
        meta["factors_json"] = factors_json

        return {
            "signal": signal_name,
            "order": order,
            "leverage": sizing["leverage"],
            "sizing": sizing,
            "atr": atr,
            "meta": meta,
            "factors_json": factors_json,
            "risk": {
                "cooldown_remaining": ts.cooldown_remaining,
                "consecutive_losses": ts.consecutive_losses,
                "loss_pause_bars": ts.loss_pause_bars,
                "hold_bars": ts.hold_bars,
            },
            "trailing_stop": trailing_info,
        }
