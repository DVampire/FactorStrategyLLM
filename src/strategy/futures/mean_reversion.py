"""
均值回归策略 — Binance USDT-M 永续合约 (BTCUSDT)

一个平衡型逆趋势策略，专门在震荡市（ADX 低）中盈利。
与趋势跟踪策略高度互补：趋势策略在 ADX < 15 时休息，本策略正好在此区间活跃。

设计理念: **震荡市回归均值，精准狙击超卖超买**
  - 仅在无趋势环境中交易（ADX < adx_max_threshold）
  - 多因子梯度评分入场（独立因子，避免共线性）:
      RSI(14):          涨跌动量维度  — 极端 1.5 / 标准 1.0 / 轻度 0.3
      BB(20):           短期价格偏离  — 穿越外轨 1.2 / 接近外轨 0.8
      Z-Score(50):      中期价格偏离  — 极端 1.5 / 标准 1.0
      VWAP(20):         量价均值偏离  — 偏离 > 1.5×ATR → 0.5
      成交量衰竭:       量能确认      — 缩量 < 均值×0.7 → 0.3
  - BB/Z-Score 去共线性: BB(20) 短期 + Z-Score(50) 中期，不同时间尺度独立确认
  - BB Width 过滤: > 0.08 → 不入场（高波动环境不适合均值回归）
  - 信号强度仓位缩放: score 越高 → risk 从 1.5% 线性增至 max 2.5%
  - 止盈: BB中轨×0.6 + VWAP×0.4 的加权目标
  - 止损: 2× ATR
  - 持仓退出优先级: TP → DI 方向不利 → ADX 强退(28) → 最大持仓(60 bar)

风控机制:
  - 杠杆: 3-5 倍（保守）
  - 名义价值: 5-15% 权益
  - DI 方向监控: 对手 DI 显著领先（gap > 12）→ 提前退出（比 ADX 更灵敏）
  - 亏损冷却: 30 bar / 盈利冷却: 10 bar
  - 连续 3 次亏损 → 暂停 300 bar（带自动超时重置）
"""

from typing import List, Dict, Any, Optional
from pydantic import Field
import numpy as np
import pandas as pd

from src.strategy.types import Strategy
from src.factor import factor_manager
from src.strategy.futures._utils import (
    PRICE_COL, VOL_COL, DEFAULT_TAKER_FEE, safe_float,
    calc_position_size, build_order, compute_trailing_stop,
)


class MeanReversionStrategy(Strategy):
    """均值回归策略 — 多因子梯度评分 + 信号强度仓位缩放 + DI 方向监控。"""

    # ── 策略元信息 ────────────────────────────────────────────
    name: str = Field(default="mean_reversion", description="策略名称")
    description: str = Field(
        default="均值回归策略 — 多因子梯度评分、信号强度仓位缩放、DI方向监控",
        description="策略描述",
    )
    factor_names: List[str] = Field(
        default=["rsi", "bb", "atr", "adx", "vwap", "zscore_price", "er"],
        description="使用的因子",
    )

    # ── 交易参数 ──────────────────────────────────────────────
    symbol: str = Field(default="BTCUSDT", description="交易对")
    quantity_precision: int = Field(default=3, description="数量精度")
    min_quantity: float = Field(default=0.02, description="最小下单数量")

    # ── 仓位管理 ──────────────────────────────────────────────
    risk_per_trade: float = Field(default=0.015, description="基础每笔风险 1.5%（score 刚过阈值时的仓位）")
    max_risk_per_trade: float = Field(
        default=0.025,
        description="单笔风险上限 2.5% — 即使 score 极高也不超过此值（配合信号强度仓位缩放）",
    )
    score_sizing_boost: float = Field(
        default=0.5,
        description="信号强度仓位加成系数 — score 每超出阈值 100% → risk 增加此系数倍（如 score=4.0, 阈值=2.0 → risk×1.5）",
    )
    atr_sl_multiplier: float = Field(default=2.0, description="止损 = 2× ATR")
    min_leverage: int = Field(default=5, description="最小杠杆 5 倍")
    max_leverage: int = Field(default=10, description="最大杠杆 10 倍")
    min_notional_pct: float = Field(default=1.0, description="最小名义价值 100%（≈20%保证金@5x，统一仓位风格）")
    max_notional_pct: float = Field(default=1.0, description="最大名义价值 100%（固定）")

    # ── 手续费 ────────────────────────────────────────────────
    fee_rate: float = Field(default=DEFAULT_TAKER_FEE, description="单边手续费率")

    # ── 市场状态过滤 ──────────────────────────────────────────
    adx_max_threshold: float = Field(
        default=22.0,
        description="ADX 上限 — 仅在 ADX < 此值时开仓（震荡市）",
    )
    adx_force_exit: float = Field(
        default=28.0,
        description="ADX 强退阈值 — 持仓期间 ADX > 此值 → 趋势来临，立刻平仓",
    )
    di_adverse_gap: float = Field(
        default=12.0,
        description="DI 不利差值阈值 — 持仓期间对手 DI 领先此值 → 提前退出（比 ADX 强退更灵敏）",
    )
    bb_width_max: float = Field(
        default=0.08,
        description=(
            "BB 带宽上限 — 带宽 > 此值 → 波动太大，不适合均值回归 → 不入场"
            "（BB Width = (upper-lower)/middle）"
        ),
    )

    # ── RSI 参数 ──────────────────────────────────────────────
    rsi_period: int = Field(default=14, description="RSI 周期")
    rsi_extreme: float = Field(default=20.0, description="RSI 极端阈值 → 1.5 分")
    rsi_oversold: float = Field(default=28.0, description="RSI 超卖阈值 → 1.0 分")
    rsi_overbought: float = Field(default=72.0, description="RSI 超买阈值 → 1.0 分")
    rsi_mild: float = Field(default=35.0, description="RSI 轻度偏离阈值 → 0.3 分")

    # ── 布林带参数 ────────────────────────────────────────────
    bb_period: int = Field(default=20, description="布林带周期")
    bb_touch_buffer: float = Field(
        default=0.002,
        description="BB 触碰缓冲区 0.2% — 区分穿越 1.2 分 vs 接近 0.8 分",
    )

    # ── Z-Score 参数 ──────────────────────────────────────────
    zscore_period: int = Field(
        default=50,
        description="Z-Score 周期 50 — 与 BB(20) 不同时间尺度，避免共线性，反映中期均值偏离",
    )
    zscore_threshold: float = Field(default=1.8, description="Z-Score 标准阈值 → 1.0 分")
    zscore_extreme: float = Field(default=2.5, description="Z-Score 极端阈值 → 1.5 分")

    # ── VWAP 参数 ─────────────────────────────────────────────
    vwap_period: int = Field(default=20, description="VWAP 周期")
    vwap_atr_mult: float = Field(
        default=1.5,
        description="VWAP 偏离阈值 = vwap_atr_mult × ATR",
    )

    # ── 成交量参数 ────────────────────────────────────────────
    vol_lookback: int = Field(default=20, description="成交量均值回看周期")
    vol_exhaustion_mult: float = Field(
        default=0.7,
        description="缩量阈值 — 当前量 < 均值×此值 → 衰竭确认 +0.3 分",
    )

    # ── ATR / ADX 参数 ───────────────────────────────────────
    atr_period: int = Field(default=14, description="ATR 周期")
    adx_period: int = Field(default=14, description="ADX 周期")

    # ── 止盈目标 ──────────────────────────────────────────────
    tp_bb_weight: float = Field(
        default=0.6,
        description="TP 目标中 BB 中轨的权重（其余给 VWAP）",
    )
    tp_buffer_pct: float = Field(
        default=0.001,
        description="TP 缓冲区 0.1% — 价格在目标 ±0.1% 内视为到达",
    )

    # ── 风控 ──────────────────────────────────────────────────
    min_entry_score: float = Field(default=2.0, description="最低入场分数")
    min_hold_bars: int = Field(
        default=3,
        description="最小持仓 3 bar — 防止噪声触发过早平仓",
    )
    max_hold_bars: int = Field(default=60, description="最大持仓 60 bar（强制平仓）")
    cooldown_bars: int = Field(default=30, description="亏损冷却 30 bar")
    win_cooldown_bars: int = Field(
        default=10,
        description="盈利冷却 10 bar — 避免均值附近反复震荡时频繁进出",
    )
    max_consecutive_losses: int = Field(default=3, description="最多连续亏损 3 次")
    loss_pause_timeout: int = Field(default=300, description="连续亏损暂停超时 300 bar")

    # ── 反向处理（从 adaptive 迁移）───────────────────────────
    flip_mode: str = Field(
        default="close_then_wait",
        description=(
            "反向信号处理模式: "
            "'flip' = 直接反手；"
            "'close_only' = 只平仓，不反手；"
            "'close_then_wait' = 只平仓，并等待 reverse_cooldown_bars 后才允许再次开仓（默认）。"
        ),
    )
    reverse_cooldown_bars: int = Field(
        default=60,
        description="close_then_wait 触发后，平仓后等待的 bar 数（1m 上默认 60 分钟）。",
    )

    # ── ER 过滤（均值回归更偏好震荡：ER 越低越好）────────────────
    er_period: int = Field(default=60, description="ER 周期（60=1小时）")
    er_max_entry: float = Field(
        default=0.22,
        description="ER 上限：ER 高于该值视为偏趋势，不做均值回归入场。",
    )

    # ── 入场锁定 TP（把“策略层动态TP”硬化为交易所条件单）──────────
    lock_tp_on_entry: bool = Field(
        default=True,
        description="是否在入场时锁定 TP 目标并下发 take_profit 条件单。",
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 内部状态
        self._hold_bars: int = 0
        self._last_side: int = 0
        self._cooldown_remaining: int = 0
        self._consecutive_losses: int = 0
        self._loss_pause_bars: int = 0
        self._last_position: float = 0.0
        self._entry_price: Optional[float] = None
        self._best_price: Optional[float] = None
        self._last_entry_score: float = 0.0   # 记录入场评分用于仓位缩放
        self._reverse_cooldown_remaining: int = 0

    # ==================================================================
    # 风控状态更新
    # ==================================================================

    def _update_risk_state(self, current_pos: float, price: float):
        """自动推断盈亏并更新风控状态。"""
        old_exited = (
            (self._last_position != 0.0 and current_pos == 0.0)
            or (self._last_position > 0 and current_pos < 0)
            or (self._last_position < 0 and current_pos > 0)
        )

        if old_exited and self._entry_price is not None:
            if self._last_position > 0:
                pnl = (price - self._entry_price) * abs(self._last_position)
            else:
                pnl = (self._entry_price - price) * abs(self._last_position)

            if pnl < 0:
                self._consecutive_losses += 1
                self._cooldown_remaining = self.cooldown_bars
                self._loss_pause_bars = 0
            else:
                self._consecutive_losses = 0
                self._loss_pause_bars = 0
                self._cooldown_remaining = self.win_cooldown_bars

        if current_pos != 0 and self._last_position == 0:
            self._best_price = None
        elif old_exited:
            self._best_price = None
            self._entry_price = None
            self._last_entry_score = 0.0   # 平仓后重置入场评分

        self._last_position = current_pos

    # ==================================================================
    # TP 目标计算
    # ==================================================================

    def _calc_tp_target(self, bb_middle: float, vwap: float) -> float:
        """计算止盈目标 = BB中轨×权重 + VWAP×(1-权重)。"""
        if vwap > 0 and bb_middle > 0:
            return bb_middle * self.tp_bb_weight + vwap * (1 - self.tp_bb_weight)
        return bb_middle

    # ==================================================================
    # 信号生成
    # ==================================================================

    def _generate_signal(self, df: pd.DataFrame, current_pos: float) -> float:
        """均值回归多因子梯度评分信号。

        - Z-Score(50) 替代 Z-Score(20) — 消除与 BB(20) 的共线性
        - 持仓期间监控 +DI/-DI 差值 — 比 ADX 更灵敏的方向监控
        - 记录入场评分供仓位缩放使用
        """
        curr_side = 1 if current_pos > 0 else (-1 if current_pos < 0 else 0)

        # ── 反向平仓后的等待期（close_then_wait）──────────────────
        if curr_side == 0 and self._reverse_cooldown_remaining > 0:
            self._reverse_cooldown_remaining -= 1
            return 0.0

        # ── 冷却/暂停检查 ────────────────────────────────────
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return 0.0

        if self._consecutive_losses >= self.max_consecutive_losses:
            self._loss_pause_bars += 1
            if self._loss_pause_bars >= self.loss_pause_timeout:
                self._consecutive_losses = 0
                self._loss_pause_bars = 0
            else:
                return 0.0

        # ── 读取因子值 ───────────────────────────────────────
        price = safe_float(df[PRICE_COL].iloc[-1])
        rsi = safe_float(df[f"rsi_{self.rsi_period}"].iloc[-1], 50.0)
        adx = safe_float(df[f"adx_{self.adx_period}"].iloc[-1], 30.0)
        atr = safe_float(df[f"atr_{self.atr_period}"].iloc[-1])
        bb_upper = safe_float(df[f"bb_upper_{self.bb_period}"].iloc[-1])
        bb_middle = safe_float(df[f"bb_middle_{self.bb_period}"].iloc[-1])
        bb_lower = safe_float(df[f"bb_lower_{self.bb_period}"].iloc[-1])
        zscore = safe_float(df[f"zscore_{self.zscore_period}"].iloc[-1], 0.0)
        vwap = safe_float(df[f"vwap_{self.vwap_period}"].iloc[-1])

        if price <= 0 or bb_middle <= 0:
            return 0.0

        # ── 持仓管理 ─────────────────────────────────────────
        if curr_side != 0:
            if curr_side == self._last_side:
                self._hold_bars += 1
            else:
                self._hold_bars = 1
                self._last_side = curr_side

            # 退出优先级: TP → DI 不利 → ADX 强退 → 最大持仓

            # (1) TP 检查 — 已到目标价应先止盈
            tp_target = self._calc_tp_target(bb_middle, vwap)
            if tp_target > 0 and self._hold_bars >= self.min_hold_bars:
                if curr_side == 1 and price >= tp_target * (1 - self.tp_buffer_pct):
                    return float(-curr_side)
                if curr_side == -1 and price <= tp_target * (1 + self.tp_buffer_pct):
                    return float(-curr_side)

            # (2) DI 方向不利监控 — 比 ADX 更灵敏的早期退出
            #     DI 变化先于 ADX（ADX = smoothed(DX) 是滞后指标）
            plus_di = safe_float(df[f"plus_di_{self.adx_period}"].iloc[-1])
            minus_di = safe_float(df[f"minus_di_{self.adx_period}"].iloc[-1])
            if plus_di > 0 and minus_di > 0:      # 两者均有效时才检查
                if curr_side == 1 and (minus_di - plus_di) > self.di_adverse_gap:
                    return float(-curr_side)  # 持多仓但卖方力量显著领先 → 退出
                if curr_side == -1 and (plus_di - minus_di) > self.di_adverse_gap:
                    return float(-curr_side)  # 持空仓但买方力量显著领先 → 退出

            # (3) ADX 趋势突然增强 → 平仓
            if adx > self.adx_force_exit:
                return float(-curr_side)

            # (4) 达到最大持仓时间 → 平仓
            if self._hold_bars >= self.max_hold_bars:
                return float(-curr_side)

            return 0.0

        # ── 市场状态过滤: 仅在震荡市交易 ─────────────────────
        if adx > self.adx_max_threshold:
            return 0.0

        # ── ER 过滤：趋势度过高时不做均值回归 ───────────────────
        er_col = f"er_{self.er_period}"
        if er_col in df.columns:
            er_val = safe_float(df[er_col].iloc[-1], np.nan)
            if (not np.isnan(er_val)) and er_val > self.er_max_entry:
                return 0.0

        # ── BB Width 过滤 — 波动过大不适合均值回归 ────────────
        bb_width = (bb_upper - bb_lower) / bb_middle if bb_middle > 0 else 0.0
        if bb_width > self.bb_width_max:
            return 0.0

        # ── 多因子梯度评分 ───────────────────────────────────
        bull_score = 0.0
        bear_score = 0.0

        # 因子 1: RSI(14) — 涨跌动量维度
        if rsi < self.rsi_extreme:
            bull_score += 1.5               # 极端超卖
        elif rsi < self.rsi_oversold:
            bull_score += 1.0               # 标准超卖
        elif rsi < self.rsi_mild:
            bull_score += 0.3               # 轻度偏低

        if rsi > (100 - self.rsi_extreme):
            bear_score += 1.5               # 极端超买
        elif rsi > self.rsi_overbought:
            bear_score += 1.0               # 标准超买
        elif rsi > (100 - self.rsi_mild):
            bear_score += 0.3               # 轻度偏高

        # 因子 2: BB(20) — 短期价格偏离（穿越 vs 接近）
        if bb_lower > 0:
            if price <= bb_lower:
                bull_score += 1.2           # 穿越/触碰下轨
            elif price <= bb_lower * (1 + self.bb_touch_buffer):
                bull_score += 0.8           # 接近下轨

        if bb_upper > 0:
            if price >= bb_upper:
                bear_score += 1.2           # 穿越/触碰上轨
            elif price >= bb_upper * (1 - self.bb_touch_buffer):
                bear_score += 0.8           # 接近上轨

        # 因子 3: Z-Score(50) — 中期价格偏离
        #   周期 50，与 BB(20) 形成真正独立的多时间尺度确认
        #   BB(20) 说短期偏离极端，Z-Score(50) 说中期也偏离 → 可信度更高
        if zscore < -self.zscore_extreme:
            bull_score += 1.5               # 中期极端偏低
        elif zscore < -self.zscore_threshold:
            bull_score += 1.0               # 中期标准偏低

        if zscore > self.zscore_extreme:
            bear_score += 1.5               # 中期极端偏高
        elif zscore > self.zscore_threshold:
            bear_score += 1.0               # 中期标准偏高

        # 因子 4: VWAP 偏离（ATR 相对值）
        if vwap > 0 and atr > 0:
            vwap_dev = (vwap - price) / atr
            if vwap_dev > self.vwap_atr_mult:
                bull_score += 0.5           # 价格低于 VWAP > 1.5 ATR
            elif vwap_dev < -self.vwap_atr_mult:
                bear_score += 0.5           # 价格高于 VWAP > 1.5 ATR

        # 因子 5: 成交量衰竭确认
        if VOL_COL in df.columns and len(df) > self.vol_lookback + 1:
            volumes = df[VOL_COL].astype(float)
            current_vol = safe_float(volumes.iloc[-1])
            vol_avg = float(volumes.iloc[-self.vol_lookback - 1:-1].mean())
            if vol_avg > 0 and current_vol < vol_avg * self.vol_exhaustion_mult:
                bull_score += 0.3
                bear_score += 0.3

        # ── 决策 ─────────────────────────────────────────────
        if bull_score >= self.min_entry_score and bear_score >= self.min_entry_score:
            if bull_score >= bear_score:
                self._last_entry_score = bull_score
                self._hold_bars = 0
                self._last_side = 1
                return 1.0
            else:
                self._last_entry_score = bear_score
                self._hold_bars = 0
                self._last_side = -1
                return -1.0

        if bull_score >= self.min_entry_score:
            self._last_entry_score = bull_score   # 记录评分
            self._hold_bars = 0
            self._last_side = 1
            return 1.0
        if bear_score >= self.min_entry_score:
            self._last_entry_score = bear_score   # 记录评分
            self._hold_bars = 0
            self._last_side = -1
            return -1.0

        return 0.0

    # ==================================================================
    # 信号强度 → 风险比例
    # ==================================================================

    def _score_adjusted_risk(self) -> float:
        """根据入场评分动态调整单笔风险比例。

        score 刚过阈值(2.0) → 基础 risk (1.5%)
        score 远超阈值(4.0) → 放大至 max_risk (2.5%)

        公式: risk = base × (1 + min(excess_ratio, 1.0) × boost)
        其中 excess_ratio = (score - threshold) / threshold
        """
        if self._last_entry_score <= self.min_entry_score or self.score_sizing_boost <= 0:
            return self.risk_per_trade

        score_excess = min(
            (self._last_entry_score - self.min_entry_score) / self.min_entry_score,
            1.0,   # 封顶: 超出不超过 100%
        )
        boosted = self.risk_per_trade * (1.0 + score_excess * self.score_sizing_boost)
        return min(boosted, self.max_risk_per_trade)

    # ==================================================================
    # __call__
    # ==================================================================

    async def __call__(
        self,
        df: pd.DataFrame,
        current_pos: float = 0.0,
        equity: float = 0.0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """均值回归策略主入口。"""
        # 0. 通过 factor_manager 计算因子
        await factor_manager("rsi", df)
        await factor_manager("bb", df)
        await factor_manager("atr", df)
        await factor_manager("adx", df)
        await factor_manager("vwap", df)
        await factor_manager("er", df, periods=[self.er_period])

        # Z-Score 使用自定义周期（50），factor_manager 默认只算 20
        #     如果目标列不存在则 inline 计算，兼容任意 zscore_period
        zs_col = f"zscore_{self.zscore_period}"
        if zs_col not in df.columns:
            roll_mean = df[PRICE_COL].rolling(self.zscore_period).mean()
            roll_std = df[PRICE_COL].rolling(self.zscore_period).std()
            df[zs_col] = (df[PRICE_COL] - roll_mean) / roll_std.replace(0, np.nan)

        price = safe_float(df[PRICE_COL].iloc[-1])
        atr = safe_float(df[f"atr_{self.atr_period}"].iloc[-1])

        # 读取 TP 相关因子（用于输出）
        bb_middle = safe_float(df[f"bb_middle_{self.bb_period}"].iloc[-1])
        bb_upper = safe_float(df[f"bb_upper_{self.bb_period}"].iloc[-1])
        bb_lower = safe_float(df[f"bb_lower_{self.bb_period}"].iloc[-1])
        vwap = safe_float(df[f"vwap_{self.vwap_period}"].iloc[-1])

        # 1. 风控状态更新
        self._update_risk_state(current_pos, price)

        # 2. 生成信号（内部会设置 _last_entry_score）
        signal = self._generate_signal(df, current_pos)
        sig_int = int(np.sign(signal)) if signal != 0 else 0

        # 3. 信号强度仓位缩放 — score 越高 risk 越大
        actual_risk = self._score_adjusted_risk() if sig_int != 0 else self.risk_per_trade

        sizing = calc_position_size(
            equity=equity, price=price, atr=atr,
            risk_pct=actual_risk,
            atr_sl_mult=self.atr_sl_multiplier,
            min_leverage=self.min_leverage, max_leverage=self.max_leverage,
            min_notional_pct=self.min_notional_pct, max_notional_pct=self.max_notional_pct,
            min_quantity=self.min_quantity, quantity_precision=self.quantity_precision,
        )

        # 4. 构建订单（固定止损 — 止盈由信号层管理，目标动态）
        tp_target = self._calc_tp_target(bb_middle, vwap)
        result = build_order(
            symbol=self.symbol, signal=sig_int, current_pos=current_pos,
            sizing=sizing, price=price, atr=atr,
            atr_sl_multiplier=self.atr_sl_multiplier, atr_tp_multiplier=0.0,
            use_trailing_stop=False,
            flip_mode=self.flip_mode,
            tp_sl_mode="ROI",
            take_profit_price=(tp_target if self.lock_tp_on_entry and sig_int != 0 else None),
            fee_rate=self.fee_rate,
            quantity_precision=self.quantity_precision,
        )

        if result["signal"] == "CLOSE" and self.flip_mode == "close_then_wait":
            self._reverse_cooldown_remaining = int(self.reverse_cooldown_bars)

        # 记录入场价
        if result["signal"] in ("BUY", "SELL"):
            self._entry_price = price
            self._best_price = price

        # 5. 追踪止损信息（保持接口一致）
        effective_pos = current_pos
        if result["signal"] == "BUY":
            effective_pos = sizing["quantity"]
        elif result["signal"] == "SELL":
            effective_pos = -sizing["quantity"]

        trailing_info, self._best_price = compute_trailing_stop(
            effective_pos, price, atr, self.atr_sl_multiplier,
            self._entry_price, self._best_price,
        )

        # 6. 均值回归特有诊断信息
        bb_width = (bb_upper - bb_lower) / bb_middle if bb_middle > 0 else 0.0

        return {
            "signal": result["signal"],
            "order": result["order"],
            "leverage": sizing["leverage"],
            "sizing": sizing,
            "atr": atr,
            "meta": {
                **result["meta"],
                "mean_reversion": {
                    "tp_target": round(tp_target, 2),
                    "bb_middle": round(bb_middle, 2),
                    "vwap": round(vwap, 2),
                    "bb_width": round(bb_width, 6),
                    "bb_width_max": self.bb_width_max,
                    "entry_score": round(self._last_entry_score, 2),
                    "actual_risk_pct": round(actual_risk, 4),
                },
            },
            "risk": {
                "cooldown_remaining": self._cooldown_remaining,
                "consecutive_losses": self._consecutive_losses,
                "loss_pause_bars": self._loss_pause_bars,
                "hold_bars": self._hold_bars,
            },
            "trailing_stop": trailing_info,
        }
