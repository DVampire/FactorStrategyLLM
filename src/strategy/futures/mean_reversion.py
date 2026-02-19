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
        default=["rsi", "bb", "atr", "adx", "vwap", "zscore_price", "er", "chop", "hurst"],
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
        default=0.004,
        description="BB 触碰缓冲区 0.4% — 区分穿越 1.2 分 vs 接近 0.8 分（放松以恢复交易）。",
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
    max_hold_bars: int = Field(default=360, description="最大持仓 360 bar（强制平仓，匹配远 TP）")
    cooldown_bars: int = Field(default=30, description="亏损冷却 30 bar")
    win_cooldown_bars: int = Field(
        default=45,
        description="盈利冷却 45 bar — 显著降低均值附近来回刷单（手续费磨损）。",
    )
    max_consecutive_losses: int = Field(default=3, description="最多连续亏损 3 次")
    loss_pause_timeout: int = Field(default=300, description="连续亏损暂停超时 300 bar")

    # ── 入场硬条件（减少“凑分”与均值附近刷单）───────────────────
    require_bb_outer_touch: bool = Field(
        default=True,
        description="是否要求触碰/接近 BB 外轨才允许入场（推荐 True）。",
    )
    require_extreme_confirm: bool = Field(
        default=True,
        description="是否要求 RSI 或 Zscore 极值确认才允许入场（推荐 True）。",
    )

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

    # ── Mean reversion regime gate (new factors) ─────────────────────
    chop_period: int = Field(default=14, description="CHOP 周期")
    chop_min_entry: float = Field(
        default=55.0,
        description="CHOP 入场阈值：CHOP 越高越震荡；低于该值视为偏趋势，不做均值回归。",
    )
    hurst_window: int = Field(default=120, description="Hurst 估计窗口（bars）")
    hurst_max_entry: float = Field(
        default=0.48,
        description="Hurst 上限：H 越低越偏均值回归；高于该值视为偏趋势，不做均值回归。",
    )

    # ── ROI TP/SL（完全对齐 adaptive_trend_fusion）───────────────
    use_roi_tpsl: bool = Field(
        default=True,
        description="是否使用 ROI 模式的 TP/SL（tp_sl_mode='ROI'）。",
    )
    tp_roi_pct: float = Field(default=20.0, description="止盈 ROI（百分比点，例如 20=20% ROI）。")
    sl_roi_pct: float = Field(default=7.5, description="止损 ROI（百分比点，例如 7.5=7.5% ROI）。")

    # ── 降低交易频率/手续费磨损（新增门控）───────────────────────
    fee_guard_enabled: bool = Field(
        default=True,
        description="手续费盈利性门控：TP 距离必须覆盖往返手续费×安全倍数，否则不入场。",
    )
    fee_safety_mult: float = Field(
        default=3.0,
        description="手续费安全倍数（越大越保守，交易频率越低）。",
    )
    min_tp_atr_mult: float = Field(
        default=0.8,
        description="最小 TP 距离（ATR 倍数）。TP 距离 < ATR×该值时不入场。",
    )
    bb_width_min: float = Field(
        default=0.003,
        description="BB 带宽下限：带宽过窄意味着波动太小，容易频繁进出且吃不到利润。",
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
        self._last_diag: Dict[str, Any] = {}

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

    # NOTE: 均值目标 TP（BB中轨/VWAP）逻辑已移除，TP/SL 统一使用 ROI 模式（对齐 adaptive_trend_fusion）。

    # ==================================================================
    # 信号生成
    # ==================================================================

    def _generate_signal(
        self,
        df: pd.DataFrame,
        current_pos: float,
        expected_leverage: Optional[int] = None,
    ) -> float:
        """均值回归多因子梯度评分信号。

        - Z-Score(50) 替代 Z-Score(20) — 消除与 BB(20) 的共线性
        - 持仓期间监控 +DI/-DI 差值 — 比 ADX 更灵敏的方向监控
        - 记录入场评分供仓位缩放使用
        """
        curr_side = 1 if current_pos > 0 else (-1 if current_pos < 0 else 0)

        # ── 反向平仓后的等待期（close_then_wait）──────────────────
        if curr_side == 0 and self._reverse_cooldown_remaining > 0:
            self._reverse_cooldown_remaining -= 1
            self._last_diag = {
                "entry_gate_pass": False,
                "reason": "reverse_cooldown",
                "reverse_cooldown_remaining": self._reverse_cooldown_remaining,
            }
            return 0.0

        # ── 冷却/暂停检查 ────────────────────────────────────
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            self._last_diag = {
                "entry_gate_pass": False,
                "reason": "cooldown",
                "cooldown_remaining": self._cooldown_remaining,
            }
            return 0.0

        if self._consecutive_losses >= self.max_consecutive_losses:
            self._loss_pause_bars += 1
            if self._loss_pause_bars >= self.loss_pause_timeout:
                self._consecutive_losses = 0
                self._loss_pause_bars = 0
            else:
                self._last_diag = {
                    "entry_gate_pass": False,
                    "reason": "loss_pause",
                    "consecutive_losses": self._consecutive_losses,
                    "loss_pause_bars": self._loss_pause_bars,
                    "loss_pause_timeout": self.loss_pause_timeout,
                }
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
            self._last_diag = {
                "entry_gate_pass": False,
                "reason": "invalid_price_or_bb_middle",
                "price": price,
                "bb_middle": bb_middle,
            }
            return 0.0

        # ── 持仓管理 ─────────────────────────────────────────
        if curr_side != 0:
            if curr_side == self._last_side:
                self._hold_bars += 1
            else:
                self._hold_bars = 1
                self._last_side = curr_side

            # 退出优先级: DI 不利 → ADX 强退 → 最大持仓

            # (1) DI 方向不利监控 — 比 ADX 更灵敏的早期退出
            #     DI 变化先于 ADX（ADX = smoothed(DX) 是滞后指标）
            plus_di = safe_float(df[f"plus_di_{self.adx_period}"].iloc[-1])
            minus_di = safe_float(df[f"minus_di_{self.adx_period}"].iloc[-1])
            if plus_di > 0 and minus_di > 0:      # 两者均有效时才检查
                if curr_side == 1 and (minus_di - plus_di) > self.di_adverse_gap:
                    return float(-curr_side)  # 持多仓但卖方力量显著领先 → 退出
                if curr_side == -1 and (plus_di - minus_di) > self.di_adverse_gap:
                    return float(-curr_side)  # 持空仓但买方力量显著领先 → 退出

            # (2) ADX 趋势突然增强 → 平仓
            if adx > self.adx_force_exit:
                return float(-curr_side)

            # (3) 达到最大持仓时间 → 平仓
            hold_limit = self.max_hold_bars
            if self._hold_bars >= hold_limit:
                return float(-curr_side)

            return 0.0

        # ── Regime 门控做减法：CHOP + Hurst 作为硬门控；ADX/ER 软化为“降分” ─────
        soft_gate_penalty = 0.0
        soft_gate_info: Dict[str, Any] = {}

        if adx > self.adx_max_threshold:
            soft_gate_penalty += 0.5
            soft_gate_info["adx"] = {
                "adx": adx,
                "adx_max_threshold": self.adx_max_threshold,
                "penalty": 0.5,
            }

        # ── ER（软化） ───────────────────────────────────────────
        er_col = f"er_{self.er_period}"
        if er_col in df.columns:
            er_val = safe_float(df[er_col].iloc[-1], np.nan)
            if (not np.isnan(er_val)) and er_val > self.er_max_entry:
                soft_gate_penalty += 0.4
                soft_gate_info["er"] = {
                    "er": er_val,
                    "er_max_entry": self.er_max_entry,
                    "er_period": self.er_period,
                    "penalty": 0.4,
                }

        # ── CHOP/Hurst regime gate（放松为 OR：任一满足即可）──────────────
        chop_val = np.nan
        hurst_val = np.nan
        chop_col = f"chop_{self.chop_period}"
        if chop_col in df.columns:
            chop_val = safe_float(df[chop_col].iloc[-1], np.nan)
        hurst_col = f"hurst_{self.hurst_window}"
        if hurst_col in df.columns:
            hurst_val = safe_float(df[hurst_col].iloc[-1], np.nan)

        chop_ok = True if np.isnan(chop_val) else (chop_val >= self.chop_min_entry)
        hurst_ok = True if np.isnan(hurst_val) else (hurst_val <= self.hurst_max_entry)

        # If both indicators are present and both fail, block entries.
        if (not chop_ok) and (not hurst_ok):
            self._last_diag = {
                "entry_gate_pass": False,
                "reason": "regime_blocked",
                "chop": chop_val,
                "chop_min_entry": self.chop_min_entry,
                "chop_period": self.chop_period,
                "hurst": hurst_val,
                "hurst_max_entry": self.hurst_max_entry,
                "hurst_window": self.hurst_window,
                "chop_ok": chop_ok,
                "hurst_ok": hurst_ok,
            }
            return 0.0

        # ── BB Width 过滤 — 波动过大不适合均值回归 ────────────
        bb_width = (bb_upper - bb_lower) / bb_middle if bb_middle > 0 else 0.0
        if self.bb_width_min > 0 and bb_width < self.bb_width_min:
            self._last_diag = {
                "entry_gate_pass": False,
                "reason": "bb_width_too_low",
                "bb_width": bb_width,
                "bb_width_min": self.bb_width_min,
            }
            return 0.0
        if bb_width > self.bb_width_max:
            self._last_diag = {
                "entry_gate_pass": False,
                "reason": "bb_width_too_high",
                "bb_width": bb_width,
                "bb_width_max": self.bb_width_max,
            }
            return 0.0

        # ── 入场硬条件：外轨触碰 + 极值确认（balanced）────────────
        touch_long = (bb_lower > 0) and (price <= bb_lower * (1 + self.bb_touch_buffer))
        touch_short = (bb_upper > 0) and (price >= bb_upper * (1 - self.bb_touch_buffer))

        extreme_long = (rsi <= self.rsi_oversold) or (zscore <= -self.zscore_threshold)
        extreme_short = (rsi >= self.rsi_overbought) or (zscore >= self.zscore_threshold)

        allowed_long = (touch_long if self.require_bb_outer_touch else True) and (extreme_long if self.require_extreme_confirm else True)
        allowed_short = (touch_short if self.require_bb_outer_touch else True) and (extreme_short if self.require_extreme_confirm else True)

        if (not allowed_long) and (not allowed_short):
            if self.require_bb_outer_touch and (not touch_long) and (not touch_short):
                self._last_diag = {
                    "entry_gate_pass": False,
                    "reason": "no_bb_outer_touch",
                    "price": price,
                    "bb_upper": bb_upper,
                    "bb_lower": bb_lower,
                    "bb_touch_buffer": self.bb_touch_buffer,
                    "touch_long": touch_long,
                    "touch_short": touch_short,
                }
                return 0.0
            if self.require_bb_outer_touch and self.require_extreme_confirm and touch_long and (not extreme_long) and (not touch_short):
                self._last_diag = {
                    "entry_gate_pass": False,
                    "reason": "no_extreme_confirm_long",
                    "rsi": rsi,
                    "rsi_oversold": self.rsi_oversold,
                    "zscore": zscore,
                    "zscore_threshold": self.zscore_threshold,
                    "touch_long": touch_long,
                }
                return 0.0
            if self.require_bb_outer_touch and self.require_extreme_confirm and touch_short and (not extreme_short) and (not touch_long):
                self._last_diag = {
                    "entry_gate_pass": False,
                    "reason": "no_extreme_confirm_short",
                    "rsi": rsi,
                    "rsi_overbought": self.rsi_overbought,
                    "zscore": zscore,
                    "zscore_threshold": self.zscore_threshold,
                    "touch_short": touch_short,
                }
                return 0.0
            self._last_diag = {
                "entry_gate_pass": False,
                "reason": "hard_conditions_block_all",
                "touch_long": touch_long,
                "touch_short": touch_short,
                "extreme_long": extreme_long,
                "extreme_short": extreme_short,
                "require_bb_outer_touch": self.require_bb_outer_touch,
                "require_extreme_confirm": self.require_extreme_confirm,
            }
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

        bull_score_raw = bull_score
        bear_score_raw = bear_score
        if soft_gate_penalty > 0:
            bull_score = max(0.0, bull_score - soft_gate_penalty)
            bear_score = max(0.0, bear_score - soft_gate_penalty)

        # ── 决策 ─────────────────────────────────────────────
        fee_round_trip_est = 2.0 * self.fee_rate * price

        def _entry_profitability_gate(direction: int) -> bool:
            """Gate entries to reduce overtrading/fees."""
            if price <= 0:
                self._last_diag = {
                    "entry_gate_pass": False,
                    "reason": "invalid_price",
                    "price": price,
                }
                return False

            # Use ROI TP to estimate expected TP distance in price terms.
            lev_assumed = max(1, int(expected_leverage) if expected_leverage else int(self.min_leverage))
            tp_distance = price * (float(self.tp_roi_pct) / 100.0) / lev_assumed if self.use_roi_tpsl else 0.0
            if tp_distance <= 0:
                self._last_diag = {
                    "entry_gate_pass": False,
                    "reason": "invalid_tp_distance",
                    "tp_roi_pct": self.tp_roi_pct,
                    "lev_assumed": lev_assumed,
                    "soft_gate_penalty": soft_gate_penalty,
                    "soft_gate_info": soft_gate_info,
                }
                return False

            if atr > 0 and self.min_tp_atr_mult > 0 and tp_distance < atr * self.min_tp_atr_mult:
                self._last_diag = {
                    "entry_gate_pass": False, "reason": "tp_too_close_vs_atr",
                    "tp_distance": tp_distance, "atr": atr, "min_tp_atr_mult": self.min_tp_atr_mult,
                    "soft_gate_penalty": soft_gate_penalty,
                    "soft_gate_info": soft_gate_info,
                }
                return False
            if self.fee_guard_enabled and self.fee_safety_mult > 0:
                if tp_distance < fee_round_trip_est * self.fee_safety_mult:
                    self._last_diag = {
                        "entry_gate_pass": False, "reason": "tp_too_close_vs_fee",
                        "tp_distance": tp_distance,
                        "fee_round_trip_est": fee_round_trip_est,
                        "fee_safety_mult": self.fee_safety_mult,
                        "lev_assumed": lev_assumed,
                        "tp_roi_pct": self.tp_roi_pct,
                        "soft_gate_penalty": soft_gate_penalty,
                        "soft_gate_info": soft_gate_info,
                    }
                    return False
            self._last_diag = {
                "entry_gate_pass": True,
                "tp_distance": tp_distance,
                "fee_round_trip_est": fee_round_trip_est,
                "bb_width": bb_width,
                "lev_assumed": lev_assumed,
                "tp_roi_pct": self.tp_roi_pct,
                "soft_gate_penalty": soft_gate_penalty,
                "soft_gate_info": soft_gate_info,
                "bull_score_raw": bull_score_raw,
                "bear_score_raw": bear_score_raw,
                "bull_score_adj": bull_score,
                "bear_score_adj": bear_score,
            }
            return True

        if bull_score >= self.min_entry_score and bear_score >= self.min_entry_score:
            if bull_score >= bear_score:
                if not allowed_long:
                    self._last_diag = {
                        "entry_gate_pass": False,
                        "reason": "direction_not_allowed_long",
                        "bull_score": bull_score,
                        "bear_score": bear_score,
                        "allowed_long": allowed_long,
                        "allowed_short": allowed_short,
                        "touch_long": touch_long,
                        "touch_short": touch_short,
                        "extreme_long": extreme_long,
                        "extreme_short": extreme_short,
                    }
                    return 0.0
                if not _entry_profitability_gate(1):
                    return 0.0
                self._last_entry_score = bull_score
                self._hold_bars = 0
                self._last_side = 1
                return 1.0
            else:
                if not allowed_short:
                    self._last_diag = {
                        "entry_gate_pass": False,
                        "reason": "direction_not_allowed_short",
                        "bull_score": bull_score,
                        "bear_score": bear_score,
                        "allowed_long": allowed_long,
                        "allowed_short": allowed_short,
                        "touch_long": touch_long,
                        "touch_short": touch_short,
                        "extreme_long": extreme_long,
                        "extreme_short": extreme_short,
                    }
                    return 0.0
                if not _entry_profitability_gate(-1):
                    return 0.0
                self._last_entry_score = bear_score
                self._hold_bars = 0
                self._last_side = -1
                return -1.0

        if bull_score >= self.min_entry_score:
            if not allowed_long:
                self._last_diag = {
                    "entry_gate_pass": False,
                    "reason": "direction_not_allowed_long",
                    "bull_score": bull_score,
                    "bear_score": bear_score,
                    "allowed_long": allowed_long,
                    "allowed_short": allowed_short,
                    "touch_long": touch_long,
                    "touch_short": touch_short,
                    "extreme_long": extreme_long,
                    "extreme_short": extreme_short,
                }
                return 0.0
            if not _entry_profitability_gate(1):
                return 0.0
            self._last_entry_score = bull_score   # 记录评分
            self._hold_bars = 0
            self._last_side = 1
            return 1.0
        if bear_score >= self.min_entry_score:
            if not allowed_short:
                self._last_diag = {
                    "entry_gate_pass": False,
                    "reason": "direction_not_allowed_short",
                    "bull_score": bull_score,
                    "bear_score": bear_score,
                    "allowed_long": allowed_long,
                    "allowed_short": allowed_short,
                    "touch_long": touch_long,
                    "touch_short": touch_short,
                    "extreme_long": extreme_long,
                    "extreme_short": extreme_short,
                }
                return 0.0
            if not _entry_profitability_gate(-1):
                return 0.0
            self._last_entry_score = bear_score   # 记录评分
            self._hold_bars = 0
            self._last_side = -1
            return -1.0

        # no entry
        self._last_diag = {
            "entry_gate_pass": False,
            "reason": "score_below_threshold",
            "bull_score_raw": bull_score_raw,
            "bear_score_raw": bear_score_raw,
            "bull_score_adj": bull_score,
            "bear_score_adj": bear_score,
            "soft_gate_penalty": soft_gate_penalty,
            "soft_gate_info": soft_gate_info,
            "bb_width": bb_width,
            "fee_round_trip_est": fee_round_trip_est,
        }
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
        await factor_manager("chop", df, periods=[self.chop_period])
        await factor_manager("hurst", df, windows=[self.hurst_window])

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
        #    entry profitability gate 需要一个与实际 sizing 接近的 leverage 估计
        expected_leverage: Optional[int] = None
        if equity > 0 and price > 0 and atr > 0:
            expected_leverage = int(
                calc_position_size(
                    equity=equity,
                    price=price,
                    atr=atr,
                    risk_pct=self.risk_per_trade,
                    atr_sl_mult=self.atr_sl_multiplier,
                    min_leverage=self.min_leverage,
                    max_leverage=self.max_leverage,
                    min_notional_pct=self.min_notional_pct,
                    max_notional_pct=self.max_notional_pct,
                    min_quantity=self.min_quantity,
                    quantity_precision=self.quantity_precision,
                )["leverage"]
            )
        signal = self._generate_signal(df, current_pos, expected_leverage=expected_leverage)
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

        # 4. 构建订单（完全对齐 adaptive_trend_fusion：固定 ROI TP/SL）
        result = build_order(
            symbol=self.symbol, signal=sig_int, current_pos=current_pos,
            sizing=sizing, price=price, atr=atr,
            atr_sl_multiplier=self.atr_sl_multiplier, atr_tp_multiplier=0.0,
            use_trailing_stop=False,
            flip_mode=self.flip_mode,
            tp_sl_mode=("ROI" if self.use_roi_tpsl and sig_int != 0 else "PRICE"),
            take_profit_roi_pct=(self.tp_roi_pct if self.use_roi_tpsl and sig_int != 0 else None),
            stop_loss_roi_pct=(self.sl_roi_pct if self.use_roi_tpsl and sig_int != 0 else None),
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
                    "bb_middle": round(bb_middle, 2),
                    "vwap": round(vwap, 2),
                    "bb_width": round(bb_width, 6),
                    "bb_width_min": self.bb_width_min,
                    "bb_width_max": self.bb_width_max,
                    "entry_score": round(self._last_entry_score, 2),
                    "actual_risk_pct": round(actual_risk, 4),
                    "use_roi_tpsl": self.use_roi_tpsl,
                    "tp_roi_pct": self.tp_roi_pct,
                    "sl_roi_pct": self.sl_roi_pct,
                    "fee_guard_enabled": self.fee_guard_enabled,
                    "fee_safety_mult": self.fee_safety_mult,
                    "min_tp_atr_mult": self.min_tp_atr_mult,
                    "diag": self._last_diag,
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
