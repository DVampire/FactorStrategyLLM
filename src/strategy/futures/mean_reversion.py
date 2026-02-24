"""
均值回归策略 — Binance USDT-M 永续合约 (BTCUSDT)

=== 深度优化版 v2.0 ===

核心改进方向：
1. **动态止盈 (Dynamic Exit)**: 真正的均值回归不应死守 ROI，而是“回归即止盈”。
   - 新增 `exit_on_mean_touch`: 当价格触碰 BB 中轨或 VWAP 时，视为回归完成，触发平仓。
2. **保本机制 (Breakeven)**:
   - 新增 `breakeven_atr`: 浮盈超过 N 倍 ATR 后，止损上移至开仓价，防止盈利变亏损。
3. **自适应 Regime (Adaptive Filter)**:
   - ADX < 15 (极度震荡): 放宽 CHOP/Hurst 限制 (OR 逻辑)。
   - ADX > 15 (潜在趋势): 严格 CHOP/Hurst 限制 (AND 逻辑)。

设计理念: **精准狙击极值，回归均值即撤，落袋为安。**
"""

from typing import List, Dict, Any, Optional
from pydantic import Field
import numpy as np
import pandas as pd

from src.strategy.types import Strategy
from src.factor import factor_manager
from src.strategy.futures._utils import (
    PRICE_COL, VOL_COL, DEFAULT_TAKER_FEE, safe_float,
    calc_position_size, build_order, compute_trailing_stop, build_factors_json,
)
from src.factor.factors.funding_percentile import FUNDING_COL


class MeanReversionStrategy(Strategy):
    """均值回归策略 — 多因子梯度评分 + 动态均值止盈 + 自适应 Regime。"""

    # ── 策略元信息 ────────────────────────────────────────────
    name: str = Field(default="mean_reversion", description="策略名称")
    description: str = Field(
        default="均值回归策略 v2 — 动态均值止盈、保本机制、自适应Regime",
        description="策略描述",
    )
    factor_names: List[str] = Field(
        default=[
            "rsi", "bb", "atr", "adx", "vwap", "zscore_price", "er", "chop", "hurst", "ema",
            "atr_percentile", "funding_percentile", "kdj", "mfi"
        ],
        description="使用的因子",
    )

    # ── 交易参数 ──────────────────────────────────────────────
    symbol: str = Field(default="BTCUSDT", description="交易对")
    quantity_precision: int = Field(default=3, description="数量精度")
    min_quantity: float = Field(default=0.02, description="最小下单数量")

    # ── 仓位管理 ──────────────────────────────────────────────
    risk_per_trade: float = Field(default=0.015, description="基础每笔风险 1.5%")
    max_risk_per_trade: float = Field(default=0.025, description="单笔风险上限 2.5%")
    score_sizing_boost: float = Field(default=0.5, description="信号强度仓位加成系数")
    atr_sl_multiplier: float = Field(default=2.5, description="止损 = 2.5× ATR (放宽止损，靠胜率和回归取胜)")
    min_leverage: int = Field(default=5, description="最小杠杆")
    max_leverage: int = Field(default=10, description="最大杠杆")
    min_notional_pct: float = Field(default=1.0, description="最小名义价值")
    max_notional_pct: float = Field(default=1.0, description="最大名义价值")

    # ── 手续费 ────────────────────────────────────────────────
    fee_rate: float = Field(default=DEFAULT_TAKER_FEE, description="单边手续费率")

    # ── 市场状态过滤 (Regime) ────────────────────────────────
    adx_max_threshold: float = Field(default=25.0, description="ADX 上限")
    adx_strict_threshold: float = Field(default=25.0, description="ADX 严格阈值：高于此值需严格 Regime 确认")
    
    # ── 动态止盈与保本 (New) ──────────────────────────────────
    exit_on_mean_touch: bool = Field(
        default=True,
        description="是否在触碰均值(BB中轨/VWAP)时平仓。这是均值回归的核心退出逻辑。",
    )
    breakeven_atr: float = Field(
        default=1.2,
        description="保本触发阈值：浮盈 > 1.2 ATR 时，触发隐式保本止损。",
    )
    
    # ── 退出逻辑 ──────────────────────────────────────────────
    adx_force_exit: float = Field(default=30.0, description="ADX 强退阈值")
    di_adverse_gap: float = Field(default=20.0, description="DI 不利差值阈值")
    bb_width_max: float = Field(default=0.12, description="BB 带宽上限")
    bb_width_min: float = Field(default=0.002, description="BB 带宽下限")

    # ── RSI 参数 ──────────────────────────────────────────────
    rsi_period: int = Field(default=14, description="RSI 周期")
    rsi_extreme: float = Field(default=20.0, description="RSI 极端阈值")
    rsi_oversold: float = Field(default=32.0, description="RSI 超卖阈值")
    rsi_overbought: float = Field(default=68.0, description="RSI 超买阈值")
    rsi_mild: float = Field(default=40.0, description="RSI 轻度偏离阈值")

    # ── KDJ & MFI 参数 ────────────────────────────────────────
    kdj_period: int = Field(default=14, description="KDJ 周期")
    kdj_oversold: float = Field(default=25.0, description="KDJ 超卖")
    kdj_overbought: float = Field(default=75.0, description="KDJ 超买")
    mfi_period: int = Field(default=14, description="MFI 周期")
    mfi_oversold: float = Field(default=20.0, description="MFI 超卖")
    mfi_overbought: float = Field(default=80.0, description="MFI 超买")

    # ── 布林带 & Z-Score & VWAP ──────────────────────────────
    bb_period: int = Field(default=20, description="布林带周期")
    bb_touch_buffer: float = Field(default=0.004, description="BB 触碰缓冲区")
    bb_width_max: float = Field(default=0.12, description="BB 带宽上限")
    bb_width_min: float = Field(default=0.003, description="BB 带宽下限")
    
    zscore_period: int = Field(default=50, description="Z-Score 周期")
    zscore_threshold: float = Field(default=1.8, description="Z-Score 标准阈值")
    zscore_extreme: float = Field(default=2.5, description="Z-Score 极端阈值")
    
    vwap_period: int = Field(default=20, description="VWAP 周期")
    vwap_atr_mult: float = Field(default=1.5, description="VWAP 偏离阈值")

    # ── ATR / ADX ─────────────────────────────────────────────
    atr_period: int = Field(default=14, description="ATR 周期")
    adx_period: int = Field(default=14, description="ADX 周期")

    # ── 风控与冷却 ────────────────────────────────────────────
    min_entry_score: float = Field(default=2.2, description="最低入场分数")
    min_hold_bars: int = Field(default=15, description="最小持仓 15 bar (更灵活)")
    max_hold_bars: int = Field(default=180, description="最大持仓 180 bar")
    cooldown_bars: int = Field(default=15, description="亏损冷却 15 bar")
    win_cooldown_bars: int = Field(default=15, description="盈利冷却 15 bar")
    max_consecutive_losses: int = Field(default=3, description="最多连续亏损")
    loss_pause_timeout: int = Field(default=120, description="连续亏损暂停超时")

    # ── 入场硬条件 ────────────────────────────────────────────
    require_bb_outer_touch: bool = Field(default=True, description="是否要求触碰 BB 外轨")
    require_extreme_confirm: bool = Field(default=True, description="是否要求极值确认")

    # ── 反向处理 ──────────────────────────────────────────────
    flip_mode: str = Field(default="close_then_wait", description="反向模式")
    reverse_cooldown_bars: int = Field(default=15, description="反向等待期")

    # ── Regime 因子 ──────────────────────────────────────────
    er_period: int = Field(default=60, description="ER 周期")
    er_max_entry: float = Field(default=0.3, description="ER 上限")
    chop_period: int = Field(default=14, description="CHOP 周期")
    chop_min_entry: float = Field(default=50.0, description="CHOP 入场阈值")
    hurst_window: int = Field(default=120, description="Hurst 窗口")
    hurst_max_entry: float = Field(default=0.5, description="Hurst 上限")

    # ── ROI TP/SL ─────────────────────────────────────────────
    use_roi_tpsl: bool = Field(default=True, description="是否使用 ROI TP/SL (作为保底)")
    tp_roi_pct: float = Field(default=20.0, description="止盈 ROI (较大值，主要靠均值回归退出)")
    sl_roi_pct: float = Field(default=10.0, description="止损 ROI (较大值，主要靠 ATR 止损)")

    # ── 降低交易频率/手续费磨损 ────────────────────────────────
    fee_guard_enabled: bool = Field(default=True, description="手续费盈利性门控")
    fee_safety_mult: float = Field(default=4.0, description="手续费安全倍数 (提高至 4x)")
    min_tp_atr_mult: float = Field(default=1.0, description="最小 TP ATR 倍数 (提高至 1.0)")
    bb_width_min: float = Field(default=0.005, description="BB 带宽下限 (提高至 0.5%)")
    
    # ── 趋势/方向过滤 ──────────────────────────────────────────
    trend_filter_enabled: bool = Field(default=True, description="趋势过滤")
    ema_fast_period: int = Field(default=50, description="EMA 快线")
    ema_slow_period: int = Field(default=200, description="EMA 慢线")
    ema_slope_window: int = Field(default=20, description="EMA slope 窗口")
    ema_slope_threshold: float = Field(default=0.001, description="EMA slope 阈值")
    trend_block_opposite: bool = Field(default=True, description="顺势回归")
    trend_block_strong: bool = Field(default=True, description="强趋势禁入")
    strong_trend_slope_mult: float = Field(default=2.5, description="强趋势倍率")

    atr_percentile_enabled: bool = Field(default=True, description="ATR 分位数门控")
    atr_percentile_window: int = Field(default=200, description="ATR 分位数窗口")
    atr_percentile_max_entry: float = Field(default=0.50, description="ATR 分位数上限 (放宽至 50%)")

    funding_filter_enabled: bool = Field(default=True, description="Funding 过滤")
    funding_extreme_abs: float = Field(default=0.0008, description="Funding 极端阈值")
    
    deviation_bucket_cap: float = Field(default=2.5, description="偏离桶封顶")
    deviation_secondary_weight: float = Field(default=0.4, description="偏离桶次要权重")

    notional_score_scaling_enabled: bool = Field(default=True, description="仓位缩放")
    notional_floor_mult_when_fixed: float = Field(default=0.30, description="仓位下限")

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
        self._last_entry_score: float = 0.0
        self._reverse_cooldown_remaining: int = 0
        self._last_diag: Dict[str, Any] = {}
        self._breakeven_triggered: bool = False # 是否已触发保本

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
            # New Entry
            self._best_price = price
            self._breakeven_triggered = False
        elif old_exited:
            # Exited
            self._best_price = None
            self._entry_price = None
            self._last_entry_score = 0.0
            self._breakeven_triggered = False

        self._last_position = current_pos

    def _check_regime(self, df: pd.DataFrame) -> Dict[str, Any]:
        """自适应检查市场状态 (Adaptive Regime Filter)。"""
        result = {"pass": True, "reason": "", "details": {}}
        
        # 1. ADX 过滤
        adx = safe_float(df[f"adx_{self.adx_period}"].iloc[-1], 30.0)
        result["details"]["adx"] = adx
        
        if adx > self.adx_max_threshold:
            # 软性过滤：扣分
            result["details"]["adx_penalty"] = True

        # 2. ER 过滤
        er_col = f"er_{self.er_period}"
        if er_col in df.columns:
            er_val = safe_float(df[er_col].iloc[-1], np.nan)
            if (not np.isnan(er_val)) and er_val > self.er_max_entry:
                result["details"]["er_penalty"] = True
                result["details"]["er"] = er_val

        # 3. CHOP & Hurst (自适应逻辑)
        chop_val = safe_float(df.get(f"chop_{self.chop_period}", pd.Series([np.nan])).iloc[-1], np.nan)
        hurst_val = safe_float(df.get(f"hurst_{self.hurst_window}", pd.Series([np.nan])).iloc[-1], np.nan)
        
        chop_ok = True if np.isnan(chop_val) else (chop_val >= self.chop_min_entry)
        hurst_ok = True if np.isnan(hurst_val) else (hurst_val <= self.hurst_max_entry)
        
        result["details"]["chop"] = chop_val
        result["details"]["hurst"] = hurst_val

        # Adaptive Logic:
        # 如果 ADX 很低 (< 15)，说明市场极度缺乏趋势，可以用 Loose 模式 (OR)
        # 如果 ADX 较高 (> 15)，说明市场可能有趋势启动迹象，必须用 Strict 模式 (AND)
        is_strict_mode = adx > self.adx_strict_threshold
        result["details"]["mode"] = "strict" if is_strict_mode else "loose"

        if is_strict_mode:
            # AND 逻辑
            if (not chop_ok) or (not hurst_ok):
                result["pass"] = False
                result["reason"] = "regime_strict_fail"
        else:
            # OR 逻辑
            if (not chop_ok) and (not hurst_ok):
                result["pass"] = False
                result["reason"] = "regime_loose_fail"

        # 4. BB Width
        bb_upper = safe_float(df[f"bb_upper_{self.bb_period}"].iloc[-1])
        bb_lower = safe_float(df[f"bb_lower_{self.bb_period}"].iloc[-1])
        bb_middle = safe_float(df[f"bb_middle_{self.bb_period}"].iloc[-1])
        bb_width = (bb_upper - bb_lower) / bb_middle if bb_middle > 0 else 0.0
        
        if self.bb_width_min > 0 and bb_width < self.bb_width_min:
            result["pass"] = False
            result["reason"] = "bb_width_too_low"
        if bb_width > self.bb_width_max:
            result["pass"] = False
            result["reason"] = "bb_width_too_high"
            
        result["details"]["bb_width"] = bb_width
        return result

    def _check_trend_filter(self, df: pd.DataFrame) -> Dict[str, Any]:
        """检查趋势方向。"""
        result = {"block_long": False, "block_short": False, "details": {}}
        if not self.trend_filter_enabled:
            return result
            
        ema_fast = safe_float(df.get(f"ema_{self.ema_fast_period}", pd.Series([np.nan])).iloc[-1], np.nan)
        ema_slow = safe_float(df.get(f"ema_{self.ema_slow_period}", pd.Series([np.nan])).iloc[-1], np.nan)
        
        if np.isnan(ema_fast) or np.isnan(ema_slow) or ema_slow <= 0:
            return result

        spread = (ema_fast - ema_slow) / ema_slow
        slope = 0.0
        
        if self.ema_slope_window > 0 and len(df) > self.ema_slope_window:
            slow_series = df[f"ema_{self.ema_slow_period}"].astype(float)
            prev = safe_float(slow_series.iloc[-1 - self.ema_slope_window], np.nan)
            if (not np.isnan(prev)) and prev > 0:
                slope = (ema_slow - prev) / prev

        abs_slope = abs(slope)
        trending = abs_slope >= self.ema_slope_threshold
        strong_trend = trending and abs_slope >= self.ema_slope_threshold * self.strong_trend_slope_mult
        
        trend_dir = 0
        if trending:
            if spread > 0 and slope > 0:
                trend_dir = 1
            elif spread < 0 and slope < 0:
                trend_dir = -1
        
        result["details"] = {
            "slope": slope, "spread": spread, "trending": trending, "strong_trend": strong_trend, "dir": trend_dir
        }
        
        if strong_trend and self.trend_block_strong:
            result["block_long"] = True
            result["block_short"] = True
            return result
            
        if self.trend_block_opposite:
            if trend_dir == 1:
                result["block_short"] = True
            elif trend_dir == -1:
                result["block_long"] = True
                
        return result

    def _calculate_scores(self, df: pd.DataFrame, price: float, atr: float, regime_penalty: float) -> Dict[str, float]:
        """计算多因子评分。"""
        bull_score = 0.0
        bear_score = 0.0
        
        # 1. RSI
        rsi = safe_float(df[f"rsi_{self.rsi_period}"].iloc[-1], 50.0)
        if rsi < self.rsi_extreme: bull_score += 1.5
        elif rsi < self.rsi_oversold: bull_score += 1.0
        elif rsi < self.rsi_mild: bull_score += 0.3
        
        if rsi > (100 - self.rsi_extreme): bear_score += 1.5
        elif rsi > self.rsi_overbought: bear_score += 1.0
        elif rsi > (100 - self.rsi_mild): bear_score += 0.3
        
        # 2. KDJ
        k = safe_float(df[f"stoch_k_{self.kdj_period}"].iloc[-1], 50.0)
        d = safe_float(df[f"stoch_d_{self.kdj_period}"].iloc[-1], 50.0)
        if k < self.kdj_oversold and d < self.kdj_oversold:
            bull_score += 0.8
            if k > d: bull_score += 0.4
        if k > self.kdj_overbought and d > self.kdj_overbought:
            bear_score += 0.8
            if k < d: bear_score += 0.4

        # 3. MFI
        mfi = safe_float(df[f"mfi_{self.mfi_period}"].iloc[-1], 50.0)
        if mfi < self.mfi_oversold: bull_score += 0.8
        if mfi > self.mfi_overbought: bear_score += 0.8

        # 4. Deviation Bucket
        bb_lower = safe_float(df[f"bb_lower_{self.bb_period}"].iloc[-1])
        bb_upper = safe_float(df[f"bb_upper_{self.bb_period}"].iloc[-1])
        zscore = safe_float(df[f"zscore_{self.zscore_period}"].iloc[-1], 0.0)
        vwap = safe_float(df[f"vwap_{self.vwap_period}"].iloc[-1])
        
        bb_long_s = 0.0
        bb_short_s = 0.0
        if bb_lower > 0:
            if price <= bb_lower: bb_long_s = 1.2
            elif price <= bb_lower * (1 + self.bb_touch_buffer): bb_long_s = 0.8
        if bb_upper > 0:
            if price >= bb_upper: bb_short_s = 1.2
            elif price >= bb_upper * (1 - self.bb_touch_buffer): bb_short_s = 0.8
            
        z_long_s = 0.0
        z_short_s = 0.0
        if zscore < -self.zscore_extreme: z_long_s = 1.5
        elif zscore < -self.zscore_threshold: z_long_s = 1.0
        if zscore > self.zscore_extreme: z_short_s = 1.5
        elif zscore > self.zscore_threshold: z_short_s = 1.0
        
        vwap_long_s = 0.0
        vwap_short_s = 0.0
        if vwap > 0 and atr > 0:
            dev = (vwap - price) / atr
            if dev > self.vwap_atr_mult: vwap_long_s = 0.5
            elif dev < -self.vwap_atr_mult: vwap_short_s = 0.5

        def _combine(scores):
            s = sorted([x for x in scores if x > 0], reverse=True)
            if not s: return 0.0
            top = s[0]
            second = s[1] if len(s) > 1 else 0.0
            return min(self.deviation_bucket_cap, top + self.deviation_secondary_weight * second)

        bull_score += _combine([bb_long_s, z_long_s, vwap_long_s])
        bear_score += _combine([bb_short_s, z_short_s, vwap_short_s])
        
        # 5. Funding Bias
        if self.funding_filter_enabled and FUNDING_COL in df.columns:
            fval = safe_float(df[FUNDING_COL].iloc[-1], 0.0)
            if abs(fval) >= self.funding_extreme_abs:
                if fval > 0: bear_score += 0.3
                elif fval < 0: bull_score += 0.3

        # Apply Penalty
        bull_score = max(0.0, bull_score - regime_penalty)
        bear_score = max(0.0, bear_score - regime_penalty)
        
        return {
            "bull": bull_score, "bear": bear_score,
            "rsi": rsi, "k": k, "d": d, "mfi": mfi, "zscore": zscore
        }

    def _check_exit_conditions(self, df: pd.DataFrame, curr_side: int, price: float, atr: float) -> bool:
        """检查是否满足退出条件 (Dynamic Exit + Breakeven)。"""
        # 1. Max Hold
        if self._hold_bars >= self.max_hold_bars:
            return True

        # 2. Breakeven Check
        if self._entry_price and atr > 0:
            pnl_atr = 0.0
            if curr_side == 1:
                pnl_atr = (price - self._entry_price) / atr
            else:
                pnl_atr = (self._entry_price - price) / atr
            
            # 触发保本标记
            if pnl_atr > self.breakeven_atr:
                self._breakeven_triggered = True
            
            # 如果已触发保本，且价格回到开仓价(加减一点buffer)，则平仓
            if self._breakeven_triggered:
                buffer = atr * 0.1
                if curr_side == 1 and price < self._entry_price + buffer:
                    return True
                if curr_side == -1 and price > self._entry_price - buffer:
                    return True

        # 3. Mean Reversion Exit (Touch BB Middle / VWAP)
        if self.exit_on_mean_touch:
            bb_middle = safe_float(df[f"bb_middle_{self.bb_period}"].iloc[-1])
            vwap = safe_float(df[f"vwap_{self.vwap_period}"].iloc[-1])
            
            # Long Exit: Price touches or goes above Mean
            if curr_side == 1:
                if (bb_middle > 0 and price >= bb_middle) or (vwap > 0 and price >= vwap):
                    return True
            # Short Exit: Price touches or goes below Mean
            elif curr_side == -1:
                if (bb_middle > 0 and price <= bb_middle) or (vwap > 0 and price <= vwap):
                    return True

        # 4. Momentum Failure (DI/ADX) - Only after min_hold
        if self._hold_bars >= self.min_hold_bars:
            plus_di = safe_float(df[f"plus_di_{self.adx_period}"].iloc[-1])
            minus_di = safe_float(df[f"minus_di_{self.adx_period}"].iloc[-1])
            adx = safe_float(df[f"adx_{self.adx_period}"].iloc[-1])
            
            if plus_di > 0 and minus_di > 0:
                if curr_side == 1 and (minus_di - plus_di) > self.di_adverse_gap:
                    return True
                if curr_side == -1 and (plus_di - minus_di) > self.di_adverse_gap:
                    return True
            if adx > self.adx_force_exit:
                return True
                
        return False

    def _generate_signal(
        self,
        df: pd.DataFrame,
        current_pos: float,
        expected_leverage: Optional[int] = None,
    ) -> float:
        curr_side = 1 if current_pos > 0 else (-1 if current_pos < 0 else 0)
        price = safe_float(df[PRICE_COL].iloc[-1])
        atr = safe_float(df[f"atr_{self.atr_period}"].iloc[-1])

        # ── 1. 状态检查 (冷却/暂停) ──────────────────────────
        if curr_side == 0 and self._reverse_cooldown_remaining > 0:
            self._reverse_cooldown_remaining -= 1
            return 0.0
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

        if price <= 0: return 0.0

        # ── 2. 持仓管理 (Exit Logic) ─────────────────────────
        if curr_side != 0:
            if curr_side == self._last_side:
                self._hold_bars += 1
            else:
                self._hold_bars = 1
                self._last_side = curr_side

            if self._check_exit_conditions(df, curr_side, price, atr):
                return float(-curr_side)
            
            return 0.0

        # ── 3. 入场环境检查 (Regime & Trend) ─────────────────
        regime = self._check_regime(df)
        if not regime["pass"]:
            self._last_diag = {"entry_gate_pass": False, "reason": regime["reason"], "details": regime["details"]}
            return 0.0
            
        trend = self._check_trend_filter(df)
        if trend.get("block_long") and trend.get("block_short"):
             self._last_diag = {"entry_gate_pass": False, "reason": "trend_strong_blocked", "details": trend}
             return 0.0

        # ATR Percentile Check
        if self.atr_percentile_enabled:
            atr_pct_col = f"atr_pct_{self.atr_period}_{self.atr_percentile_window}"
            atr_pct = safe_float(df.get(atr_pct_col, pd.Series([np.nan])).iloc[-1], np.nan)
            if (not np.isnan(atr_pct)) and atr_pct > self.atr_percentile_max_entry:
                self._last_diag = {"entry_gate_pass": False, "reason": "atr_percentile_too_high", "val": atr_pct}
                return 0.0

        # ── 4. 信号计算 ──────────────────────────────────────
        penalty = 0.0
        if regime["details"].get("adx_penalty"): penalty += 0.5
        if regime["details"].get("er_penalty"): penalty += 0.4
        
        scores = self._calculate_scores(df, price, atr, penalty)
        bull_score = scores["bull"]
        bear_score = scores["bear"]
        
        # ── 5. 硬条件检查 ────────────────────────────────────
        bb_upper = safe_float(df[f"bb_upper_{self.bb_period}"].iloc[-1])
        bb_lower = safe_float(df[f"bb_lower_{self.bb_period}"].iloc[-1])
        
        touch_long = (bb_lower > 0) and (price <= bb_lower * (1 + self.bb_touch_buffer))
        touch_short = (bb_upper > 0) and (price >= bb_upper * (1 - self.bb_touch_buffer))
        
        extreme_long = (scores["rsi"] <= self.rsi_oversold) or (scores["zscore"] <= -self.zscore_threshold) or (scores["k"] < self.kdj_oversold)
        extreme_short = (scores["rsi"] >= self.rsi_overbought) or (scores["zscore"] >= self.zscore_threshold) or (scores["k"] > self.kdj_overbought)
        
        allowed_long = (not self.require_bb_outer_touch or touch_long) and (not self.require_extreme_confirm or extreme_long)
        allowed_short = (not self.require_bb_outer_touch or touch_short) and (not self.require_extreme_confirm or extreme_short)

        # ── 6. 决策逻辑 ──────────────────────────────────────
        if bull_score >= self.min_entry_score and bear_score >= self.min_entry_score:
            if abs(bull_score - bear_score) < 0.5:
                self._last_diag = {"reason": "ambiguous", "bull": bull_score, "bear": bear_score}
                return 0.0
        
        final_signal = 0.0
        chosen_score = 0.0
        
        if bull_score >= self.min_entry_score and bull_score > bear_score:
            if not trend.get("block_long") and allowed_long:
                final_signal = 1.0
                chosen_score = bull_score
        elif bear_score >= self.min_entry_score and bear_score > bull_score:
            if not trend.get("block_short") and allowed_short:
                final_signal = -1.0
                chosen_score = bear_score
                
        if final_signal == 0.0:
            self._last_diag = {"reason": "score_low_or_blocked", "bull": bull_score, "bear": bear_score}
            return 0.0

        # ── 7. 盈利性检查 ────────────────────────────────────
        fee_est = 2.0 * self.fee_rate * price
        lev = max(1, int(expected_leverage) if expected_leverage else self.min_leverage)
        
        # 修正：使用到均值的距离作为预期收益，而非固定的 ROI TP
        bb_middle = safe_float(df[f"bb_middle_{self.bb_period}"].iloc[-1])
        vwap = safe_float(df[f"vwap_{self.vwap_period}"].iloc[-1])
        mean_price = vwap if vwap > 0 else bb_middle
        
        expected_profit_dist = abs(price - mean_price) if mean_price > 0 else 0.0
        
        # 如果预期回归距离太短，无法覆盖手续费，则放弃
        if self.fee_guard_enabled and expected_profit_dist < fee_est * self.fee_safety_mult:
            self._last_diag = {
                "reason": "fee_safety_fail_real", 
                "exp_dist": expected_profit_dist, 
                "fee_est": fee_est,
                "mult": self.fee_safety_mult
            }
            return 0.0
            
        # 保底检查：如果均值距离连 1.0 ATR 都不到，可能肉太少
        if self.min_tp_atr_mult > 0 and expected_profit_dist < atr * self.min_tp_atr_mult:
            self._last_diag = {
                "reason": "tp_atr_fail_real", 
                "exp_dist": expected_profit_dist, 
                "atr": atr,
                "min_mult": self.min_tp_atr_mult
            }
            return 0.0

        # Success
        self._last_entry_score = chosen_score
        self._hold_bars = 0
        self._last_side = int(final_signal)
        self._last_diag = {"entry_gate_pass": True, "score": chosen_score, "side": final_signal}
        return final_signal

    def _score_adjusted_risk(self) -> float:
        """根据入场评分动态调整单笔风险比例。"""
        if self._last_entry_score <= self.min_entry_score or self.score_sizing_boost <= 0:
            return self.risk_per_trade

        score_excess = min(
            (self._last_entry_score - self.min_entry_score) / self.min_entry_score,
            1.0,
        )
        boosted = self.risk_per_trade * (1.0 + score_excess * self.score_sizing_boost)
        return min(boosted, self.max_risk_per_trade)

    async def __call__(
        self,
        df: pd.DataFrame,
        current_pos: float = 0.0,
        equity: float = 0.0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """均值回归策略主入口。"""
        # 0. 计算因子
        await factor_manager("rsi", df, periods=[self.rsi_period])
        await factor_manager("bb", df, periods=[self.bb_period])
        await factor_manager("atr", df, periods=[self.atr_period])
        await factor_manager("adx", df, periods=[self.adx_period])
        await factor_manager("vwap", df, periods=[self.vwap_period])
        await factor_manager("ema", df, periods=[self.ema_fast_period, self.ema_slow_period])
        await factor_manager("kdj", df, periods=[self.kdj_period])
        await factor_manager("mfi", df, periods=[self.mfi_period])
        
        await factor_manager("atr_percentile", df, periods=[self.atr_percentile_window])
        await factor_manager("funding_percentile", df, periods=[500])
        await factor_manager("er", df, periods=[self.er_period])
        await factor_manager("chop", df, periods=[self.chop_period])
        await factor_manager("hurst", df, windows=[self.hurst_window])

        zs_col = f"zscore_{self.zscore_period}"
        if zs_col not in df.columns:
            roll_mean = df[PRICE_COL].rolling(self.zscore_period).mean()
            roll_std = df[PRICE_COL].rolling(self.zscore_period).std()
            df[zs_col] = (df[PRICE_COL] - roll_mean) / roll_std.replace(0, np.nan)

        price = safe_float(df[PRICE_COL].iloc[-1])
        atr = safe_float(df[f"atr_{self.atr_period}"].iloc[-1])

        # 1. 风控状态更新
        self._update_risk_state(current_pos, price)

        # 2. 生成信号
        expected_leverage = None
        if equity > 0 and price > 0 and atr > 0:
             expected_leverage = self.min_leverage 
             
        signal = self._generate_signal(df, current_pos, expected_leverage=expected_leverage)
        sig_int = int(np.sign(signal)) if signal != 0 else 0

        # 3. 仓位计算
        actual_risk = self._score_adjusted_risk() if sig_int != 0 else self.risk_per_trade
        
        eff_min_notional = float(self.min_notional_pct)
        eff_max_notional = float(self.max_notional_pct)
        
        if sig_int != 0 and self.notional_score_scaling_enabled and self.min_entry_score > 0:
            strength = min((self._last_entry_score - self.min_entry_score) / self.min_entry_score, 1.0)
            if abs(eff_min_notional - eff_max_notional) < 1e-9:
                floor = eff_max_notional * self.notional_floor_mult_when_fixed
                cap = floor + (eff_max_notional - floor) * strength
                eff_min_notional = min(floor, cap)
                eff_max_notional = max(eff_min_notional, cap)
            else:
                cap = eff_min_notional + (eff_max_notional - eff_min_notional) * strength
                eff_max_notional = max(eff_min_notional, cap)

        sizing = calc_position_size(
            equity=equity, price=price, atr=atr,
            risk_pct=actual_risk,
            atr_sl_mult=self.atr_sl_multiplier,
            min_leverage=self.min_leverage, max_leverage=self.max_leverage,
            min_notional_pct=eff_min_notional, max_notional_pct=eff_max_notional,
            min_quantity=self.min_quantity, quantity_precision=self.quantity_precision,
        )

        # 4. 构建订单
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
        if result["signal"] in ("LONG", "SHORT"):
            self._entry_price = price
            self._best_price = price

        # 5. Trailing Stop Info
        effective_pos = current_pos
        if result["signal"] == "LONG": effective_pos = sizing["quantity"]
        elif result["signal"] == "SHORT": effective_pos = -sizing["quantity"]
        
        trailing_info, self._best_price = compute_trailing_stop(
            effective_pos, price, atr, self.atr_sl_multiplier,
            self._entry_price, self._best_price,
        )

        factors_json = build_factors_json(df, [
            f"rsi_{self.rsi_period}",
            f"adx_{self.adx_period}", f"plus_di_{self.adx_period}", f"minus_di_{self.adx_period}",
            f"atr_{self.atr_period}",
            f"bb_upper_{self.bb_period}", f"bb_lower_{self.bb_period}", f"bb_middle_{self.bb_period}",
            f"vwap_{self.vwap_period}",
            f"ema_{self.ema_fast_period}", f"ema_{self.ema_slow_period}",
            f"stoch_k_{self.kdj_period}", f"stoch_d_{self.kdj_period}",
            f"mfi_{self.mfi_period}",
            f"er_{self.er_period}",
            f"chop_{self.chop_period}",
            f"hurst_{self.hurst_window}",
            f"zscore_{self.zscore_period}",
            f"atr_pct_{self.atr_period}_{self.atr_percentile_window}",
            "funding_percentile_500",
        ], extra={
            "hold_bars": self._hold_bars,
            "consecutive_losses": self._consecutive_losses,
            "cooldown_remaining": self._cooldown_remaining,
        })

        meta = {
            **result["meta"],
            "mean_reversion": {
                "entry_score": round(self._last_entry_score, 2),
                "diag": self._last_diag,
                "breakeven": self._breakeven_triggered,
            },
            "factors_json": factors_json,
        }

        return {
            "signal": result["signal"],
            "order": result["order"],
            "leverage": sizing["leverage"],
            "sizing": sizing,
            "atr": atr,
            "meta": meta,
            "factors_json": factors_json,
            "risk": {
                "cooldown": self._cooldown_remaining,
                "losses": self._consecutive_losses,
                "hold": self._hold_bars,
            },
            "trailing_stop": trailing_info,
        }
