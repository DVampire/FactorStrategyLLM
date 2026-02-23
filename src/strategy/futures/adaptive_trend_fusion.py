"""
Adaptive Trend Fusion Strategy — Simplified v3
Binance USDT-M Perpetual Futures (BTCUSDT)

Core pipeline:
  FeatureEngine → SignalEngine → ExitController → PositionSizer → OrderRouter

Entry（三重过滤，假信号大幅减少）:
  LONG  : Supertrend_dir == +1 (1m)
          AND  MTF 5m EMA 方向 == +1
          AND  MTF 15m EMA 方向 == +1
          AND  ADX ≥ threshold
          AND  rsi_long_min ≤ RSI ≤ rsi_long_max
  SHORT : 反向

Exit (in priority order):
  1. Hard TP/SL        — ROI ≥ tp_roi_pct / ≤ -sl_roi_pct (no min-hold)
  2. EMA Structural    — price crosses EMA_slow by exit_ema_atr_mult × ATR
  3. ATR Trailing Stop — activates after trail_activate_atr × ATR profit,
                         exits when price pulls back exit_trail_atr × ATR from peak
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import Field

from src.strategy.types import Strategy
from src.factor import factor_manager
from src.strategy.futures._utils import (
    PRICE_COL, VOL_COL, DEFAULT_TAKER_FEE,
    compute_fee_info, build_factors_json,
)


# ===========================================================================
# MTF helper — 高时间框架 EMA 方向
# ===========================================================================

def _compute_mtf_ema_dir(df: pd.DataFrame, freq: str, period: int) -> int:
    """
    将 1m df 重采样到 freq（如 '5min'/'15min'），计算 EMA，返回最后一根的方向。
    +1 = EMA 上升（多头），-1 = 下降（空头），0 = 数据不足
    """
    try:
        ts_col = "timestamp" if "timestamp" in df.columns else None
        if ts_col:
            s = df[ts_col]
            try:
                # common backtest timestamp format: "YYYY-mm-dd HH:MM:SS"
                if hasattr(s, "dtype") and not str(s.dtype).startswith("int") and not str(s.dtype).startswith("float"):
                    idx = pd.to_datetime(
                        s,
                        format="%Y-%m-%d %H:%M:%S",
                        utc=True,
                        errors="coerce",
                    )
                else:
                    idx = pd.to_datetime(s, unit="ms", utc=True, errors="coerce")
            except Exception:
                idx = pd.to_datetime(s, utc=True, errors="coerce")
        elif hasattr(df.index, "dtype") and str(df.index.dtype).startswith("datetime"):
            idx = df.index
        else:
            return 0

        close = df["close"].astype(float).copy()
        close.index = idx
        resampled = close.resample(freq).last().dropna()
        if len(resampled) < period + 2:
            return 0
        ema = resampled.ewm(span=period, adjust=False).mean()
        return 1 if float(ema.iloc[-1]) > float(ema.iloc[-2]) else -1
    except Exception:
        return 0


# ===========================================================================
# TradeState — 跨 bar 共享的持仓状态
# ===========================================================================

@dataclass
class TradeState:
    entry_price:    Optional[float] = None
    entry_leverage: int             = 1
    entry_alpha_type: str           = "none"   # "trend" | "range" | "none"
    entry_regime:     str           = "n/a"    # "trend" | "range" | "transition" | "n/a"
    last_position:  float           = 0.0
    hold_bars:      int             = 0
    last_side:      int             = 0
    pending_fill:   bool            = False

    def update_from_fill(self, fill_price: float, leverage: int) -> None:
        """成交回报到达后由 caller 调用。"""
        self.entry_price    = float(fill_price)
        self.entry_leverage = max(1, int(leverage))
        self.pending_fill   = False


# ===========================================================================
# FeatureEngine — 指标提取
# ===========================================================================

class FeatureEngine:
    """从 DataFrame 提取 Supertrend / EMA / RSI / ADX / ATR / CHOP / Momentum(ROC)。"""

    def __init__(self, cfg: Any) -> None:
        self._c = cfg

    def __call__(self, df: pd.DataFrame, info: Dict) -> Tuple[pd.DataFrame, Dict]:
        c = self._c

        def _last(col: str) -> float:
            if col not in df.columns:
                return float("nan")
            try:
                v = df[col].iloc[-1]
                return float(v) if v is not None else float("nan")
            except (TypeError, ValueError):
                return float("nan")

        st_tag = f"{c.supertrend_period}_{int(float(c.supertrend_mult) * 10)}"
        # Supertrend 稳定方向：最近 confirm_bars 根必须全部一致才有效，否则返回 nan
        st_col = f"supertrend_dir_{st_tag}"
        confirm = max(1, int(c.supertrend_confirm_bars))
        if st_col in df.columns and len(df) >= confirm:
            recent = df[st_col].iloc[-confirm:]
            vals = recent.dropna().values
            if len(vals) == confirm and len(set(vals)) == 1:
                stable_st_dir = float(vals[-1])
            else:
                stable_st_dir = float("nan")
        else:
            stable_st_dir = float("nan")

        info["features"] = {
            "price":          float(df[PRICE_COL].iloc[-1]),
            # ema_entry 用于入场确认（更敏感）；ema_slow 用于结构止损/大势参考（更稳）
            "ema_entry":      _last(f"ema_{c.ema_entry_period}"),
            "ema_slow":       _last(f"ema_{c.ema_slow_period}"),
            "adx":            _last(f"adx_{c.adx_period}"),
            "rsi":            _last(f"rsi_{c.rsi_period}"),
            "atr":            _last(f"atr_{c.atr_period}"),
            "chop":           _last(f"chop_{c.chop_period}"),
            # roc_{w} = close.shift(w) / close  (Alpha158 口径)
            "roc":            _last(f"roc_{c.chase_mom_window}"),
            "supertrend_dir": stable_st_dir,
        }
        return df, info


# ===========================================================================
# SignalEngine — 入场信号
# ===========================================================================

class SignalEngine:
    """
    Supertrend(1m) + MTF EMA(5m/15m) 方向一致 + ADX 强度 + RSI 区间四重确认。
    内部维护平仓后的冷却计数器，避免同一价位反复进出。
    """

    def __init__(self, cfg: Any) -> None:
        self._c        = cfg
        self._cooldown = 0

    def __call__(self, df: pd.DataFrame, info: Dict) -> Tuple[pd.DataFrame, Dict]:
        c  = self._c
        ft = info["features"]
        ts: TradeState = info["trade_state"]

        info["signal_direction"] = 0
        info["entry_score"] = None
        info["alpha_type"] = "none"

        # 冷却中
        if self._cooldown > 0:
            self._cooldown -= 1
            return df, info

        # 已持仓 → 不新开
        if ts.last_side != 0:
            return df, info

        st_dir   = ft["supertrend_dir"]   # +1 / -1 / nan
        adx      = ft["adx"]
        rsi      = ft["rsi"]
        atr      = ft["atr"]
        chop     = ft["chop"]
        roc_inv  = ft.get("roc", float("nan"))
        ema_entry= ft.get("ema_entry", float("nan"))
        ema_slow = ft["ema_slow"]
        price    = ft["price"]

        if any(np.isnan(v) for v in [st_dir, adx, rsi, atr, chop, ema_entry, ema_slow]):
            return df, info

        regime = str(info.get("regime") or "n/a")

        def _clip01(x: float) -> float:
            return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else x)

        def _rsi_score(r: float, center: float, span: float) -> float:
            return _clip01(1.0 - (abs(float(r) - float(center)) / max(1e-9, float(span))))

        # ── Gate（制度/方向/风险闸门）──────────────────────────────────
        # 1) ATR 够大（市场波动必须能覆盖手续费，否则不进场）
        atr_ok = atr >= float(c.atr_min_usdt)

        # 2) 趋势闸门：CHOP 必须足够低（越小越趋势）
        chop_ok = chop < float(c.chop_trend_max)

        # 3) MTF 方向严格一致（0=数据不足，视为不通过）
        mtf_5m  = int(info.get("mtf_5m_dir",  0))
        mtf_15m = int(info.get("mtf_15m_dir", 0))

        def _mtf_ok(direction: int) -> bool:
            # strict: 5m & 15m 必须都同向
            if bool(getattr(c, "mtf_strict", True)):
                return mtf_5m == direction and mtf_15m == direction
            # relaxed: 5m 必须同向；15m 不能反向（允许 0=数据不足 或同向）
            return mtf_5m == direction and mtf_15m != -direction

        # 4) 反转确认：价格必须站在 EMA_entry 同侧（更敏感，用于更早确认反转）
        price_above_ema = price > ema_entry
        price_below_ema = price < ema_entry

        # 5) 不追极端：价格相对 EMA_slow 的距离不能过大（避免追涨杀跌被反打）
        #    dist_atr = |price-ema_entry|/ATR
        _atr = float(atr)
        dist_atr = abs(float(price) - float(ema_entry)) / (_atr if _atr > 1e-12 else 1e-12)
        ema_dist_ok = dist_atr <= float(c.max_ema_dist_atr)

        # 6) ADX 最低门槛：太弱的趋势直接不交易（评分只负责“强弱排序”）
        adx_gate_ok = adx >= float(c.adx_gate_min)

        # ── Score（强弱连续评分）───────────────────────────────────────
        # ADX：超过 adx_threshold 越多分越高（span 控制“上满分”的宽度）
        adx_span = max(1e-9, float(c.adx_score_span))
        s_adx = _clip01((float(adx) - float(c.adx_threshold)) / adx_span)

        # dist_atr：越接近 EMA 越好，超过 max_ema_dist_atr 记 0 分
        s_dist = _clip01(1.0 - (float(dist_atr) / max(1e-9, float(c.max_ema_dist_atr))))

        s_rsi_long  = _rsi_score(rsi, float(c.rsi_score_center_long),  float(c.rsi_score_span))
        s_rsi_short = _rsi_score(rsi, float(c.rsi_score_center_short), float(c.rsi_score_span))

        w_adx  = float(c.score_w_adx)
        w_dist = float(c.score_w_dist)
        w_rsi  = float(c.score_w_rsi)
        w_sum  = max(1e-9, (w_adx + w_dist + w_rsi))

        score_long  = (w_adx * s_adx + w_dist * s_dist + w_rsi * s_rsi_long)  / w_sum
        score_short = (w_adx * s_adx + w_dist * s_dist + w_rsi * s_rsi_short) / w_sum

        # ── Fast Chase（快速追涨/追跌）：只在极端动量时允许追单 ─────────────
        # roc_inv = close.shift(w) / close  → return_w = close/close.shift(w) - 1 = (1/roc_inv) - 1
        mom = float("nan")
        if roc_inv and not np.isnan(float(roc_inv)) and abs(float(roc_inv)) > 1e-12:
            mom = (1.0 / float(roc_inv)) - 1.0
        info["momentum"] = mom
        info["dist_atr"] = float(dist_atr)

        def _mtf_relaxed_ok(direction: int) -> bool:
            return mtf_5m == direction and mtf_15m != -direction

        # 计算 1m 即时涨跌幅（比 ADX/ROC 更及时，适合追单）
        ret_1m = float("nan")
        down_1m = float("nan")
        up_1m = float("nan")
        try:
            c0 = float(df["close"].iloc[-1])
            c1 = float(df["close"].iloc[-2])
            if c1 > 1e-12:
                ret_1m = (c0 / c1) - 1.0
                lo = float(df["low"].iloc[-1])
                hi = float(df["high"].iloc[-1])
                down_1m = (lo / c1) - 1.0
                up_1m = (hi / c1) - 1.0
        except Exception:
            pass
        info["ret_1m"] = ret_1m
        info["down_1m"] = down_1m
        info["up_1m"] = up_1m

        chase_enabled = bool(getattr(c, "chase_enabled", True))
        chase_dist_min = float(getattr(c, "chase_dist_atr_min", 4.5))
        chase_dist_ok = float(dist_atr) >= chase_dist_min

        # 动量门槛：满足任一即可（1m 突发 或 5m 走势）
        # 用 high/low 相对前收的幅度捕捉“插针式崩盘/拉升”（close-to-close 会漏掉）
        chase_down_ok = (not np.isnan(down_1m)) and (down_1m <= -float(getattr(c, "chase_down_1m_min_pct", 0.0035)))
        chase_up_ok = (not np.isnan(up_1m)) and (up_1m >= float(getattr(c, "chase_up_1m_min_pct", 0.0035)))
        chase_mom_ok = (not np.isnan(mom)) and (abs(mom) >= float(getattr(c, "chase_mom_min_pct", 0.006)))

        # ADX 可选：默认不作为硬 gate（崩盘初期 ADX 往往滞后偏低）
        if bool(getattr(c, "chase_use_adx", False)):
            chase_adx_ok = float(adx) >= float(getattr(c, "chase_adx_min", 25.0))
        else:
            chase_adx_ok = True

        # chase 评分：ret_1m + mom + dist 越大越高（0~1）
        if not np.isnan(down_1m) and down_1m < 0:
            s_down = _clip01((abs(down_1m) - float(getattr(c, "chase_down_1m_min_pct", 0.0035))) / max(1e-9, float(getattr(c, "chase_1m_span", 0.01))))
        else:
            s_down = 0.0
        if not np.isnan(up_1m) and up_1m > 0:
            s_up = _clip01((abs(up_1m) - float(getattr(c, "chase_up_1m_min_pct", 0.0035))) / max(1e-9, float(getattr(c, "chase_1m_span", 0.01))))
        else:
            s_up = 0.0
        s_mom = _clip01((abs(mom) - float(getattr(c, "chase_mom_min_pct", 0.006))) / max(1e-9, float(getattr(c, "chase_mom_span", 0.015)))) if not np.isnan(mom) else 0.0
        s_dist = _clip01((float(dist_atr) - chase_dist_min) / max(1e-9, float(getattr(c, "chase_dist_span", 6.0))))
        chase_score = (0.45 * max(s_down, s_up) + 0.35 * s_mom + 0.20 * s_dist)

        if chase_enabled and chase_dist_ok and (chase_down_ok or chase_up_ok or chase_mom_ok) and chase_adx_ok:
            if (chase_down_ok or (not np.isnan(mom) and mom < 0.0 and chase_mom_ok)):
                chase_short_gate = (
                    (not bool(c.long_only))
                    and st_dir == -1.0
                    and _mtf_relaxed_ok(-1)
                )
                if chase_short_gate and chase_score >= float(getattr(c, "chase_score_threshold", 0.60)):
                    info["signal_direction"] = -1
                    info["entry_score"] = float(chase_score)
                    info["alpha_type"] = "chase"
                    return df, info
            if (chase_up_ok or (not np.isnan(mom) and mom > 0.0 and chase_mom_ok)):
                chase_long_gate = (
                    st_dir == 1.0
                    and _mtf_relaxed_ok(1)
                )
                if chase_long_gate and chase_score >= float(getattr(c, "chase_score_threshold", 0.60)):
                    info["signal_direction"] = 1
                    info["entry_score"] = float(chase_score)
                    info["alpha_type"] = "chase"
                    return df, info

        # 如果是 transition，直接不交易（避免制度不明时反复进出）
        if regime == "transition":
            return df, info

        # ── Regime switch: trend-follow vs mean-reversion ───────────────
        if regime == "range":
            # mean-reversion：只在 ADX 低的震荡里做（避免逆势抄底抄顶）
            mr_adx_ok = float(adx) <= float(c.mr_adx_max)
            mr_atr_ok = float(atr) >= float(c.mr_atr_min_usdt)
            # 距离均值必须足够大才入场（否则没利润空间覆盖手续费）
            mr_dist_ok = float(dist_atr) >= float(c.mr_entry_dist_atr)

            # 震荡做多：价格显著低于 EMA_slow 且 RSI 偏低（超卖）
            mr_long_gate = (
                mr_adx_ok
                and mr_atr_ok
                and mr_dist_ok
                and price < ema_slow
                and float(c.mr_rsi_long_max) >= float(rsi)
            )
            # 震荡做空：价格显著高于 EMA_slow 且 RSI 偏高（超买）
            mr_short_gate = (
                (not bool(c.long_only))
                and mr_adx_ok
                and mr_atr_ok
                and mr_dist_ok
                and price > ema_slow
                and float(rsi) >= float(c.mr_rsi_short_min)
            )

            # 震荡评分：距离越大分越高（更有回归空间），RSI 越极端分越高
            s_mr_dist = _clip01((float(dist_atr) - float(c.mr_entry_dist_atr)) / max(1e-9, float(c.mr_dist_span)))
            # RSI 极端：long 想更低、short 想更高
            s_mr_rsi_long = _clip01((float(c.mr_rsi_long_max) - float(rsi)) / max(1e-9, float(c.mr_rsi_span)))
            s_mr_rsi_short = _clip01((float(rsi) - float(c.mr_rsi_short_min)) / max(1e-9, float(c.mr_rsi_span)))

            w_d = float(c.mr_score_w_dist)
            w_r = float(c.mr_score_w_rsi)
            w_s = max(1e-9, w_d + w_r)
            mr_score_long = (w_d * s_mr_dist + w_r * s_mr_rsi_long) / w_s
            mr_score_short = (w_d * s_mr_dist + w_r * s_mr_rsi_short) / w_s

            if mr_long_gate and mr_score_long >= float(c.mr_entry_score_threshold):
                info["signal_direction"] = 1
                info["entry_score"] = float(mr_score_long)
                info["alpha_type"] = "range"
            elif mr_short_gate and mr_score_short >= float(c.mr_entry_score_threshold):
                info["signal_direction"] = -1
                info["entry_score"] = float(mr_score_short)
                info["alpha_type"] = "range"

        else:
            # trend-follow：原 gate + score
            long_gate = (
                st_dir == 1.0
                and _mtf_ok(1)
                and atr_ok
                and chop_ok
                and ema_dist_ok
                and adx_gate_ok
                and price_above_ema
                and float(c.rsi_long_min) <= rsi <= float(c.rsi_long_max)
            )
            short_gate = (
                (not bool(c.long_only))
                and st_dir == -1.0
                and _mtf_ok(-1)
                and atr_ok
                and chop_ok
                and ema_dist_ok
                and adx_gate_ok
                and price_below_ema
                and float(c.rsi_short_min) <= rsi <= float(c.rsi_short_max)
            )

            if long_gate and score_long >= float(c.entry_score_threshold):
                info["signal_direction"] = 1
                info["entry_score"] = float(score_long)
                info["alpha_type"] = "trend"
            elif short_gate and score_short >= float(c.entry_score_threshold):
                info["signal_direction"] = -1
                info["entry_score"] = float(score_short)
                info["alpha_type"] = "trend"

        return df, info

    def set_cooldown(self, bars: int) -> None:
        self._cooldown = max(0, int(bars))


# ===========================================================================
# ExitController — 出场管理
# ===========================================================================

class ExitController:
    """
    三道出场逻辑（优先级从高到低）：
      1. Hard SL            — sl_pct 亏损立即触发，无 min_hold 约束
      2. EMA Structural     — 价格越过 EMA_slow ± exit_ema_atr_mult × ATR
      3. ATR Trailing Stop  — 浮盈 ≥ trail_activate_atr × ATR 后激活，
                              从峰值回撤 exit_trail_atr × ATR 触发平仓
    """

    def __init__(self, cfg: Any) -> None:
        self._c          = cfg
        self._best_price: Optional[float] = None

    def reset(self) -> None:
        self._best_price = None

    def __call__(self, df: pd.DataFrame, info: Dict) -> Tuple[pd.DataFrame, Dict]:
        ts: TradeState = info["trade_state"]
        curr_side      = int(ts.last_side)

        if curr_side == 0:
            info["exit_signal"] = None
            return df, info

        ft = info["features"]
        info["exit_signal"] = self._check(
            self._c, ts, curr_side,
            ft["price"], ft["atr"], ft["ema_slow"],
        )
        return df, info

    def _check(self, c, ts: TradeState, curr_side: int,
               price: float, atr: float, ema_slow: float) -> Optional[float]:
        if ts.entry_price is None or ts.entry_price <= 0:
            return None

        # 追踪最佳价格
        if self._best_price is None:
            self._best_price = price
        elif curr_side ==  1 and price > self._best_price:
            self._best_price = price
        elif curr_side == -1 and price < self._best_price:
            self._best_price = price

        pnl_pct = (price - ts.entry_price) / ts.entry_price * curr_side
        # ROI on margin = price_pnl_pct × leverage
        roi = pnl_pct * max(1, ts.entry_leverage)

        # ── Range mean-reversion exits ─────────────────────────────────
        if getattr(ts, "entry_alpha_type", "trend") == "range":
            # 0) 回到均值（EMA_slow）就收割：震荡策略不靠“追趋势”
            if not np.isnan(ema_slow):
                if curr_side == 1 and price >= ema_slow:
                    return -float(curr_side)
                if curr_side == -1 and price <= ema_slow:
                    return -float(curr_side)

            # 1) Hard TP / SL（震荡用更小更快的 ROI%）
            if roi >= float(c.range_tp_roi_pct) / 100.0:
                return -float(curr_side)
            if roi <= -float(c.range_sl_roi_pct) / 100.0:
                return -float(curr_side)

            # 震荡单不启用结构止损/追踪止损（避免被噪声反复扫）
            return None

        # ── Fast chase exits ───────────────────────────────────────────
        if getattr(ts, "entry_alpha_type", "trend") == "chase":
            # 1) Hard TP/SL（更快更紧）
            if roi >= float(c.chase_tp_roi_pct) / 100.0:
                return -float(curr_side)
            if roi <= -float(c.chase_sl_roi_pct) / 100.0:
                return -float(curr_side)
            # 2) 时间止损：不延续就走（快速反应）
            if ts.hold_bars >= int(c.chase_max_hold_bars):
                return -float(curr_side)
            return None

        # ── Trend-follow exits ─────────────────────────────────────────
        # 1. Hard TP / SL（无 min_hold 约束，均基于保证金 ROI %）
        if roi >= float(c.tp_roi_pct) / 100.0:
            return -float(curr_side)
        if roi <= -float(c.sl_roi_pct) / 100.0:
            return -float(curr_side)

        # min_hold 保护：以下两道出场等待最小 bar 数
        if ts.hold_bars < int(c.min_hold_bars):
            return None

        # 2. EMA Structural Reversal
        if not np.isnan(ema_slow) and not np.isnan(atr) and atr > 0:
            buf = atr * float(c.exit_ema_atr_mult)
            if curr_side ==  1 and price < ema_slow - buf:
                return -float(curr_side)
            if curr_side == -1 and price > ema_slow + buf:
                return -float(curr_side)

        # 3. ATR Trailing Stop
        if not np.isnan(atr) and atr > 0 and self._best_price is not None:
            best_profit = (
                (self._best_price - ts.entry_price) if curr_side == 1
                else (ts.entry_price - self._best_price)
            )
            if best_profit >= atr * float(c.trail_activate_atr):
                trail_dist = atr * float(c.exit_trail_atr)
                if curr_side ==  1 and price < self._best_price - trail_dist:
                    return -float(curr_side)
                if curr_side == -1 and price > self._best_price + trail_dist:
                    return -float(curr_side)

        return None


# ===========================================================================
# PositionSizer — 仓位计算（margin_pct）
# ===========================================================================

class PositionSizer:
    """
    保证金百分比仓位计算
      notional = equity × margin_pct × leverage
      quantity = notional / price
    """

    def __init__(self, cfg: Any) -> None:
        self._c = cfg

    def __call__(self, df: pd.DataFrame, info: Dict) -> Tuple[pd.DataFrame, Dict]:
        c      = self._c
        equity = float(info.get("equity") or 0.0)
        price  = info["features"]["price"]

        lev = max(1, min(int(c.leverage or 1), int(c.max_leverage)))

        if equity <= 0 or price <= 0:
            info["sizing"] = {
                "quantity": 0.0, "leverage": lev,
                "notional": 0.0, "margin_usdt": 0.0,
            }
            return df, info

        pct      = max(0.0, float(c.margin_pct or 0.0))
        notional = equity * pct * float(lev)
        quantity = notional / price
        quantity = max(quantity, float(c.min_quantity))
        quantity = round(quantity, int(c.quantity_precision))
        notional = quantity * price

        info["sizing"] = {
            "quantity":    float(quantity),
            "leverage":    lev,
            "notional":    float(notional),
            "margin_usdt": float(notional / lev if lev > 0 else 0.0),
        }
        return df, info


# ===========================================================================
# AdaptiveTrendFusionStrategy — 配置 + 主流程
# ===========================================================================

class AdaptiveTrendFusionStrategy(Strategy):
    """
    Adaptive Trend Fusion — Supertrend + MTF EMA(5m/15m) + ADX + ATR trailing + TP/SL.

    入场：Supertrend(1m) 方向 + 5m/15m EMA 方向全部一致 + ADX + RSI 四重过滤
    出场：Hard TP/SL (ROI%) → EMA Structural → ATR Trailing Stop
    """

    # ── 策略元信息 ──────────────────────────────────────────────────────
    name:         str       = Field(default="adaptive_trend_fusion")
    description:  str       = Field(default="Supertrend + MTF EMA 趋势跟踪：减少假信号")
    factor_names: List[str] = Field(default=["ema", "rsi", "adx", "atr", "supertrend", "chop"])

    # ── 交易参数 ────────────────────────────────────────────────────────
    symbol:             str   = Field(default="BTCUSDT")
    leverage:           int   = Field(default=5)
    quantity:           float = Field(default=0.02)
    quantity_precision: int   = Field(default=3)
    min_quantity:       float = Field(default=0.001)
    long_only:          bool  = Field(default=False)
    fee_rate:           float = Field(default=DEFAULT_TAKER_FEE)

    # ── 仓位管理 ────────────────────────────────────────────────────────
    margin_pct:  float = Field(
        default=0.5,
        description="每笔保证金占净值比例；notional = equity × margin_pct × leverage",
    )
    max_leverage: int  = Field(default=10, description="杠杆上限，防止计算结果超出交易所限制")

    # ── 技术指标 ────────────────────────────────────────────────────────
    ema_entry_period:   int   = Field(default=100, description="入场确认 EMA（更敏感，用于更早确认趋势反转）")
    ema_slow_period:    int   = Field(default=200, description="EMA慢线，用于结构止损判断（更稳）")
    adx_period:         int   = Field(default=14)
    adx_threshold:      float = Field(default=40.0, description="ADX 最低趋势强度阈值，40+ 才是真正强趋势")
    adx_gate_min:       float = Field(default=25.0, description="ADX gate 最低门槛；低于此值趋势太弱，直接禁止开仓")
    adx_score_span:     float = Field(default=20.0, description="ADX 评分跨度；(adx-adx_threshold)/span 映射到 0~1")
    rsi_period:         int   = Field(default=14)
    atr_period:         int   = Field(default=14)
    atr_min_usdt:            float = Field(default=45.0, description="ATR 最低阈值(USDT)；调低→更容易开仓（注意手续费）")
    # Fast chase uses ROC factor
    chase_mom_window:        int   = Field(default=5,   description="Fast chase 动量窗口（ROC window, 1m）")
    max_ema_dist_atr:         float = Field(default=3.0, description="开仓时 price 与 EMA_slow 最大允许距离(ATR倍数)；过度延伸(>3ATR)禁止追单")
    chop_period:             int   = Field(default=14,  description="CHOP 周期；通常用 14")
    chop_threshold:          float = Field(default=50.0, description="(兼容) 旧的 CHOP 阈值；当前实际使用 chop_trend_max")
    chop_trend_max:          float = Field(default=52.0, description="制度切换：trend 条件 chop<=该值（调高→趋势段更宽→交易更多）")
    chop_range_min:          float = Field(default=60.0, description="制度切换：range 条件 chop>=该值（调低→震荡段更宽→交易更多）")
    supertrend_period:       int   = Field(default=10,  description="Supertrend ATR 周期")
    supertrend_mult:         float = Field(default=3.0, description="Supertrend ATR 倍数（Binance/TV 常用 3）；越大翻转越少")
    supertrend_confirm_bars: int   = Field(default=3,   description="Supertrend 方向需连续保持 N 根 bar 才允许入场；调低→更频繁")
    mtf_5m_period:           int   = Field(default=20,  description="5m EMA 周期；严格模式：0=不通过")
    mtf_15m_period:          int   = Field(default=14,  description="15m EMA 周期；400根窗口÷15=26根，需 period+2≤26；严格模式：0=不通过")
    mtf_strict:              bool  = Field(default=False, description="MTF 过滤强度：True=5m/15m必须同向；False=5m同向且15m不反向（更频繁）")

    # ── 入场条件 ────────────────────────────────────────────────────────
    rsi_long_min:   float = Field(default=42.0, description="做多 RSI 下限（需有上行动能，避免超卖反弹假信号）")
    rsi_long_max:   float = Field(default=62.0, description="做多 RSI 上限（不追顶，RSI>62 时多头动能可能过热）")
    rsi_short_min:  float = Field(default=38.0, description="做空 RSI 下限（不追底，RSI<38 时空头动能可能衰竭）")
    rsi_short_max:  float = Field(default=58.0, description="做空 RSI 上限（需有下行动能）")

    # ── Gate + Score 入场评分 ───────────────────────────────────────────
    entry_score_threshold: float = Field(default=0.68, description="入场评分阈值；越高越保守，交易次数越少")
    score_w_adx:           float = Field(default=0.45, description="评分权重：ADX 趋势强度")
    score_w_dist:          float = Field(default=0.35, description="评分权重：距离 EMA 的延伸程度(ATR归一化)")
    score_w_rsi:           float = Field(default=0.20, description="评分权重：RSI 动能健康度")
    rsi_score_center_long: float = Field(default=52.0, description="RSI 评分中心（做多）")
    rsi_score_center_short:float = Field(default=48.0, description="RSI 评分中心（做空）")
    rsi_score_span:        float = Field(default=18.0, description="RSI 评分跨度；|rsi-center|/span 映射到 0~1")

    # ── Range(震荡) 子策略参数：Mean-Reversion ─────────────────────────
    mr_adx_max:             float = Field(default=25.0, description="震荡子策略：ADX 上限；高于此值认为可能趋势化，禁止逆势均值回归")
    mr_atr_min_usdt:        float = Field(default=45.0, description="震荡子策略：ATR 最低阈值(USDT)")
    mr_entry_dist_atr:      float = Field(default=1.4, description="震荡子策略：入场需 price 偏离 EMA_slow 至少 N×ATR（调低→更频繁）")
    mr_entry_score_threshold: float = Field(default=0.65, description="震荡子策略：入场评分阈值（调低→更频繁）")
    mr_dist_span:           float = Field(default=2.0,  description="震荡子策略：距离评分跨度；(dist-阈值)/span → 0~1")
    mr_rsi_long_max:        float = Field(default=38.0, description="震荡做多：RSI 必须 <= 该值（超卖）")
    mr_rsi_short_min:       float = Field(default=62.0, description="震荡做空：RSI 必须 >= 该值（超买）")
    mr_rsi_span:            float = Field(default=12.0, description="震荡 RSI 评分跨度")
    mr_score_w_dist:        float = Field(default=0.65, description="震荡评分权重：距离")
    mr_score_w_rsi:         float = Field(default=0.35, description="震荡评分权重：RSI 极端程度")

    # 震荡子策略出场 ROI（更小更快）
    range_tp_roi_pct:       float = Field(default=6.0, description="震荡子策略硬止盈：保证金 ROI %")
    range_sl_roi_pct:       float = Field(default=6.0, description="震荡子策略硬止损：保证金 ROI %")

    # ── Fast chase（快速追涨/追跌）参数：极端动量才触发 ────────────────
    chase_enabled:          bool  = Field(default=True, description="是否启用 fast chase（极端动量追涨/追跌）")
    chase_dist_atr_min:     float = Field(default=6.0,  description="触发门槛：|price-EMA|/ATR ≥ 该值 才允许追")
    chase_dist_span:        float = Field(default=6.0,  description="距离评分跨度")
    chase_mom_min_pct:      float = Field(default=0.006,description="触发门槛：|return_w| ≥ 该值（例如 0.6%/5min）")
    chase_mom_span:         float = Field(default=0.015,description="动量评分跨度")
    chase_ret_1m_min_pct:   float = Field(default=0.0035, description="触发门槛：|1m return| ≥ 该值（例如 0.35%/1min）")
    chase_ret_1m_span:      float = Field(default=0.01,   description="1m return 评分跨度")
    chase_down_1m_min_pct:  float = Field(default=0.0035, description="触发门槛：low/prev_close 下破幅度 ≥ 该值（崩盘插针）")
    chase_up_1m_min_pct:    float = Field(default=0.0035, description="触发门槛：high/prev_close 上破幅度 ≥ 该值（拉升插针）")
    chase_1m_span:          float = Field(default=0.01,   description="1m 插针幅度评分跨度")
    chase_use_adx:          bool  = Field(default=False,  description="追单是否使用 ADX 作为硬 gate（默认 False，因为 ADX 滞后）")
    chase_adx_min:          float = Field(default=25.0, description="追单时 ADX 最低门槛（chase_use_adx=True 时生效）")
    chase_score_threshold:  float = Field(default=0.60, description="追单评分阈值（越高越少做）")
    chase_tp_roi_pct:       float = Field(default=12.0, description="追单硬止盈：保证金 ROI %（快进快出）")
    chase_sl_roi_pct:       float = Field(default=4.0,  description="追单硬止损：保证金 ROI %（更紧）")
    chase_max_hold_bars:    int   = Field(default=20,   description="追单最大持仓 bars（超时平仓）")

    # ── 出场参数 ────────────────────────────────────────────────────────
    tp_roi_pct:         float = Field(default=20.0,
        description="硬性止盈：保证金 ROI 上限 %（UPnL/margin × 100）；无 min_hold 约束；价格距离 = tp_roi_pct/100/leverage")
    sl_roi_pct:         float = Field(default=10.0,
        description="硬性止损：保证金 ROI 下限 %（UPnL/margin × 100）；无 min_hold 约束；价格距离 = sl_roi_pct/100/leverage")
    exit_ema_atr_mult:  float = Field(default=3.0,
        description="EMA 结构止损缓冲（ATR 倍数）；1m BTC 均值 ATR≈43 USDT → 3× ≈ 129 USDT")
    trail_activate_atr: float = Field(default=3.0,
        description="ATR trailing 激活门槛；浮盈 ≥ 3×ATR ≈ 129 USDT(0.19%) 后开始追踪")
    exit_trail_atr:     float = Field(default=4.0,
        description="ATR trailing 距离；从峰值回撤 4×ATR ≈ 173 USDT(0.26%) 触发平仓")

    # ── 风控 ────────────────────────────────────────────────────────────
    min_hold_bars: int = Field(default=60,
        description="最小持仓 bar 数；EMA 结构止损和 trailing stop 在此之前不触发")
    cooldown_bars: int = Field(default=60,
        description="平仓后冷却 bar 数（1m bar）；调低→更频繁进出（注意手续费）")

    # ── 兼容字段（_empty_result 依赖）──────────────────────────────────
    min_leverage: int = Field(default=1)

    # ==================================================================
    # 初始化
    # ==================================================================

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._trade_state     = TradeState()
        self._feature_engine  = FeatureEngine(self)
        self._signal_engine   = SignalEngine(self)
        self._exit_controller = ExitController(self)
        self._position_sizer  = PositionSizer(self)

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

        # ── Step 0: 计算技术指标 ─────────────────────────────────────
        await factor_manager("ema", df, periods=[self.ema_entry_period, self.ema_slow_period])
        await factor_manager("rsi", df)
        await factor_manager("atr", df)
        await factor_manager("adx", df)
        await factor_manager("chop", df, periods=[self.chop_period])
        await factor_manager("roc", df, windows=[self.chase_mom_window])
        await factor_manager(
            "supertrend", df,
            periods=[self.supertrend_period],
            multipliers=[self.supertrend_mult],
        )

        # Warmup 检查
        min_bars = max(self.ema_entry_period, self.ema_slow_period, self.adx_period,
                       self.rsi_period, self.atr_period,
                       self.supertrend_period) + 10
        if df is None or df.empty or len(df) < min_bars:
            return self._empty_result()
        if PRICE_COL not in df.columns:
            return self._empty_result()

        # ── Step 1: 构建 info ────────────────────────────────────────
        curr_side = 1 if current_pos > 0 else (-1 if current_pos < 0 else 0)
        ts        = self._trade_state
        info: Dict[str, Any] = {
            "current_pos":  current_pos,
            "equity":       equity,
            "curr_side":    curr_side,
            "trade_state":  ts,
            # 多时间框架 EMA 方向（+1 / -1 / 0=数据不足）
            "mtf_5m_dir":   _compute_mtf_ema_dir(df, "5min",  self.mtf_5m_period),
            "mtf_15m_dir":  _compute_mtf_ema_dir(df, "15min", self.mtf_15m_period),
        }

        # ── Step 2: 特征提取 ─────────────────────────────────────────
        df, info = self._feature_engine(df, info)
        ft    = info["features"]
        price = ft["price"]
        atr   = ft["atr"]
        chop  = ft.get("chop", float("nan"))

        # ── Regime: trend / range / transition ───────────────────────
        # 使用 CHOP 做制度切换：
        # - chop <= chop_trend_max   → 趋势（启用 trend-follow gate+score）
        # - chop >= chop_range_min   → 震荡（启用 mean-reversion 子策略）
        # - 中间区间                 → transition（不交易）
        regime = "n/a"
        try:
            if not np.isnan(float(chop)):
                if float(chop) <= float(self.chop_trend_max):
                    regime = "trend"
                elif float(chop) >= float(self.chop_range_min):
                    regime = "range"
                else:
                    regime = "transition"
        except Exception:
            regime = "n/a"
        info["regime"] = regime

        # ── Step 3: 更新 hold_bars / last_side ──────────────────────
        if curr_side != 0:
            if ts.last_side == curr_side:
                ts.hold_bars += 1
            else:
                # 新持仓刚开（第一个有持仓的 bar）
                ts.hold_bars = 1
                ts.last_side = curr_side
                self._exit_controller.reset()
        else:
            if ts.last_side != 0:
                # 刚平仓 → 触发冷却，重置 exit 追踪
                self._signal_engine.set_cooldown(self.cooldown_bars)
                self._exit_controller.reset()
                ts.entry_alpha_type = "none"
                ts.entry_regime = "n/a"
            ts.hold_bars = 0
            ts.last_side = 0

        # ── Step 4: 出场检查（持仓中）───────────────────────────────
        df, info = self._exit_controller(df, info)
        exit_sig = info.get("exit_signal")

        # ── Step 5: 入场信号（无持仓时）─────────────────────────────
        df, info = self._signal_engine(df, info)
        new_sig  = int(info.get("signal_direction", 0))

        # ── Step 6: 信号合并 + 构建订单 ─────────────────────────────
        signal_name  = "HOLD"
        order: Optional[Dict] = None
        meta:  Dict[str, Any] = {}
        final_signal = 0

        if curr_side != 0 and exit_sig is not None:
            # 平仓
            close_side = "SELL" if curr_side == 1 else "BUY"
            close_qty  = round(abs(current_pos), self.quantity_precision)
            if close_qty > 0:
                order = {
                    "symbol":        self.symbol,
                    "side":          close_side,
                    "type":          "MARKET",
                    "quantity":      close_qty,
                    "position_side": "BOTH",
                    "reduce_only":   True,
                }
            signal_name  = "CLOSE"
            final_signal = 0

        elif curr_side == 0 and new_sig != 0:
            # 开仓
            df, info = self._position_sizer(df, info)
            sizing   = info["sizing"]
            qty      = sizing["quantity"]
            alpha_type = str(info.get("alpha_type") or "trend")
            ts.entry_alpha_type = alpha_type
            ts.entry_regime = str(info.get("regime") or "n/a")

            order = {
                "symbol":        self.symbol,
                "side":          "BUY" if new_sig == 1 else "SELL",
                "type":          "MARKET",
                "quantity":      qty,
                "position_side": "BOTH",
            }

            # 附加参考 TP/SL 价格（记录用，策略层出场以 ExitController 为准）
            # range/chase/trend 使用不同 ROI 参数
            _lev = max(1, int(self.leverage))
            if alpha_type == "range":
                _sl = float(self.range_sl_roi_pct)
                _tp = float(self.range_tp_roi_pct)
            elif alpha_type == "chase":
                _sl = float(self.chase_sl_roi_pct)
                _tp = float(self.chase_tp_roi_pct)
            else:
                _sl = float(self.sl_roi_pct)
                _tp = float(self.tp_roi_pct)
            sl_dist  = price * _sl / 100.0 / _lev
            tp_dist  = price * _tp / 100.0 / _lev
            sl_price = round(price - sl_dist if new_sig == 1 else price + sl_dist, 2)
            tp_price = round(price + tp_dist if new_sig == 1 else price - tp_dist, 2)
            order["tp_sl_mode"]  = "PRICE"
            order["stop_loss"]   = sl_price
            order["take_profit"] = tp_price
            meta.update({"sl_price": sl_price, "tp_price": tp_price,
                         "sl_distance": round(sl_dist, 2),
                         "tp_distance": round(tp_dist, 2)})
            meta["alpha_type"] = alpha_type

            meta["fee"]    = compute_fee_info(price, qty, 0.0, 0.0, self.fee_rate)
            ts.pending_fill   = True
            ts.entry_leverage = int(self.leverage)
            signal_name  = "LONG" if new_sig == 1 else "SHORT"
            final_signal = new_sig

        # 确保 sizing 存在（HOLD / CLOSE 路径）
        if "sizing" not in info:
            df, info = self._position_sizer(df, info)
        sizing = info["sizing"]

        # ── Step 7: 日志字段 ─────────────────────────────────────────
        st_tag = f"{self.supertrend_period}_{int(self.supertrend_mult * 10)}"
        factor_cols = [
            f"ema_{self.ema_entry_period}",
            f"ema_{self.ema_slow_period}",
            f"rsi_{self.rsi_period}",
            f"adx_{self.adx_period}",
            f"atr_{self.atr_period}",
            f"chop_{self.chop_period}",
            f"roc_{self.chase_mom_window}",
            f"supertrend_dir_{st_tag}",
        ]
        factors_json = build_factors_json(df, factor_cols, extra={
            "hold_bars":          ts.hold_bars,
            "cooldown_remaining": self._signal_engine._cooldown,
            "signal_dir":         final_signal,
            "entry_score":        info.get("entry_score"),
            "dist_atr":           info.get("dist_atr"),
            "momentum":           info.get("momentum"),
            "ret_1m":             info.get("ret_1m"),
            "down_1m":            info.get("down_1m"),
            "up_1m":              info.get("up_1m"),
            "regime":             info.get("regime"),
            "alpha_type":         info.get("alpha_type"),
            "mtf_5m_dir":         info.get("mtf_5m_dir",  0),
            "mtf_15m_dir":        info.get("mtf_15m_dir", 0),
        })
        meta["factors_json"] = factors_json

        current_atr = float(atr) if not np.isnan(atr) else 0.0

        return {
            "signal":       signal_name,
            "order":        order,
            "leverage":     int(self.leverage),
            "sizing":       sizing,
            "atr":          current_atr,
            "meta":         meta,
            "factors_json": factors_json,
            "risk": {
                "cooldown_remaining": self._signal_engine._cooldown,
                "consecutive_losses": 0,
                "loss_pause_bars":    0,
                "hold_bars":          ts.hold_bars,
                "regime":             str(info.get("regime") or "n/a"),
                "alpha_score":        float(info.get("entry_score") or 0.0),
                "alpha_type":         str(info.get("alpha_type") or ("trend" if final_signal != 0 else "none")),
            },
            "trailing_stop": {
                "active":        False,
                "should_update": False,
                "sl_price":      None,
                "best_price":    self._exit_controller._best_price,
                "entry_price":   ts.entry_price,
            },
            "decision_trace": [],
        }

    # ==================================================================
    # _empty_result — warmup / 异常路径返回
    # ==================================================================

    def _empty_result(
        self,
        info: Optional[Dict] = None,
        *,
        factors_json: Optional[str] = None,
    ) -> Dict[str, Any]:
        ts = self._trade_state
        return {
            "signal":   "HOLD",
            "order":    None,
            "leverage": self.min_leverage,
            "sizing":   {"quantity": 0.0, "leverage": self.min_leverage, "notional": 0.0},
            "atr":      0.0,
            "meta":     {},
            "factors_json": factors_json if factors_json is not None else "{}",
            "risk": {
                "cooldown_remaining": self._signal_engine._cooldown,
                "consecutive_losses": 0,
                "loss_pause_bars":    0,
                "hold_bars":          ts.hold_bars,
                "regime":             "n/a",
                "alpha_score":        0.0,
                "alpha_type":         "none",
            },
            "trailing_stop": {
                "active":        False,
                "should_update": False,
                "sl_price":      None,
                "best_price":    None,
                "entry_price":   ts.entry_price,
            },
            "decision_trace": [],
        }
