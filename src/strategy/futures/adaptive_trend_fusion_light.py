"""
Adaptive Trend Fusion Light — 轻量版趋势融合（1m 永续友好）

目标：
- 用“纯 Python 技术指标 + 简单状态机”的方式实现一个可回测/可实盘的轻量策略
- 逻辑参考用户给出的 livetrading_baseline：SMA 主趋势 + EMA 交叉 / 放量突破 / 回调入场 + ADX 市况过滤
- 输出格式与回测引擎兼容：返回 {"signal","order","leverage","atr","risk","meta","factors_json"}

注意：
- 这个策略刻意比 `adaptive_trend_fusion` 更简单，方便你快速迭代阈值与逻辑。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, List

import json
import numpy as np
import pandas as pd
from pydantic import Field

from src.strategy.types import Strategy
from src.strategy.futures._utils import (
    PRICE_COL,
    VOL_COL,
    DEFAULT_TAKER_FEE,
    build_factors_json,
)


# ============================================================
#         技术指标辅助函数（light 版本自带）
# ============================================================

def calculate_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=int(period), adjust=False).mean()


def calculate_sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=int(period)).mean()


def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = (delta.where(delta > 0, 0.0)).rolling(window=int(period)).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=int(period)).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def calculate_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    high_low = high - low
    high_close = (high - close.shift()).abs()
    low_close = (low - close.shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(window=int(period)).mean()


def calculate_adx_simplified(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    # 简化版 ADX（避免依赖外部因子）
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where(plus_dm > 0, 0.0)
    minus_dm = minus_dm.where(minus_dm > 0, 0.0)

    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(window=int(period)).mean()
    atr_safe = atr.replace(0.0, np.nan)
    plus_di = 100.0 * (plus_dm.rolling(window=int(period)).mean() / atr_safe)
    minus_di = 100.0 * (minus_dm.rolling(window=int(period)).mean() / atr_safe)

    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    return dx.rolling(window=int(period)).mean()


def find_swing_points(high: pd.Series, low: pd.Series, lookback: int = 20) -> Tuple[Optional[float], Optional[float]]:
    # 排除当前 bar，避免前瞻
    lb = int(lookback)
    if len(high) < lb + 2:
        return None, None
    hh = high.iloc[-(lb + 1):-1].max()
    ll = low.iloc[-(lb + 1):-1].min()
    return (float(hh) if not pd.isna(hh) else None), (float(ll) if not pd.isna(ll) else None)


def check_volume_surge(volumes: pd.Series, current_vol: float, lookback: int = 20, multiplier: float = 1.5) -> bool:
    lb = int(lookback)
    if len(volumes) < lb:
        return False
    avg_vol = float(volumes.iloc[-lb:].mean())
    if avg_vol <= 0:
        return False
    return float(current_vol) >= avg_vol * float(multiplier)


# ============================================================
#         Adaptive Trend Fusion Light（策略类）
# ============================================================

class AdaptiveTrendFusionLightStrategy(Strategy):
    name: str = Field(default="adaptive_trend_fusion_light", description="策略名称")
    description: str = Field(
        default="轻量趋势融合：SMA 主趋势 + EMA 交叉/放量突破/回调入场 + ADX 市况过滤",
        description="策略描述",
    )
    factor_names: List[str] = Field(
        default=["sma", "ema", "rsi", "atr", "adx"],
        description="light 策略自计算指标（此字段用于框架初始化）",
    )

    # 交易参数
    symbol: str = Field(default="BTCUSDT", description="交易对")
    quantity: float = Field(default=0.04, description="固定下单数量（BTC）")
    leverage: int = Field(default=5, description="固定杠杆")
    quantity_precision: int = Field(default=3, description="数量精度")
    min_quantity: float = Field(default=0.04, description="最小下单数量")

    # 最小持仓
    min_hold_bars: int = Field(default=15, description="最小持仓 bar 数（防噪声反复开平）")

    # 趋势主干
    sma_trend_period: int = Field(default=200, description="主趋势 SMA 周期")
    sma_trend_buf: float = Field(default=0.001, description="SMA 趋势缓冲（0.1%）")
    ema_fast: int = Field(default=20, description="EMA 快线周期")
    ema_slow: int = Field(default=50, description="EMA 慢线周期")

    # ADX 过滤
    adx_period: int = Field(default=14, description="ADX 周期（简化版）")
    adx_threshold: float = Field(default=25.0, description="ADX 阈值（<= 阈值视为震荡，禁止新开仓）")

    # RSI 回调
    rsi_period: int = Field(default=14, description="RSI 周期")
    rsi_oversold: float = Field(default=40.0, description="多头回调 RSI 阈值")
    rsi_overbought: float = Field(default=60.0, description="空头回调 RSI 阈值")

    # 动量突破
    swing_lookback: int = Field(default=20, description="结构高低点回看")
    breakout_buf: float = Field(default=0.0005, description="突破确认缓冲（0.05%）")
    vol_surge_lookback: int = Field(default=20, description="成交量回看")
    vol_surge_multiplier: float = Field(default=1.5, description="成交量放大倍数")

    # TP/SL（简化：用 ROI 模式交给回测引擎处理）
    use_roi_tpsl: bool = Field(default=True, description="是否使用 ROI 模式 TP/SL")
    tp_roi_pct: float = Field(default=15.0, description="止盈 ROI%（5x 下约 +3% 价格）")
    sl_roi_pct: float = Field(default=8.0, description="止损 ROI%（5x 下约 -1.6% 价格）")

    # 执行成本（仅用于 meta 展示）
    fee_rate: float = Field(default=DEFAULT_TAKER_FEE, description="每侧手续费率")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._last_side: int = 0
        self._hold_bars: int = 0
        self._last_ema_fast: Optional[float] = None
        self._last_ema_slow: Optional[float] = None
        self._entry_price: Optional[float] = None

    def _update_hold_state(self, curr_side: int) -> None:
        if curr_side == 0:
            self._hold_bars = 0
            self._last_side = 0
            return
        if curr_side == self._last_side:
            self._hold_bars += 1
        else:
            self._hold_bars = 1
            self._last_side = curr_side

    def _compute_indicators(self, df: pd.DataFrame) -> Dict[str, float]:
        closes = df[PRICE_COL].astype(float)
        highs = df["high"].astype(float) if "high" in df.columns else closes
        lows = df["low"].astype(float) if "low" in df.columns else closes
        vols = df[VOL_COL].astype(float)

        sma_val = float(calculate_sma(closes, self.sma_trend_period).iloc[-1])
        ema_fast_val = float(calculate_ema(closes, self.ema_fast).iloc[-1])
        ema_slow_val = float(calculate_ema(closes, self.ema_slow).iloc[-1])
        rsi_val = float(calculate_rsi(closes, self.rsi_period).iloc[-1])
        adx_val = float(calculate_adx_simplified(highs, lows, closes, self.adx_period).iloc[-1])
        atr_val = float(calculate_atr(highs, lows, closes, int(self.adx_period)).iloc[-1])  # keep same period size

        swing_high, swing_low = find_swing_points(highs, lows, self.swing_lookback)
        vol_surge = check_volume_surge(vols, float(vols.iloc[-1]), self.vol_surge_lookback, self.vol_surge_multiplier)

        return {
            "price": float(closes.iloc[-1]),
            "volume": float(vols.iloc[-1]),
            "sma_trend": sma_val,
            "ema_fast": ema_fast_val,
            "ema_slow": ema_slow_val,
            "rsi": rsi_val,
            "adx": adx_val,
            "atr": atr_val,
            "swing_high": float(swing_high) if swing_high is not None else float("nan"),
            "swing_low": float(swing_low) if swing_low is not None else float("nan"),
            "vol_surge": bool(vol_surge),
        }

    def _generate_raw_side(self, ind: Dict[str, float]) -> int:
        price = ind["price"]
        sma_trend = ind["sma_trend"]
        ema_f = ind["ema_fast"]
        ema_s = ind["ema_slow"]
        rsi = ind["rsi"]
        adx = ind["adx"]

        if any(np.isnan(v) for v in [price, sma_trend, ema_f, ema_s, rsi, adx]):
            return 0

        # 1) ADX 市况过滤：震荡市不开新仓
        adx_filter_active = adx <= float(self.adx_threshold)

        # 2) SMA 趋势方向（只做单边）
        trend_dir = 0
        if price > sma_trend * (1.0 + float(self.sma_trend_buf)):
            trend_dir = 1
        elif price < sma_trend * (1.0 - float(self.sma_trend_buf)):
            trend_dir = -1

        # 3) EMA 交叉信号
        ema_cross = 0
        if self._last_ema_fast is not None and self._last_ema_slow is not None:
            prev_fast_above = float(self._last_ema_fast) > float(self._last_ema_slow)
            curr_fast_above = float(ema_f) > float(ema_s)
            if (not prev_fast_above) and curr_fast_above:
                ema_cross = 1
            elif prev_fast_above and (not curr_fast_above):
                ema_cross = -1
        else:
            ema_cross = 1 if ema_f > ema_s else (-1 if ema_f < ema_s else 0)

        self._last_ema_fast = float(ema_f)
        self._last_ema_slow = float(ema_s)

        # 4) 动量突破（只在非震荡时启用）
        momentum = 0
        if not adx_filter_active:
            sh = ind.get("swing_high", float("nan"))
            sl = ind.get("swing_low", float("nan"))
            if (not np.isnan(sh)) and (not np.isnan(sl)) and bool(ind.get("vol_surge", False)):
                buf = float(self.breakout_buf)
                if price > sh * (1.0 + buf):
                    momentum = 1
                elif price < sl * (1.0 - buf):
                    momentum = -1

        # 5) 回调入场（只在非震荡时启用）
        pullback = 0
        if not adx_filter_active and ema_f > 0:
            price_to_ema = (price - ema_f) / ema_f
            if trend_dir >= 0:
                if -0.005 <= price_to_ema <= 0.01 and rsi < float(self.rsi_oversold):
                    pullback = 1
            if trend_dir <= 0:
                if -0.01 <= price_to_ema <= 0.005 and rsi > float(self.rsi_overbought):
                    pullback = -1

        # 6) 信号优先级：EMA 交叉 > 动量突破 > 回调
        raw = 0
        if not adx_filter_active:
            raw = ema_cross or momentum or pullback

        # 7) 趋势方向过滤（SMA）
        if trend_dir == 1 and raw < 0:
            raw = 0
        if trend_dir == -1 and raw > 0:
            raw = 0
        return int(np.sign(raw))

    def _build_order(
        self,
        target_side: int,
        curr_side: int,
        price: float,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        # HOLD
        if target_side == curr_side:
            return "HOLD", None

        # CLOSE only
        if target_side == 0 and curr_side != 0:
            side = "SELL" if curr_side == 1 else "BUY"
            return "CLOSE", {
                "symbol": self.symbol,
                "side": side,
                "type": "MARKET",
                "quantity": round(float(self.quantity), int(self.quantity_precision)),
                "position_side": "BOTH",
                "reduce_only": True,
            }

        # If flipping, close first (next bar can re-enter)
        if target_side != 0 and curr_side != 0 and target_side != curr_side:
            side = "SELL" if curr_side == 1 else "BUY"
            return "CLOSE", {
                "symbol": self.symbol,
                "side": side,
                "type": "MARKET",
                "quantity": round(float(self.quantity), int(self.quantity_precision)),
                "position_side": "BOTH",
                "reduce_only": True,
            }

        # OPEN
        if target_side != 0 and curr_side == 0:
            side = "BUY" if target_side == 1 else "SELL"
            qty = max(float(self.quantity), float(self.min_quantity))
            qty = round(qty, int(self.quantity_precision))
            order: Dict[str, Any] = {
                "symbol": self.symbol,
                "side": side,
                "type": "MARKET",
                "quantity": qty,
                "position_side": "BOTH",
            }
            if self.use_roi_tpsl:
                order["tp_sl_mode"] = "ROI"
                order["take_profit"] = float(self.tp_roi_pct)
                order["stop_loss"] = float(self.sl_roi_pct)
            self._entry_price = float(price)
            return ("LONG" if target_side == 1 else "SHORT"), order

        return "HOLD", None

    async def __call__(
        self,
        df: pd.DataFrame,
        current_pos: float = 0.0,
        equity: float = 0.0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if df is None or df.empty:
            return {"signal": "HOLD", "order": None}
        if PRICE_COL not in df.columns or VOL_COL not in df.columns:
            return {"signal": "HOLD", "order": None}

        # Ensure enough bars
        max_period = max(
            int(self.sma_trend_period),
            int(self.ema_slow),
            int(self.adx_period),
            int(self.rsi_period),
            int(self.swing_lookback),
        )
        if len(df) < max_period + 10:
            return {"signal": "HOLD", "order": None}

        curr_side = 1 if current_pos > 0 else (-1 if current_pos < 0 else 0)
        self._update_hold_state(curr_side)

        ind = self._compute_indicators(df)
        price = float(ind["price"])

        # Generate target side
        target_side = self._generate_raw_side(ind)

        # Min-hold: block close/flip until hold reaches threshold
        if curr_side != 0 and int(self.min_hold_bars) > 0:
            if (target_side == 0 or target_side != curr_side) and self._hold_bars < int(self.min_hold_bars):
                target_side = curr_side

        signal, order = self._build_order(target_side, curr_side, price)

        # Build a compact factors snapshot (for dashboard / analysis)
        factors_payload = {
            "price": price,
            "sma_trend": ind.get("sma_trend"),
            "ema_fast": ind.get("ema_fast"),
            "ema_slow": ind.get("ema_slow"),
            "rsi": ind.get("rsi"),
            "adx": ind.get("adx"),
            "atr": ind.get("atr"),
            "swing_high": ind.get("swing_high"),
            "swing_low": ind.get("swing_low"),
            "vol_surge": ind.get("vol_surge"),
            "hold_bars": self._hold_bars,
        }
        factors_json = json.dumps(factors_payload, ensure_ascii=False, separators=(",", ":"))

        return {
            "signal": signal,
            "order": order,
            "leverage": int(self.leverage),
            "atr": float(ind.get("atr", 0.0) or 0.0),
            "meta": {"score": 0.0, "diag": {"reason": "light"}},
            "risk": {"hold_bars": self._hold_bars, "cooldown_remaining": 0, "consecutive_losses": 0},
            "factors_json": factors_json,
        }

