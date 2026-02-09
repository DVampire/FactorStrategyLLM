"""
动量突破策略 — Binance USDT-M 永续合约 (BTCUSDT)

一个适度激进的波动率突破策略，专门捕捉 BTC "波动率压缩 → 爆发" 的模式。

设计理念: **等待压缩，捕捉爆发，追踪趋势**
  - 监测布林带宽度（BB Width）识别波动率压缩（squeeze）
  - Squeeze 允许最近 N bar 窗口（突破本身会扩大 BB Width，不要求同 bar）
  - 突破确认: 价格破 BB + 放量 + MACD 方向 + ROC 加速 + EMA 趋势
  - EMA(50) 趋势过滤: 做多需 price > EMA_50, 做空需 price < EMA_50
  - ADX + DI 方向: 只给趋势方向加分
  - 入场后策略层自主管理两阶段退出（不设交易所固定 TP）:
    Phase 1: 等待追踪止损激活（盈利 >= 2×ATR）
    Phase 2: 追踪最高/最低价，回撤 1.5×ATR 即止盈
  - 严格止损: 1.5×ATR 紧止损（突破失败快速退出）

信号生成:
  1. Squeeze 检测: BB Width 在过去 100 bar 的 20% 分位以下（最近 5 bar 内有即可）
  2. EMA(50) 趋势过滤: 做多需 price > EMA_50, 做空需 price < EMA_50
  3. 突破评分（需 >= min_entry_score 分）:
     - 价格突破 BB 外轨 + 成交量 > 1.5× 均值    → 1.0 分
     - MACD 柱状图方向一致且递增                → 1.0 分
     - ROC(5) 加速 > 1.0%                      → 1.0 分
     - ADX > 20 + DI 方向一致                   → 0.5 分

风控机制:
  - 杠杆: 5-8 倍
  - 名义价值: 10-20% 权益
  - SL: 1.5× ATR（交易所层面）
  - 追踪止损: 盈利 >= 2×ATR 激活, 回撤 1.5×ATR 止盈（策略层管理）
  - 安全 TP: 4×ATR（追踪未激活时的极端跳空保护）
  - 亏损冷却: 30 bar / 盈利冷却: 8 bar
  - 最多连续 2 次亏损 → 暂停 200 bar
  - 最大持仓: 120 bar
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


class MomentumBreakoutStrategy(Strategy):
    """动量突破策略 — 波动率压缩突破 + 策略层追踪止损。"""

    # ── 策略元信息 ────────────────────────────────────────────
    name: str = Field(default="momentum_breakout", description="策略名称")
    description: str = Field(
        default="动量突破策略 — 波动率压缩突破、策略层追踪止损",
        description="策略描述",
    )
    factor_names: List[str] = Field(
        default=["bb", "bb_width", "macd", "roc", "atr", "adx", "ema"],
        description="使用的因子",
    )

    # ── 交易参数 ──────────────────────────────────────────────
    symbol: str = Field(default="BTCUSDT", description="交易对")
    quantity_precision: int = Field(default=3, description="数量精度")
    min_quantity: float = Field(default=0.001, description="最小下单数量")

    # ── 仓位管理 ──────────────────────────────────────────────
    risk_per_trade: float = Field(default=0.02, description="每笔风险 2% 权益")
    atr_sl_multiplier: float = Field(default=1.5, description="止损 = 1.5× ATR（紧）")
    atr_tp_multiplier: float = Field(
        default=4.0,
        description=(
            "安全 TP 阈值 = 4× ATR — 仅在追踪未激活时作为保底止盈"
            "（正常路径: 追踪在 2×ATR 激活，此值不触发）"
        ),
    )
    trailing_activation: float = Field(
        default=2.0,
        description="盈利 >= 2× ATR 后激活追踪止损",
    )
    trailing_atr_mult: float = Field(default=1.5, description="追踪止损间距 = 1.5× ATR")
    min_leverage: int = Field(default=5, description="最小杠杆 5 倍")
    max_leverage: int = Field(default=8, description="最大杠杆 8 倍")
    min_notional_pct: float = Field(default=0.10, description="最小名义价值 10% 权益")
    max_notional_pct: float = Field(default=0.20, description="最大名义价值 20% 权益")
    fee_rate: float = Field(default=DEFAULT_TAKER_FEE, description="单边手续费率")

    # ── 信号参数 ──────────────────────────────────────────────
    bb_period: int = Field(default=20, description="布林带周期")
    bb_width_lookback: int = Field(default=100, description="BB Width 分位数回看")
    squeeze_percentile: float = Field(default=0.20, description="squeeze 分位数阈值（20%）")
    squeeze_recent_bars: int = Field(
        default=5,
        description="Squeeze 检测窗口 — 最近 N bar 内有 squeeze 即可入场（突破会扩大 BB Width，不要求同 bar）",
    )
    macd_fast: int = Field(default=12, description="MACD 快线")
    macd_slow: int = Field(default=26, description="MACD 慢线")
    macd_signal: int = Field(default=9, description="MACD 信号线")
    roc_period: int = Field(default=5, description="ROC 周期")
    roc_threshold: float = Field(
        default=1.0,
        description="ROC 加速阈值 (%) — 5 bar 内价格变化 > 此百分比才算加速",
    )
    atr_period: int = Field(default=14, description="ATR 周期")
    adx_period: int = Field(default=14, description="ADX 周期")
    adx_threshold: float = Field(default=20.0, description="ADX 趋势确认阈值")
    vol_lookback: int = Field(default=20, description="成交量均值回看")
    vol_surge_mult: float = Field(default=1.5, description="成交量放大倍数")
    min_entry_score: float = Field(default=2.0, description="最低入场分数")
    ema_trend_period: int = Field(default=50, description="EMA 趋势过滤周期")
    ema_trend_filter: bool = Field(
        default=True,
        description="EMA 趋势过滤 — 只在趋势方向入场（做多需 price > EMA_50, 做空需 price < EMA_50）",
    )

    # ── 风控 ──────────────────────────────────────────────────
    min_hold_bars: int = Field(default=5, description="最小持仓 5 bar")
    max_hold_bars: int = Field(default=120, description="最大持仓 120 bar")
    cooldown_bars: int = Field(default=30, description="亏损冷却 30 bar")
    win_cooldown_bars: int = Field(
        default=8,
        description="盈利冷却 8 bar — 突破成功后短暂观望",
    )
    max_consecutive_losses: int = Field(default=2, description="最多连续 2 次亏损")
    loss_pause_timeout: int = Field(default=200, description="暂停 200 bar")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 状态
        self._hold_bars: int = 0
        self._last_side: int = 0
        self._cooldown_remaining: int = 0
        self._consecutive_losses: int = 0
        self._loss_pause_bars: int = 0
        self._last_position: float = 0.0
        self._entry_price: Optional[float] = None
        self._best_price: Optional[float] = None
        self._trailing_active: bool = False

    # ==================================================================
    # 风控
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
                self._cooldown_remaining = self.win_cooldown_bars  # 盈利冷却

        if current_pos != 0 and self._last_position == 0:
            self._best_price = None
            self._trailing_active = False
        elif old_exited:
            self._best_price = None
            self._entry_price = None
            self._trailing_active = False

        self._last_position = current_pos

    # ==================================================================
    # 信号
    # ==================================================================

    def _generate_signal(self, df: pd.DataFrame, current_pos: float) -> float:
        """动量突破信号生成。

        核心改进:
          - ROC 正确转换为百分比变化
          - Squeeze 检测允许最近 N bar 窗口
          - 策略层自主管理追踪止损退出
          - EMA 趋势过滤
          - ADX + DI 方向性评分
        """
        curr_side = 1 if current_pos > 0 else (-1 if current_pos < 0 else 0)

        # ── 冷却/暂停 ────────────────────────────────────────
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return float(curr_side)

        if self._consecutive_losses >= self.max_consecutive_losses:
            self._loss_pause_bars += 1
            if self._loss_pause_bars >= self.loss_pause_timeout:
                self._consecutive_losses = 0
                self._loss_pause_bars = 0
            else:
                return float(curr_side)

        price = safe_float(df[PRICE_COL].iloc[-1])
        atr = safe_float(df[f"atr_{self.atr_period}"].iloc[-1])
        bb_upper = safe_float(df[f"bb_upper_{self.bb_period}"].iloc[-1])
        bb_lower = safe_float(df[f"bb_lower_{self.bb_period}"].iloc[-1])
        macd_hist = safe_float(df["macd_hist"].iloc[-1], 0.0)
        macd_hist_prev = safe_float(df["macd_hist"].iloc[-2], 0.0) if len(df) > 1 else 0.0
        adx = safe_float(df[f"adx_{self.adx_period}"].iloc[-1], 15.0)

        if price <= 0:
            return float(curr_side)

        # ── 持仓管理（策略层自主管理退出）──────────────────
        if curr_side != 0:
            if curr_side == self._last_side:
                self._hold_bars += 1
            else:
                self._hold_bars = 1
                self._last_side = curr_side

            # (1) 最大持仓 → 平仓
            if self._hold_bars >= self.max_hold_bars:
                return 0.0

            # (2) 两阶段追踪止损 — 策略层自主管理
            if self._entry_price is not None and atr > 0:
                if curr_side == 1:
                    unrealized = price - self._entry_price
                else:
                    unrealized = self._entry_price - price

                if not self._trailing_active:
                    # Phase 1: 等待追踪激活
                    if unrealized >= self.trailing_activation * atr:
                        self._trailing_active = True
                        # 保留 compute_trailing_stop 已维护的历史最优价
                        # 不覆盖 — best_price 可能已高于当前价（冲高回落到激活线）
                        if self._best_price is None:
                            self._best_price = price
                    elif unrealized >= self.atr_tp_multiplier * atr:
                        # 保底 TP: 追踪未激活但利润已极高（跳空等）
                        return 0.0

                if self._trailing_active:
                    # Phase 2: 追踪止损管理
                    if curr_side == 1:
                        if self._best_price is None or price > self._best_price:
                            self._best_price = price
                        trail_sl = self._best_price - self.trailing_atr_mult * atr
                        if price <= trail_sl and self._hold_bars >= self.min_hold_bars:
                            return 0.0  # 追踪止损触发
                    else:
                        if self._best_price is None or price < self._best_price:
                            self._best_price = price
                        trail_sl = self._best_price + self.trailing_atr_mult * atr
                        if price >= trail_sl and self._hold_bars >= self.min_hold_bars:
                            return 0.0  # 追踪止损触发

            return float(curr_side)

        # ── Squeeze 检测（允许最近 N bar 窗口）───────────
        bb_width_col = f"bb_width_{self.bb_period}"
        if bb_width_col not in df.columns:
            return 0.0

        bb_width = df[bb_width_col]
        lookback = min(self.bb_width_lookback, len(bb_width))
        if lookback < 20:
            return 0.0

        width_quantile = float(bb_width.iloc[-lookback:].quantile(self.squeeze_percentile))

        # 检查最近 squeeze_recent_bars 内是否有 squeeze
        # （突破本身会扩大 BB Width，当前 bar 可能已不在 squeeze）
        recent_n = min(self.squeeze_recent_bars, len(bb_width))
        recent_widths = bb_width.iloc[-recent_n:]
        had_recent_squeeze = bool((recent_widths <= width_quantile).any())

        if not had_recent_squeeze:
            return 0.0

        # ── EMA 趋势过滤 ────────────────────────────────
        ema_col = f"ema_{self.ema_trend_period}"
        ema_val = safe_float(df[ema_col].iloc[-1]) if ema_col in df.columns else 0.0

        # ── 突破评分 ──────────────────────────────────────────
        bull_score = 0.0
        bear_score = 0.0

        # 成交量检查（排除当前 bar 计算均值）
        vol_surge = False
        if VOL_COL in df.columns and len(df) > self.vol_lookback + 1:
            volumes = df[VOL_COL].astype(float)
            current_vol = safe_float(volumes.iloc[-1])
            vol_avg = float(volumes.iloc[-self.vol_lookback - 1:-1].mean())
            vol_surge = vol_avg > 0 and current_vol >= vol_avg * self.vol_surge_mult

        # 因子 1: 突破布林带 + 成交量（1.0 分）
        if price > bb_upper and vol_surge:
            bull_score += 1.0
        if price < bb_lower and vol_surge:
            bear_score += 1.0

        # 因子 2: MACD 方向一致且递增（1.0 分）
        if macd_hist > 0 and macd_hist > macd_hist_prev:
            bull_score += 1.0
        if macd_hist < 0 and macd_hist < macd_hist_prev:
            bear_score += 1.0

        # 因子 3: ROC 正确转换为百分比变化（1.0 分）
        # ROC factor: roc_w = past_price / current_price（ratio ~1.0）
        # price_change_pct = (1 - roc) × 100 → 正值 = 价格上涨
        roc_val = safe_float(df[f"roc_{self.roc_period}"].iloc[-1], 1.0)
        if roc_val > 0:
            price_change_pct = (1.0 - roc_val) * 100
        else:
            price_change_pct = 0.0

        if price_change_pct > self.roc_threshold:
            bull_score += 1.0    # 价格在 roc_period bar 内上涨 > 阈值
        if price_change_pct < -self.roc_threshold:
            bear_score += 1.0    # 价格在 roc_period bar 内下跌 > 阈值

        # 因子 4: ADX + DI 方向（0.5 分，只给趋势方向）
        if adx > self.adx_threshold:
            plus_di = safe_float(df[f"plus_di_{self.adx_period}"].iloc[-1])
            minus_di = safe_float(df[f"minus_di_{self.adx_period}"].iloc[-1])
            if plus_di > 0 and minus_di > 0:
                if plus_di > minus_di:
                    bull_score += 0.5    # 趋势向上
                else:
                    bear_score += 0.5    # 趋势向下
            else:
                # DI 无效时两侧各加 0.25（退化行为）
                bull_score += 0.25
                bear_score += 0.25

        # ── 决策（含 EMA 趋势过滤）─────────────────────────
        if bull_score >= self.min_entry_score:
            # EMA 趋势过滤 — 做多需要 price > EMA
            if self.ema_trend_filter and ema_val > 0 and price <= ema_val:
                pass  # 价格在 EMA 以下，不做多
            else:
                self._hold_bars = 0
                self._last_side = 1
                self._trailing_active = False
                return 1.0

        if bear_score >= self.min_entry_score:
            # EMA 趋势过滤 — 做空需要 price < EMA
            if self.ema_trend_filter and ema_val > 0 and price >= ema_val:
                pass  # 价格在 EMA 以上，不做空
            else:
                self._hold_bars = 0
                self._last_side = -1
                self._trailing_active = False
                return -1.0

        return 0.0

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
        """动量突破策略主入口。"""
        # 0. 通过 factor_manager 计算因子
        await factor_manager("bb", df)
        await factor_manager("bb_width", df)
        await factor_manager("macd", df)
        await factor_manager("roc", df)
        await factor_manager("atr", df)
        await factor_manager("adx", df)
        await factor_manager("ema", df)

        price = safe_float(df[PRICE_COL].iloc[-1])
        atr = safe_float(df[f"atr_{self.atr_period}"].iloc[-1])

        # 1. 风控
        self._update_risk_state(current_pos, price)

        # 2. 信号
        signal = self._generate_signal(df, current_pos)
        sig_int = int(np.sign(signal)) if signal != 0 else 0

        # 3. 仓位
        sizing = calc_position_size(
            equity=equity, price=price, atr=atr,
            risk_pct=self.risk_per_trade, atr_sl_mult=self.atr_sl_multiplier,
            min_leverage=self.min_leverage, max_leverage=self.max_leverage,
            min_notional_pct=self.min_notional_pct, max_notional_pct=self.max_notional_pct,
            min_quantity=self.min_quantity, quantity_precision=self.quantity_precision,
        )

        # 4. 始终使用 trailing 模式 — 不在交易所设置 TP，策略自主管理退出
        result = build_order(
            symbol=self.symbol, signal=sig_int, current_pos=current_pos,
            sizing=sizing, price=price, atr=atr,
            atr_sl_multiplier=self.atr_sl_multiplier,
            atr_tp_multiplier=self.atr_tp_multiplier,
            use_trailing_stop=True,     # 不设交易所 TP, 策略管理退出
            fee_rate=self.fee_rate,
            quantity_precision=self.quantity_precision,
        )

        if result["signal"] in ("BUY", "SELL"):
            self._entry_price = price
            self._best_price = price

        # 5. 追踪止损信息（供调用方监控）
        effective_pos = current_pos
        if result["signal"] == "BUY":
            effective_pos = sizing["quantity"]
        elif result["signal"] == "SELL":
            effective_pos = -sizing["quantity"]

        trailing_info, self._best_price = compute_trailing_stop(
            effective_pos, price, atr, self.trailing_atr_mult,
            self._entry_price, self._best_price,
        )
        trailing_info["trailing_active"] = self._trailing_active

        return {
            "signal": result["signal"],
            "order": result["order"],
            "leverage": sizing["leverage"],
            "sizing": sizing,
            "atr": atr,
            "meta": result["meta"],
            "risk": {
                "cooldown_remaining": self._cooldown_remaining,
                "consecutive_losses": self._consecutive_losses,
                "loss_pause_bars": self._loss_pause_bars,
                "hold_bars": self._hold_bars,
            },
            "trailing_stop": trailing_info,
        }
