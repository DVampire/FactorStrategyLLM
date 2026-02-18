"""
资金费率套利策略 — Binance USDT-M 永续合约 (BTCUSDT)

一个超保守策略，精确捕捉结算窗口内的极端资金费率。

设计理念: **精确收割资金费率**
  - Binance 每 8h 结算一次资金费率（00:00, 08:00, 16:00 UTC）
  - 结算时间感知: 仅在结算前窗口入场，结算后择机退出
  - 入场前验证预期收入 > 往返手续费（费率收入测算）
  - ADX 趋势保护: 仅在极强趋势时阻止入场
  - 费率历史分析: 跟踪费率趋势、均值和持续性
  - 多结算周期持仓: 费率持续极端时可跨周期持仓
  - 自动检测持仓期间是否经过了结算

⚠ 资金费率必须通过 __call__ 的 funding_rate 参数传入（不依赖 df 列）。

信号生成:
  1. 时间窗口: 当前必须在结算前 entry_window_minutes 分钟内
  2. 费率阈值: |funding_rate| > entry_threshold
  3. 收入验证: 预期费率收入 >= min_income_cost_ratio × 往返手续费
  4. ADX 保护: ADX > adx_extreme_threshold 且逆势 → 阻止（除非强信号）
  5. RSI 极端保护: 避免在极端超买/超卖时逆势开仓

退出条件（优先级从高到低）:
  1. 止损触发（3.5× ATR）
  2. 超过最大持仓时间（510 bar ≈ 8.5 小时）
  3. 已过结算 + 费率回归正常 → 退出（使命完成）
  4. 已过结算 + 费率仍极端 + allow_multi_settlement → 继续持有
  5. 未过结算但费率大幅回落 → 退出（等待无意义）

风控:
  - 杠杆 2-3 倍，名义价值 5-15% 权益
  - 止损 3.5× ATR（宽止损 — 确保能撑到结算收取费率）
  - 止损后冷却 60 bar（入场窗口检查自然对齐结算）
  - 连续 3 亏损 → 暂停 480 bar（~8 小时）
"""

from typing import List, Dict, Any, Optional
from pydantic import Field
import numpy as np
import pandas as pd

from src.strategy.types import Strategy
from src.factor import factor_manager
from src.strategy.futures._utils import (
    PRICE_COL, DEFAULT_TAKER_FEE, safe_float,
    calc_position_size, build_order, compute_trailing_stop,
)

# Binance 资金费率结算时刻（UTC 小时）
_SETTLEMENT_HOURS_UTC = (0, 8, 16)


class FundingRateArbitrageStrategy(Strategy):
    """资金费率套利策略 — 结算时间感知 + 费率收入验证 + ADX 趋势保护。"""

    # ── 策略元信息 ────────────────────────────────────────────
    name: str = Field(default="funding_rate_arbitrage", description="策略名称")
    description: str = Field(
        default="资金费率套利策略 — 精确捕捉结算窗口内的极端资金费率",
        description="策略描述",
    )
    factor_names: List[str] = Field(
        default=["ema", "rsi", "atr", "adx"],
        description="使用的因子",
    )

    # ── 交易参数 ──────────────────────────────────────────────
    symbol: str = Field(default="BTCUSDT", description="交易对")
    quantity_precision: int = Field(default=3, description="数量精度")
    min_quantity: float = Field(default=0.02, description="最小下单数量")

    # ── 仓位管理（保守）──────────────────────────────────────
    risk_per_trade: float = Field(default=0.01, description="每笔风险 1% 权益")
    atr_sl_multiplier: float = Field(
        default=3.5,
        description="止损 = 3.5× ATR（宽止损 — 允许持仓到结算，不被短期波动扫掉）",
    )
    min_leverage: int = Field(default=2, description="最小杠杆 2 倍")
    max_leverage: int = Field(default=3, description="最大杠杆 3 倍")
    min_notional_pct: float = Field(default=0.50, description="最小名义价值 50% 权益")
    max_notional_pct: float = Field(
        default=1.0,
        description="最大名义价值 100% 权益",
    )
    fee_rate: float = Field(default=DEFAULT_TAKER_FEE, description="单边手续费率")

    # ── 结算时间窗口 ──────────────────────────────────────────
    entry_window_minutes: int = Field(
        default=45,
        description="结算前入场窗口（分钟）— 仅在结算前 45 分钟内允许开仓",
    )
    exit_after_minutes: int = Field(
        default=10,
        description="结算后退出缓冲（分钟）— 结算后等待市场稳定再退出",
    )
    allow_multi_settlement: bool = Field(
        default=True,
        description="是否允许跨结算周期持仓（费率持续极端时持有到下一次结算）",
    )

    # ── 资金费率参数 ──────────────────────────────────────────
    entry_threshold: float = Field(
        default=0.0003,
        description="资金费率入场阈值（0.03%）",
    )
    strong_threshold: float = Field(
        default=0.0008,
        description="强信号阈值（0.08%）— 超极端费率，可绕过 ADX 趋势保护",
    )
    min_income_cost_ratio: float = Field(
        default=1.5,
        description="最低收入/成本比 — 预期费率收入需 >= 1.5× 往返手续费才入场",
    )

    # ── 因子参数 / 趋势保护 ──────────────────────────────────
    ema_trend_period: int = Field(default=50, description="趋势方向 EMA 周期")
    rsi_period: int = Field(default=14, description="RSI 周期")
    rsi_extreme_long: float = Field(default=25.0, description="RSI 极端超卖 — 阻止做空")
    rsi_extreme_short: float = Field(default=75.0, description="RSI 极端超买 — 阻止做多")
    atr_period: int = Field(default=14, description="ATR 周期")
    adx_period: int = Field(default=14, description="ADX 周期")
    adx_extreme_threshold: float = Field(
        default=40.0,
        description="ADX 极端趋势阈值 — 仅在 ADX > 40 且逆势时阻止入场（替代简单 EMA 过滤）",
    )

    # ── 费率历史分析 ──────────────────────────────────────────
    max_rate_history: int = Field(default=50, description="保留最近 N 个费率观测值")
    rate_trend_window: int = Field(default=5, description="费率趋势计算窗口")

    # ── 风控 ──────────────────────────────────────────────────
    max_hold_bars: int = Field(
        default=510,
        description="最大持仓 510 bar（480 = 8 小时 + 30 分钟缓冲）",
    )
    min_hold_bars: int = Field(default=5, description="最小持仓 5 bar")
    cooldown_bars: int = Field(default=60, description="止损后冷却 60 bar")
    max_consecutive_losses: int = Field(default=3, description="最多连续亏损 3 次")
    loss_pause_timeout: int = Field(default=480, description="暂停 480 bar（~8 小时）")

    # ── 反向处理（资金费率策略只允许平仓，不反手）────────────────
    flip_mode: str = Field(
        default="close_only",
        description="反向信号处理模式（资金费率策略默认 close_only，避免反手追单）。",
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
        # 结算追踪
        self._settlements_collected: int = 0
        self._last_minutes_to_settlement: int = 999
        # 费率历史
        self._funding_rate_history: list = []

    # ==================================================================
    # 时间工具
    # ==================================================================

    @staticmethod
    def _get_current_time(df: pd.DataFrame) -> Optional[pd.Timestamp]:
        """从 df 提取当前时间戳。

        兼容两种格式:
          - DatetimeIndex（回测环境中 df.index 是时间戳）
          - 'timestamp' 字符串列（格式 "%Y-%m-%d %H:%M:%S"）
        """
        if len(df) == 0:
            return None
        if isinstance(df.index, pd.DatetimeIndex):
            return df.index[-1]
        if "timestamp" in df.columns:
            try:
                return pd.Timestamp(df["timestamp"].iloc[-1])
            except Exception:
                return None
        return None

    @staticmethod
    def _minutes_to_next_settlement(ts: pd.Timestamp) -> int:
        """计算距下一次资金费率结算的分钟数。

        Binance 结算时刻: 00:00, 08:00, 16:00 UTC。
        例: 07:30 UTC → 距 08:00 = 30 分钟
            16:30 UTC → 距 00:00 = 450 分钟
        """
        current_minutes = ts.hour * 60 + ts.minute
        for h in _SETTLEMENT_HOURS_UTC:
            sm = h * 60
            if sm > current_minutes:
                return sm - current_minutes
        # 下一个结算是明天 00:00
        return 24 * 60 - current_minutes

    @staticmethod
    def _minutes_since_last_settlement(ts: pd.Timestamp) -> int:
        """计算距上一次资金费率结算已过的分钟数。

        例: 08:05 UTC → 距 08:00 = 5 分钟
            00:30 UTC → 距 00:00 = 30 分钟
        """
        current_minutes = ts.hour * 60 + ts.minute
        for h in reversed(_SETTLEMENT_HOURS_UTC):
            sm = h * 60
            if sm <= current_minutes:
                return current_minutes - sm
        # 上一个结算是昨天 16:00
        return current_minutes + (24 * 60 - 16 * 60)

    # ==================================================================
    # 费率分析
    # ==================================================================

    def _update_rate_history(self, rate: float):
        """更新费率历史记录。

        仅在费率值发生变化时记录（去重），避免 1 分钟 bar 调用频率下
        同一个费率值被重复记录数百次，导致趋势/均值分析失去意义。
        """
        if (not self._funding_rate_history
                or abs(rate - self._funding_rate_history[-1]) > 1e-10):
            self._funding_rate_history.append(rate)
            if len(self._funding_rate_history) > self.max_rate_history:
                self._funding_rate_history = self._funding_rate_history[-self.max_rate_history:]

    def _rate_avg(self) -> float:
        """近期费率均值。"""
        if not self._funding_rate_history:
            return 0.0
        return sum(self._funding_rate_history) / len(self._funding_rate_history)

    def _rate_trend(self) -> float:
        """费率趋势（正=费率在升高，负=在下降）。

        用最近 rate_trend_window 个值与之前同窗口值的均值之差。
        """
        n = self.rate_trend_window
        if len(self._funding_rate_history) < n * 2:
            return 0.0
        recent = self._funding_rate_history[-n:]
        previous = self._funding_rate_history[-2 * n:-n]
        return sum(recent) / n - sum(previous) / n

    def _rate_persistence(self) -> float:
        """费率持续性: 最近 N 个值中有多少比例超过入场阈值且方向一致。

        返回 0.0 ~ 1.0，越高表示费率越持续极端。
        """
        if not self._funding_rate_history:
            return 0.0
        n = min(len(self._funding_rate_history), self.rate_trend_window)
        recent = self._funding_rate_history[-n:]
        if abs(recent[-1]) < self.entry_threshold:
            return 0.0
        sign = 1 if recent[-1] > 0 else -1
        count = sum(1 for r in recent if r * sign > self.entry_threshold)
        return count / n

    # ==================================================================
    # 费率收入测算
    # ==================================================================

    def _compute_expected_income(
        self, funding_rate: float, notional: float,
    ) -> Dict[str, float]:
        """计算预期费率收入 vs 往返成本。

        预期收入 = |funding_rate| × 名义价值（单次结算）
        往返成本 = 2 × fee_rate × 名义价值（开仓 + 平仓手续费）

        只有 income_cost_ratio >= min_income_cost_ratio 时才认为值得交易。
        """
        expected_income = abs(funding_rate) * notional
        round_trip_cost = 2 * self.fee_rate * notional
        net_expected = expected_income - round_trip_cost
        ratio = expected_income / round_trip_cost if round_trip_cost > 0 else float("inf")

        return {
            "expected_funding_income": round(expected_income, 4),
            "round_trip_cost": round(round_trip_cost, 4),
            "net_expected": round(net_expected, 4),
            "income_cost_ratio": round(ratio, 2),
            "profitable": net_expected > 0 and ratio >= self.min_income_cost_ratio,
        }

    # ==================================================================
    # 结算检测
    # ==================================================================

    def _detect_settlement_passed(self, minutes_to_next: int):
        """检测持仓期间是否刚刚经过了一次结算。

        原理: 结算前 minutes_to_next 逐分钟减小，结算后跳到 ~480。
        检测: 上一次记录 < entry_window_minutes（即在入场窗口内），
        且当前突然 > 400，说明跨过了结算边界。

        使用 entry_window_minutes 而非硬编码小值，确保即使数据有
        缺口（如从 07:50 跳到 08:05）也能正确检测。
        """
        if (self._last_minutes_to_settlement <= self.entry_window_minutes
                and minutes_to_next > 400):
            self._settlements_collected += 1
        self._last_minutes_to_settlement = minutes_to_next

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

        # 新开仓 → 重置追踪
        if current_pos != 0 and self._last_position == 0:
            self._best_price = None
            self._settlements_collected = 0
        elif old_exited:
            self._best_price = None
            self._entry_price = None
            self._settlements_collected = 0

        self._last_position = current_pos

    # ==================================================================
    # 信号生成
    # ==================================================================

    def _generate_signal(
        self,
        df: pd.DataFrame,
        current_pos: float,
        funding_rate: float,
        current_time: Optional[pd.Timestamp],
    ) -> float:
        """资金费率套利信号（结算时间感知版）。

        入场:
          1. 必须在结算前 entry_window_minutes 分钟内
          2. |funding_rate| > entry_threshold
          3. RSI 不在极端区域（防止做空在暴跌中、做多在暴涨中）
          4. ADX < adx_extreme_threshold 或方向一致（极强趋势保护）
          5. 费率收入验证在 __call__ 中完成

        持仓/退出:
          1. 超过 max_hold_bars → 强制平仓
          2. 已过结算 + 费率回归 → 退出
          3. 已过结算 + 费率极端 + allow_multi_settlement → 继续持有
          4. 未过结算但费率大幅回落 → 退出
        """
        curr_side = 1 if current_pos > 0 else (-1 if current_pos < 0 else 0)

        # ── 冷却/暂停 ────────────────────────────────────────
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

        price = safe_float(df[PRICE_COL].iloc[-1])
        rsi = safe_float(df[f"rsi_{self.rsi_period}"].iloc[-1], 50.0)
        ema_trend = safe_float(df[f"ema_{self.ema_trend_period}"].iloc[-1])
        adx = safe_float(df[f"adx_{self.adx_period}"].iloc[-1], 0.0)

        # 结算时间
        minutes_to_next = (
            self._minutes_to_next_settlement(current_time)
            if current_time is not None else 999
        )
        minutes_since_last = (
            self._minutes_since_last_settlement(current_time)
            if current_time is not None else 999
        )

        # 持仓期间: 检测是否经过结算
        if curr_side != 0 and current_time is not None:
            self._detect_settlement_passed(minutes_to_next)

        # ══════════════════════════════════════════════════════════
        # 持仓管理
        # ══════════════════════════════════════════════════════════
        if curr_side != 0:
            if curr_side == self._last_side:
                self._hold_bars += 1
            else:
                self._hold_bars = 1
                self._last_side = curr_side

            # (1) 超过最大持仓时间 → 强制平仓
            if self._hold_bars >= self.max_hold_bars:
                return float(-curr_side)

            # (2) 已收取至少一次结算费率 → 评估退出
            if self._settlements_collected >= 1:
                # 费率回归正常 → 退出（使命完成）
                if abs(funding_rate) < self.entry_threshold:
                    return float(-curr_side)

                # 费率仍极端
                if self.allow_multi_settlement:
                    # 允许多结算持仓: 继续持有到下一次结算
                    return 0.0
                else:
                    # 不允许: 结算后等 exit_after_minutes 退出
                    if minutes_since_last >= self.exit_after_minutes:
                        return float(-curr_side)
                    return 0.0

            # (3) 未过结算但费率大幅回落 → 退出（等到结算也收不到多少）
            if self._hold_bars >= self.min_hold_bars:
                if abs(funding_rate) < self.entry_threshold * 0.3:
                    return float(-curr_side)

            return 0.0

        # ══════════════════════════════════════════════════════════
        # 入场条件
        # ══════════════════════════════════════════════════════════

        # (1) 时间窗口: 必须在结算前 entry_window_minutes 内
        if current_time is not None and minutes_to_next > self.entry_window_minutes:
            return 0.0

        # (2) 费率阈值
        if abs(funding_rate) < self.entry_threshold:
            return 0.0

        # 确定方向: 正费率 → 做空收取; 负费率 → 做多收取
        if funding_rate > self.entry_threshold:
            direction = -1  # 做空
        elif funding_rate < -self.entry_threshold:
            direction = 1   # 做多
        else:
            return 0.0

        # (3) RSI 极端保护
        if direction == -1 and rsi < self.rsi_extreme_long:
            return 0.0
        if direction == 1 and rsi > self.rsi_extreme_short:
            return 0.0

        # (4) ADX 趋势保护（仅在极强趋势 + 逆势时才阻止）
        #     普通趋势不阻止 — 因为趋势中费率最容易极端，这正是盈利机会
        is_strong_signal = abs(funding_rate) >= self.strong_threshold
        if not is_strong_signal and adx > self.adx_extreme_threshold and ema_trend > 0:
            trend_bullish = price > ema_trend
            if direction == -1 and trend_bullish:
                # 极强上升趋势中做空 → 方向性风险过高
                return 0.0
            if direction == 1 and not trend_bullish:
                # 极强下降趋势中做多 → 方向性风险过高
                return 0.0

        # ── 通过所有检查 → 入场 ─────────────────────────────
        self._hold_bars = 0
        self._last_side = direction
        self._settlements_collected = 0
        self._last_minutes_to_settlement = minutes_to_next
        return float(direction)

    # ==================================================================
    # __call__
    # ==================================================================

    async def __call__(
        self,
        df: pd.DataFrame,
        current_pos: float = 0.0,
        equity: float = 0.0,
        funding_rate: float = 0.0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """资金费率套利策略主入口。

        参数
        ----------
        df : pd.DataFrame
            OHLCV + timestamp 数据。timestamp 可为 DatetimeIndex 或字符串列。
        current_pos : float
            当前持仓量（正=多仓，负=空仓，0=空仓位）。
        equity : float
            当前账户权益（USDT）。
        funding_rate : float
            当前预测资金费率（如 0.0005 = 0.05%）。必须由外部传入。
        """
        # 0. 通过 factor_manager 计算因子
        await factor_manager("ema", df)
        await factor_manager("rsi", df)
        await factor_manager("atr", df)
        await factor_manager("adx", df)

        # 获取时间和基础数据
        current_time = self._get_current_time(df)
        price = safe_float(df[PRICE_COL].iloc[-1])
        atr = safe_float(df[f"atr_{self.atr_period}"].iloc[-1])

        # 更新费率历史
        self._update_rate_history(funding_rate)

        # 1. 风控
        self._update_risk_state(current_pos, price)

        # 2. 信号
        signal = self._generate_signal(df, current_pos, funding_rate, current_time)
        sig_int = int(np.sign(signal)) if signal != 0 else 0

        # 3. 仓位
        sizing = calc_position_size(
            equity=equity, price=price, atr=atr,
            risk_pct=self.risk_per_trade, atr_sl_mult=self.atr_sl_multiplier,
            min_leverage=self.min_leverage, max_leverage=self.max_leverage,
            min_notional_pct=self.min_notional_pct, max_notional_pct=self.max_notional_pct,
            min_quantity=self.min_quantity, quantity_precision=self.quantity_precision,
        )

        # 4. 费率收入测算（仅对新开仓有意义）
        income_info = self._compute_expected_income(
            funding_rate, sizing.get("notional", 0.0),
        )

        # 准备入场但收入不划算 → 取消入场
        if sig_int != 0 and current_pos == 0 and not income_info["profitable"]:
            sig_int = 0

        # 5. 订单（固定止损，不用追踪止损 — 持仓时间有限，靠资金费率盈利）
        result = build_order(
            symbol=self.symbol, signal=sig_int, current_pos=current_pos,
            sizing=sizing, price=price, atr=atr,
            atr_sl_multiplier=self.atr_sl_multiplier, atr_tp_multiplier=0.0,
            use_trailing_stop=False,
            flip_mode=self.flip_mode,
            fee_rate=self.fee_rate,
            quantity_precision=self.quantity_precision,
        )

        if result["signal"] in ("BUY", "SELL"):
            self._entry_price = price
            self._best_price = price

        # 6. 追踪止损监控信息
        effective_pos = current_pos
        if result["signal"] == "BUY":
            effective_pos = sizing["quantity"]
        elif result["signal"] == "SELL":
            effective_pos = -sizing["quantity"]

        trailing_info, self._best_price = compute_trailing_stop(
            effective_pos, price, atr, self.atr_sl_multiplier,
            self._entry_price, self._best_price,
        )

        # 7. 结算时间信息
        settlement_info: Dict[str, Any] = {}
        if current_time is not None:
            mins_to = self._minutes_to_next_settlement(current_time)
            mins_since = self._minutes_since_last_settlement(current_time)
            settlement_info = {
                "current_time_utc": str(current_time),
                "minutes_to_next_settlement": mins_to,
                "minutes_since_last_settlement": mins_since,
                "in_entry_window": mins_to <= self.entry_window_minutes,
                "settlements_collected": self._settlements_collected,
            }

        return {
            "signal": result["signal"],
            "order": result["order"],
            "leverage": sizing["leverage"],
            "sizing": sizing,
            "atr": atr,
            "meta": {
                **result["meta"],
                "funding_rate": funding_rate,
                "funding_rate_avg": round(self._rate_avg(), 6),
                "funding_rate_trend": round(self._rate_trend(), 6),
                "funding_rate_persistence": round(self._rate_persistence(), 2),
                "income": income_info,
                "settlement": settlement_info,
            },
            "risk": {
                "cooldown_remaining": self._cooldown_remaining,
                "consecutive_losses": self._consecutive_losses,
                "loss_pause_bars": self._loss_pause_bars,
                "hold_bars": self._hold_bars,
            },
            "trailing_stop": trailing_info,
        }
