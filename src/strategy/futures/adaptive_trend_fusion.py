"""
自适应趋势融合策略 — Binance USDT-M 永续合约 (BTCUSDT)

一个保守的多因子趋势跟踪策略，针对 BTC 永续合约的稳定、低风险盈利进行优化。

设计理念: **少交易、交易好、让盈利奔跑**
  - 仅在趋势方向明确时入场（EMA 趋势过滤 + EMA 交叉共同确认）
  - 需要多个入场条件同时满足（评分系统，而非单一指标）
  - 默认使用 ATR 追踪止损 — 不设固定止盈，让盈利在趋势中持续奔跑
  - 可选固定 ATR 止盈止损模式，并报告扣除手续费后的实际风险回报比
  - 内置风控机制：止损后冷却、连续亏损暂停（带自动超时重置，防止永久锁死）
  - 手续费/滑点模型，计算真实有效的风险回报比

信号生成（多因子评分系统）:
  1. 市场状态检测: ADX < 15 → 震荡市，禁止开新仓
  2. 趋势方向判定（必须一致）: 价格 vs EMA(100) + EMA(20/50) 排列
  3. 入场触发条件（需要 >= min_entry_conditions 分数）:
     - EMA 金叉/死叉（过渡信号）       → 1 分
     - 突破波动高低点 + 成交量放大      → 1 分
     - RSI 从超卖/超买极值回升 (38/62)  → 1 分
     - 价格回踩 EMA 后继续趋势方向      → 1 分
  4. 置信度加分项:
     - ADX 确认强趋势                  → +0.5 分
     - 成交量高于均值                  → +0.5 分

风控机制:
  - 止损后冷却期（20 bar = 1分钟图上 20 分钟）
  - 最多连续 3 次亏损 → 暂停开仓（200 bar 后自动重置，防止永久锁死）
  - 动态持仓时间（强趋势持仓更久，弱趋势更短）
  - 仓位管理: 杠杆 5-10 倍，名义价值 10-20% 权益
  - 手续费模型: 报告往返手续费影响和扣费后实际风险回报比

⚠ 手续费警告（1 分钟 BTC）:
  在 1 分钟 K 线上，BTC ATR(14) ≈ $20-50。往返 taker 手续费（0.04%）在
  $100k BTC 上 ≈ $80/BTC。这意味着手续费可能超过止损距离。
  追踪止损模式（默认）通过让盈利单跑得远超手续费成本来缓解此问题。
  固定止盈止损模式建议仅用于 ≥ 5 分钟以上周期。

所有订单统一发送到 POST /api/order/tpsl 接口。

用法:
    strategy = AdaptiveTrendFusionStrategy(symbol="BTCUSDT")
    result = await strategy(df, current_pos=current_pos, equity=equity)
    if result["order"]:
        await http_client.post("/api/order/tpsl", json=result["order"])
    # 追踪止损更新:
    if result["trailing_stop"]["should_update"]:
        await http_client.post("/api/order/tpsl", json={
            "symbol": "BTCUSDT", "side": "SELL" if current_pos > 0 else "BUY",
            "type": "STOP_MARKET", "stop_loss": result["trailing_stop"]["sl_price"],
            ...
        })
"""

from typing import List, Dict, Any, Optional, Tuple
from pydantic import Field
import numpy as np
import pandas as pd

from src.strategy.types import Strategy


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
PRICE_COL = "close"
VOL_COL = "volume"
DEFAULT_TAKER_FEE = 0.0004  # 每侧 0.04%（Binance BNB 折扣等级）


# ---------------------------------------------------------------------------
# 仓位管理与杠杆计算工具
# ---------------------------------------------------------------------------

class PositionSizer:
    """仓位计算静态方法集合。

    所有方法返回字典，包含:
      - quantity  : 下单数量（如 0.003 BTC）
      - leverage  : 建议杠杆倍数
      - risk_usdt : 本次交易的美元风险金额
    """

    @staticmethod
    def fixed(
        quantity: float,
        leverage: int,
        price: float,
    ) -> Dict[str, float]:
        """固定数量和杠杆 — 最简单的模式。"""
        return {
            "quantity": quantity,
            "leverage": leverage,
            "notional": quantity * price,
            "risk_usdt": 0.0,
            "method": "fixed",
        }

    @staticmethod
    def risk_percent(
        equity: float,
        risk_pct: float,
        price: float,
        atr: float,
        atr_sl_multiplier: float = 2.0,
        max_leverage: int = 20,
        min_quantity: float = 0.001,
        quantity_precision: int = 3,
    ) -> Dict[str, float]:
        """按权益百分比固定风险 — 合约交易最推荐的方法。

        计算逻辑:
          1. risk_usdt = 权益 × risk_pct
          2. sl_distance = ATR × atr_sl_multiplier
          3. quantity = risk_usdt / sl_distance
          4. leverage = ceil(名义价值 / 权益)，受上限约束

        注意: 在 BTC 1 分钟图上（ATR ≈ $30），由于止损距离相对价格极小，
        计算出的仓位通常非常大。杠杆/名义价值限制将成为实际约束。
        """
        if atr <= 0 or price <= 0 or equity <= 0:
            return {"quantity": min_quantity, "leverage": 1, "notional": min_quantity * price,
                    "risk_usdt": 0.0, "method": "risk_percent"}

        risk_usdt = equity * risk_pct
        sl_distance = atr * atr_sl_multiplier

        quantity = risk_usdt / sl_distance
        quantity = max(quantity, min_quantity)
        quantity = round(quantity, quantity_precision)

        notional = quantity * price
        leverage = max(1, int(np.ceil(notional / equity)))
        leverage = min(leverage, max_leverage)

        return {
            "quantity": quantity,
            "leverage": leverage,
            "notional": notional,
            "risk_usdt": risk_usdt,
            "sl_distance": sl_distance,
            "method": "risk_percent",
        }

    @staticmethod
    def volatility_target(
        equity: float,
        target_vol: float,
        price: float,
        atr: float,
        max_leverage: int = 20,
        min_quantity: float = 0.001,
        quantity_precision: int = 3,
    ) -> Dict[str, float]:
        """反向波动率仓位管理 — 目标恒定投资组合波动率。"""
        if atr <= 0 or price <= 0 or equity <= 0:
            return {"quantity": min_quantity, "leverage": 1, "notional": min_quantity * price,
                    "risk_usdt": 0.0, "method": "volatility_target"}

        daily_vol_pct = atr / price
        if daily_vol_pct <= 0:
            daily_vol_pct = 0.01

        target_notional = equity * target_vol / daily_vol_pct
        quantity = target_notional / price
        quantity = max(quantity, min_quantity)
        quantity = round(quantity, quantity_precision)

        notional = quantity * price
        leverage = max(1, int(np.ceil(notional / equity)))
        leverage = min(leverage, max_leverage)

        return {
            "quantity": quantity,
            "leverage": leverage,
            "notional": notional,
            "daily_vol_pct": daily_vol_pct,
            "method": "volatility_target",
        }

    @staticmethod
    def kelly(
        equity: float,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        price: float,
        fraction: float = 0.5,
        max_leverage: int = 20,
        min_quantity: float = 0.001,
        quantity_precision: int = 3,
    ) -> Dict[str, float]:
        """凯利公式 — 数学上最优的仓位管理（使用半凯利更安全）。"""
        if avg_loss <= 0 or equity <= 0 or price <= 0:
            return {"quantity": min_quantity, "leverage": 1, "notional": min_quantity * price,
                    "risk_usdt": 0.0, "kelly_f": 0.0, "method": "kelly"}

        payoff_ratio = avg_win / avg_loss
        kelly_f = win_rate - (1.0 - win_rate) / payoff_ratio
        kelly_f = max(0.0, kelly_f) * fraction

        risk_usdt = equity * kelly_f
        notional = risk_usdt
        quantity = notional / price
        quantity = max(quantity, min_quantity)
        quantity = round(quantity, quantity_precision)

        notional = quantity * price
        leverage = max(1, int(np.ceil(notional / equity)))
        leverage = min(leverage, max_leverage)

        return {
            "quantity": quantity,
            "leverage": leverage,
            "notional": notional,
            "risk_usdt": risk_usdt,
            "kelly_f": kelly_f,
            "method": "kelly",
        }


class AdaptiveTrendFusionStrategy(Strategy):
    """自适应趋势融合策略 — Binance USDT-M 永续合约。

    融合 EMA 趋势过滤、EMA 交叉、RSI、ADX、ATR、波动突破、成交量放大
    等多因子，生成单一方向信号，输出 Binance 合约订单。

    默认模式: ATR 追踪止损（让盈利奔跑，快速止损）。
    """

    # ── 策略元信息 ────────────────────────────────────────────
    name: str = Field(
        default="adaptive_trend_fusion",
        description="策略名称",
    )
    description: str = Field(
        default="自适应多因子趋势跟踪策略，用于 Binance USDT-M 永续合约",
        description="策略描述",
    )
    factor_names: List[str] = Field(
        default=["ema", "rsi", "adx", "atr"],
        description="使用的因子名称列表",
    )

    # ── 交易参数 ──────────────────────────────────────────────
    symbol: str = Field(default="BTCUSDT", description="交易对")
    quantity: float = Field(default=0.002, description="固定下单数量（sizing_mode='fixed' 时使用）")
    leverage: int = Field(default=5, description="固定杠杆倍数（sizing_mode='fixed' 时使用）")
    quantity_precision: int = Field(default=3, description="下单数量小数位数")
    min_quantity: float = Field(default=0.001, description="最小下单数量")

    # ── 仓位管理 ──────────────────────────────────────────────
    sizing_mode: str = Field(
        default="risk_pct",
        description="仓位计算模式: fixed(固定)/risk_pct(风险百分比)/volatility(波动率)/kelly(凯利公式)",
    )
    risk_per_trade: float = Field(
        default=0.02,
        description="每笔交易风险占权益比例（2%）。"
                    "注意: 在 BTC 1 分钟图上，杠杆/名义价值限制通常是实际约束。",
    )
    atr_sl_multiplier: float = Field(
        default=2.5,
        description="止损 ATR 倍数（2.5×ATR — 给止损足够空间以抵抗手续费和噪音）",
    )
    target_vol: float = Field(default=0.10, description="目标日波动率（波动率模式）")
    kelly_win_rate: float = Field(default=0.55, description="历史胜率（凯利模式）")
    kelly_avg_win: float = Field(default=1.5, description="平均盈亏比（凯利模式）")
    kelly_fraction: float = Field(default=0.5, description="凯利分数（0.5 = 半凯利，更安全）")

    # ── 硬性限制（约束所有动态仓位模式） ──────────────────────
    min_leverage: int = Field(default=5, description="最小杠杆倍数")
    max_leverage: int = Field(default=10, description="最大杠杆倍数（10 倍封顶控制风险）")
    min_notional_pct: float = Field(default=0.10, description="最小名义价值占权益比例（10%）")
    max_notional_pct: float = Field(default=0.20, description="最大名义价值占权益比例（20%）")

    # ── 止盈 / 止损 ──────────────────────────────────────────
    #   追踪止损（默认）: 止损跟随最佳价格，间距 = atr_sl_multiplier × ATR。
    #     不设固定止盈 — 让盈利持续奔跑。1 分钟图上手续费高，此模式远优于固定止盈止损。
    #   固定止盈止损模式: TP = atr_tp_multiplier × ATR, SL = atr_sl_multiplier × ATR。
    #     仅建议用于 ≥ 5 分钟以上周期。
    use_trailing_stop: bool = Field(
        default=True,
        description="是否使用追踪止损（True 默认）或固定止盈止损（False）。"
                    "1 分钟图强烈建议使用追踪止损。",
    )
    atr_tp_multiplier: float = Field(
        default=5.0,
        description="止盈 ATR 倍数（仅在 use_trailing_stop=False 时使用）",
    )

    # ── 手续费模型 ────────────────────────────────────────────
    fee_rate: float = Field(
        default=DEFAULT_TAKER_FEE,
        description="每侧预估手续费率（taker 费 + 滑点）。"
                    "默认 0.04% = Binance VIP0 使用 BNB 折扣。",
    )

    # ── 指标参数 ──────────────────────────────────────────────
    ema_trend_period: int = Field(
        default=100,
        description="EMA 趋势过滤周期（替代 SMA 200 — 滞后大幅减少，1 分钟图上约 1.6 小时）",
    )
    ema_trend_buffer: float = Field(
        default=0.002,
        description="EMA 趋势缓冲区（0.2% — 价格需超出趋势 EMA 0.2% 才确认方向）",
    )
    ema_fast: int = Field(default=20, description="快速 EMA 周期")
    ema_slow: int = Field(default=50, description="慢速 EMA 周期")
    adx_period: int = Field(default=14, description="ADX 周期")
    adx_threshold: float = Field(
        default=20.0,
        description="ADX 趋势确认阈值（超过此值获得加分）",
    )
    adx_no_trade: float = Field(
        default=15.0,
        description="ADX 禁止交易阈值（低于此值判定为震荡市，禁止开新仓）",
    )
    rsi_period: int = Field(default=14, description="RSI 周期")
    rsi_oversold: float = Field(
        default=38.0,
        description="RSI 超卖阈值（38 — 适合 1 分钟 BTC，标准 30 几乎不触发）",
    )
    rsi_overbought: float = Field(
        default=62.0,
        description="RSI 超买阈值（62 — 适合 1 分钟 BTC）",
    )
    swing_lookback: int = Field(default=20, description="波动高低点回看周期")
    vol_surge_lookback: int = Field(default=20, description="成交量放大回看周期")
    vol_surge_multiplier: float = Field(default=1.5, description="成交量放大倍数阈值")
    atr_period: int = Field(default=14, description="ATR 周期")

    # ── 风控参数 ──────────────────────────────────────────────
    min_hold_bars: int = Field(
        default=30,
        description="基础最小持仓周期（1 分钟图 ~30 分钟，由 ADX 动态调整，上限 75 bar）",
    )
    cooldown_bars: int = Field(
        default=20,
        description="止损后冷却周期（1 分钟图上 20 bar = 20 分钟）",
    )
    max_consecutive_losses: int = Field(
        default=3,
        description="最大连续亏损次数，超过后暂停开仓",
    )
    loss_pause_timeout: int = Field(
        default=200,
        description="连续亏损暂停自动重置超时（200 bar ≈ 1 分钟图上 3.3 小时）。"
                    "防止策略永久锁死。",
    )
    min_entry_conditions: float = Field(
        default=1.5,
        description="最低入场分数（触发条件分 + 加分项之和需 >= 此值）",
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 内部状态（非 pydantic 字段）
        self._last_side: int = 0           # 上次持仓方向
        self._hold_bars: int = 0           # 当前持仓已持续 bar 数
        self._last_ema_fast: Optional[float] = None   # 上一 bar 快速 EMA 值
        self._last_ema_slow: Optional[float] = None   # 上一 bar 慢速 EMA 值
        # 风控状态
        self._cooldown_remaining: int = 0  # 剩余冷却 bar 数
        self._consecutive_losses: int = 0  # 连续亏损次数
        self._loss_pause_bars: int = 0     # 暂停期间已等待 bar 数
        self._last_position: float = 0.0   # 上一 bar 的仓位量
        # 追踪止损状态
        self._entry_price: Optional[float] = None  # 入场价格
        self._best_price: Optional[float] = None   # 持仓以来最佳价格

    # ==================================================================
    # 指标计算工具
    # ==================================================================

    @staticmethod
    def _calc_ema(series: pd.Series, period: int) -> pd.Series:
        """计算指数移动平均线 (EMA)。"""
        return series.ewm(span=period, adjust=False).mean()

    @staticmethod
    def _calc_sma(series: pd.Series, period: int) -> pd.Series:
        """计算简单移动平均线 (SMA)。"""
        return series.rolling(window=period).mean()

    @staticmethod
    def _calc_rsi(series: pd.Series, period: int = 14) -> pd.Series:
        """计算相对强弱指标 (RSI)。"""
        delta = series.diff()
        gain = delta.where(delta > 0, 0.0).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    @staticmethod
    def _calc_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """计算平均真实波幅 (ATR)。"""
        hl = high - low
        hc = np.abs(high - close.shift())
        lc = np.abs(low - close.shift())
        tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
        return tr.rolling(window=period).mean()

    @staticmethod
    def _calc_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """计算平均趋向指标 (ADX)。

        注: 标准 ADX 使用 Wilder 平滑（EMA alpha=1/period）。
        此处使用 SMA 近似，响应速度略快。阈值已针对此实现进行校准。
        """
        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm < 0] = 0

        tr1 = high - low
        tr2 = np.abs(high - close.shift())
        tr3 = np.abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        atr = tr.rolling(window=period).mean()
        atr_safe = atr.replace(0, np.nan)
        plus_di = 100 * (plus_dm.rolling(window=period).mean() / atr_safe)
        minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr_safe)

        di_sum = (plus_di + minus_di).replace(0, np.nan)
        dx = 100 * np.abs(plus_di - minus_di) / di_sum
        return dx.rolling(window=period).mean()

    @staticmethod
    def _find_swing_points(
        high: pd.Series, low: pd.Series, lookback: int = 20,
    ) -> Tuple[Optional[float], Optional[float]]:
        """查找近期波动高低点。排除当前 bar 以避免前瞻偏差。"""
        if len(high) < lookback * 2:
            return None, None
        return high.iloc[-(lookback + 1):-1].max(), low.iloc[-(lookback + 1):-1].min()

    @staticmethod
    def _check_volume_surge(
        volumes: pd.Series, current_vol: float,
        lookback: int = 20, multiplier: float = 1.5,
    ) -> bool:
        """检测当前成交量是否为近期均值的 multiplier 倍（成交量放大信号）。"""
        if len(volumes) < lookback:
            return False
        avg = volumes.iloc[-lookback:].mean()
        return avg > 0 and current_vol >= avg * multiplier

    # ==================================================================
    # 风控辅助方法
    # ==================================================================

    def _dynamic_hold_bars(self, adx: float) -> int:
        """根据趋势强度计算动态最小持仓周期。

        强趋势（ADX 高）→ 持仓更久，让盈利奔跑。
        弱趋势（ADX 低）→ 缩短持仓，提前退出。
        上限 2.5 倍基础值（基础 30 bar 时上限 75 bar）。
        """
        base = self.min_hold_bars  # 30 bar（约 30 分钟）
        if adx > self.adx_threshold:
            multiplier = min(adx / self.adx_threshold, 2.5)  # 上限 2.5 倍 = 75 bar
        else:
            multiplier = 0.5  # 弱趋势 → 15 bar
        return int(base * multiplier)

    def _update_risk_state(self, current_pos: float, current_price: float):
        """更新冷却期和连续亏损状态。每次 __call__ 调用时在开头执行。

        盈亏自动推断: 当仓位关闭（变为 0 或反转方向），且记录了入场价时，
        自动根据 (当前价 - 入场价) × 方向 × 数量 估算旧仓位的盈亏。

        检测三种情况:
          1. 完全平仓: last_pos != 0, current_pos == 0
          2. 反转: last_pos > 0 → current_pos < 0（或反之）
          3. 仓位不变: 不做任何风控更新

        完全自动化 — 调用方只需每 bar 传入 current_pos，无需外部盈亏追踪。
        """
        inferred_pnl: Optional[float] = None

        # ── 检测旧仓位关闭（平仓或反转） ─────────────────────
        position_just_closed = (self._last_position != 0.0 and current_pos == 0.0)
        position_reversed = (
            (self._last_position > 0 and current_pos < 0)
            or (self._last_position < 0 and current_pos > 0)
        )
        old_position_exited = position_just_closed or position_reversed

        if old_position_exited and self._entry_price is not None:
            # 自动推断旧仓位盈亏
            # _last_position > 0 表示之前是多仓 → 盈亏 = 当前价 - 入场价
            # _last_position < 0 表示之前是空仓 → 盈亏 = 入场价 - 当前价
            if self._last_position > 0:
                inferred_pnl = (current_price - self._entry_price) * abs(self._last_position)
            else:
                inferred_pnl = (self._entry_price - current_price) * abs(self._last_position)

        # ── 根据盈亏更新风控状态 ─────────────────────────────
        if inferred_pnl is not None:
            if inferred_pnl < 0:
                self._consecutive_losses += 1
                self._cooldown_remaining = self.cooldown_bars
                self._loss_pause_bars = 0
            else:
                self._consecutive_losses = 0
                self._loss_pause_bars = 0

        # ── 追踪止损状态更新 ─────────────────────────────────
        if current_pos != 0 and self._last_position == 0:
            # 从空仓到有仓 → 重置追踪（入场价由 _build_order 设置）
            self._best_price = None
        elif old_position_exited:
            # 旧仓位退出（平仓或反转）→ 清除追踪状态
            # 反转时 _build_order 会重新设置 _entry_price 和 _best_price
            self._best_price = None
            self._entry_price = None

        self._last_position = current_pos

    # ==================================================================
    # 信号生成（多因子评分系统）
    # ==================================================================

    def _generate_signal(self, df: pd.DataFrame, current_pos: float) -> float:
        """多因子置信度评分信号生成器。

        所有因子贡献评分，入场需要:
          1. 明确的趋势方向（EMA 趋势过滤 + EMA 交叉排列一致）
          2. 评分 >= min_entry_conditions（来自触发条件 + 加分项）

        触发条件（每项 1 分）:
          - EMA 金叉/死叉刚发生
          - 突破波动高低点 + 成交量放大
          - RSI 从超卖/超买回升
          - 价格回踩趋势方向 EMA

        加分项（每项 0.5 分）:
          - ADX 确认强趋势
          - 成交量高于均值

        返回 +1（做多）、-1（做空）或 0（观望/持仓不变）。
        """
        if df is None or df.empty:
            return 0.0
        if PRICE_COL not in df.columns or VOL_COL not in df.columns:
            return 0.0

        max_period = max(
            self.ema_trend_period, self.ema_slow, self.adx_period,
            self.rsi_period, self.atr_period, self.swing_lookback,
        )
        if len(df) < max_period + 10:
            return 0.0

        curr_side = 1 if current_pos > 0 else (-1 if current_pos < 0 else 0)

        # ── 风控检查 ─────────────────────────────────────────
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return float(curr_side) if curr_side != 0 else 0.0

        if self._consecutive_losses >= self.max_consecutive_losses:
            self._loss_pause_bars += 1
            if self._loss_pause_bars >= self.loss_pause_timeout:
                # 超时自动重置: 等待太久，恢复交易
                self._consecutive_losses = 0
                self._loss_pause_bars = 0
            else:
                # 仍在暂停: 持有现有仓位，不开新仓
                return float(curr_side) if curr_side != 0 else 0.0

        # ── 计算指标 ─────────────────────────────────────────
        closes = df[PRICE_COL].astype(float)
        highs = df["high"].astype(float) if "high" in df.columns else closes
        lows = df["low"].astype(float) if "low" in df.columns else closes
        volumes = df[VOL_COL].astype(float)

        current_price = closes.iloc[-1]
        current_vol = volumes.iloc[-1]

        ema_trend = self._calc_ema(closes, self.ema_trend_period).iloc[-1]
        ema_fast_val = self._calc_ema(closes, self.ema_fast).iloc[-1]
        ema_slow_val = self._calc_ema(closes, self.ema_slow).iloc[-1]
        rsi = self._calc_rsi(closes, self.rsi_period).iloc[-1]
        rsi_prev = self._calc_rsi(closes, self.rsi_period).iloc[-2] if len(closes) > 1 else rsi
        adx = self._calc_adx(highs, lows, closes, self.adx_period).iloc[-1]

        # NaN 安全处理 → 保持现有仓位
        if any(np.isnan(v) for v in [ema_trend, ema_fast_val, ema_slow_val, rsi, adx]):
            return float(curr_side) if curr_side != 0 else 0.0

        # ══════════════════════════════════════════════════════════
        # 市场状态检测: ADX < adx_no_trade → 确定性震荡市
        # ══════════════════════════════════════════════════════════
        if adx < self.adx_no_trade and curr_side == 0:
            # 完全无趋势 — 不开新仓
            self._last_ema_fast = ema_fast_val
            self._last_ema_slow = ema_slow_val
            return 0.0

        # ══════════════════════════════════════════════════════════
        # 第一步: 趋势方向判定（两者必须一致，否则不入场）
        # 使用 EMA(100) 替代 SMA(200)，大幅减少滞后。
        # ══════════════════════════════════════════════════════════
        buf = self.ema_trend_buffer
        ema_trend_bullish = current_price > ema_trend * (1 + buf)
        ema_trend_bearish = current_price < ema_trend * (1 - buf)
        ema_cross_bullish = ema_fast_val > ema_slow_val * 1.001
        ema_cross_bearish = ema_fast_val < ema_slow_val * 0.999

        trend_long = ema_trend_bullish and ema_cross_bullish
        trend_short = ema_trend_bearish and ema_cross_bearish

        if not trend_long and not trend_short:
            # 趋势不明确 → 持有现有仓位，不开新仓
            self._last_ema_fast = ema_fast_val
            self._last_ema_slow = ema_slow_val
            if curr_side != 0:
                # 同步更新 _last_side，避免后续评分分支因不匹配而重置计数器
                if curr_side == self._last_side:
                    self._hold_bars += 1
                else:
                    self._hold_bars = 1
                    self._last_side = curr_side
            return float(curr_side) if curr_side != 0 else 0.0

        direction = 1 if trend_long else -1

        # ══════════════════════════════════════════════════════════
        # 第二步: 入场触发条件（累计评分）
        # ══════════════════════════════════════════════════════════
        bull_score = 0.0
        bear_score = 0.0

        # ── 触发 1: EMA 金叉/死叉 — 1 分 ────────────────────
        if self._last_ema_fast is not None and self._last_ema_slow is not None:
            prev_fast_above = self._last_ema_fast > self._last_ema_slow
            curr_fast_above = ema_fast_val > ema_slow_val
            if not prev_fast_above and curr_fast_above:
                bull_score += 1.0   # 金叉
            elif prev_fast_above and not curr_fast_above:
                bear_score += 1.0   # 死叉

        self._last_ema_fast = ema_fast_val
        self._last_ema_slow = ema_slow_val

        # ── 触发 2: 突破波动高低点 + 成交量放大 — 1 分 ───────
        swing_high, swing_low = self._find_swing_points(highs, lows, self.swing_lookback)
        vol_surge = self._check_volume_surge(
            volumes, current_vol, self.vol_surge_lookback, self.vol_surge_multiplier,
        )
        if swing_high is not None and current_price > swing_high and vol_surge:
            bull_score += 1.0
        if swing_low is not None and current_price < swing_low and vol_surge:
            bear_score += 1.0

        # ── 触发 3: RSI 从极值回升 — 1 分 ────────────────────
        #    RSI 38/62（而非 30/70）— 在 1 分钟 BTC 上实际能触发
        if rsi_prev < self.rsi_oversold and rsi > rsi_prev:
            bull_score += 1.0   # 从超卖回升
        if rsi_prev > self.rsi_overbought and rsi < rsi_prev:
            bear_score += 1.0   # 从超买回落

        # ── 触发 4: 价格回踩趋势方向 EMA — 1 分 ──────────────
        #    更紧范围: -0.1% 到 +0.15%（旧版 -0.3% 到 +0.5%）
        #    更严格 RSI 过滤: 做多要求 < 42，做空要求 > 58
        if ema_fast_val > 0:
            price_to_ema = (current_price - ema_fast_val) / ema_fast_val
            if direction == 1 and -0.001 <= price_to_ema <= 0.0015 and rsi < 42:
                bull_score += 1.0
            if direction == -1 and -0.0015 <= price_to_ema <= 0.001 and rsi > 58:
                bear_score += 1.0

        # ══════════════════════════════════════════════════════════
        # 第三步: 置信度加分项（每项 +0.5 分）
        # ══════════════════════════════════════════════════════════

        # 加分 A: ADX 确认强趋势
        if adx > self.adx_threshold:
            if direction == 1:
                bull_score += 0.5
            else:
                bear_score += 0.5

        # 加分 B: 成交量高于均值（即使未突破波动点）
        if vol_surge:
            if direction == 1:
                bull_score += 0.5
            else:
                bear_score += 0.5

        # ══════════════════════════════════════════════════════════
        # 第四步: 决策
        # ══════════════════════════════════════════════════════════
        score = bull_score if direction == 1 else bear_score

        if score < self.min_entry_conditions:
            # 置信度不足 → 持有现有仓位，不开新仓
            if curr_side != 0:
                dynamic_hold = self._dynamic_hold_bars(adx)
                if curr_side == self._last_side:
                    self._hold_bars += 1
                else:
                    self._hold_bars = 1
                    self._last_side = curr_side
                if self._hold_bars < dynamic_hold:
                    return float(curr_side)
                # 超过持仓期限: 如果趋势仍一致则继续持有
                if np.sign(direction) == curr_side:
                    return float(curr_side)
            return 0.0

        signal = float(direction)

        # ── 持仓期限检查（防止过早反转） ─────────────────────
        if curr_side == 0:
            self._hold_bars = 0
            self._last_side = 0
        else:
            if curr_side == self._last_side:
                self._hold_bars += 1
            else:
                self._hold_bars = 1
                self._last_side = curr_side

        # 如果信号与当前仓位方向相反，需要满足动态持仓周期才允许反转
        if curr_side != 0 and np.sign(signal) != curr_side:
            dynamic_hold = self._dynamic_hold_bars(adx)
            if self._hold_bars < dynamic_hold:
                return float(curr_side)  # 继续持有

        return signal

    # ==================================================================
    # 仓位管理
    # ==================================================================

    def _clamp_sizing(self, sizing: Dict[str, float], price: float, equity: float) -> Dict[str, float]:
        """强制执行杠杆和名义价值的硬性限制。

        规则:
          1. 杠杆限制在 [min_leverage, max_leverage]（默认 5-10 倍）
          2. 名义价值限制在 [min_notional_pct, max_notional_pct] × 权益
            （默认权益的 10%-20%）
          3. 数量根据限制后的名义价值重新计算

        注意: 在 BTC 1 分钟图上，名义价值限制（10-20% 权益）通常是实际约束，
        实际每笔风险远低于 risk_per_trade 目标。这是设计如此 — 名义价值限制
        提供了仓位暴露的绝对安全上限。
        """
        qty = sizing["quantity"]
        lev = sizing["leverage"]
        notional = qty * price

        # ── 限制杠杆 ────────────────────────────────────────
        lev = max(self.min_leverage, min(self.max_leverage, lev))

        # ── 限制名义价值在 [min_pct, max_pct] × 权益 ────────
        if equity > 0:
            min_notional = equity * self.min_notional_pct
            max_notional = equity * self.max_notional_pct

            if notional < min_notional:
                notional = min_notional
            elif notional > max_notional:
                notional = max_notional

            qty = notional / price if price > 0 else qty
            qty = max(qty, self.min_quantity)
            qty = round(qty, self.quantity_precision)
            notional = qty * price

            required_lev = max(1, int(np.ceil(notional / equity)))
            lev = max(self.min_leverage, min(self.max_leverage, required_lev))

        # ── 计算实际风险（用于报告） ─────────────────────────
        sl_distance = sizing.get("sl_distance", 0.0)
        actual_risk_usdt = qty * sl_distance if sl_distance > 0 else 0.0
        actual_risk_pct = actual_risk_usdt / equity if equity > 0 else 0.0

        sizing["quantity"] = qty
        sizing["leverage"] = lev
        sizing["notional"] = notional
        if equity > 0:
            sizing["notional_pct"] = round(notional / equity, 4)
        sizing["actual_risk_usdt"] = round(actual_risk_usdt, 4)
        sizing["actual_risk_pct"] = round(actual_risk_pct, 6)
        sizing["clamped"] = True
        return sizing

    def _calculate_sizing(
        self,
        df: pd.DataFrame,
        equity: float,
    ) -> Dict[str, float]:
        """根据 sizing_mode 计算数量和杠杆，然后应用硬性限制。"""
        closes = df[PRICE_COL].astype(float)
        price = closes.iloc[-1]

        if self.sizing_mode == "fixed":
            raw = PositionSizer.fixed(self.quantity, self.leverage, price)
            return self._clamp_sizing(raw, price, equity)

        highs = df["high"].astype(float) if "high" in df.columns else closes
        lows = df["low"].astype(float) if "low" in df.columns else closes
        atr_series = self._calc_atr(highs, lows, closes, self.atr_period)
        atr = atr_series.iloc[-1]
        if np.isnan(atr) or atr <= 0:
            raw = PositionSizer.fixed(self.quantity, self.leverage, price)
            return self._clamp_sizing(raw, price, equity)

        if self.sizing_mode == "risk_pct":
            raw = PositionSizer.risk_percent(
                equity=equity,
                risk_pct=self.risk_per_trade,
                price=price,
                atr=atr,
                atr_sl_multiplier=self.atr_sl_multiplier,
                max_leverage=self.max_leverage,
                min_quantity=self.min_quantity,
                quantity_precision=self.quantity_precision,
            )

        elif self.sizing_mode == "volatility":
            raw = PositionSizer.volatility_target(
                equity=equity,
                target_vol=self.target_vol,
                price=price,
                atr=atr,
                max_leverage=self.max_leverage,
                min_quantity=self.min_quantity,
                quantity_precision=self.quantity_precision,
            )

        elif self.sizing_mode == "kelly":
            raw = PositionSizer.kelly(
                equity=equity,
                win_rate=self.kelly_win_rate,
                avg_win=self.kelly_avg_win,
                avg_loss=1.0,
                price=price,
                fraction=self.kelly_fraction,
                max_leverage=self.max_leverage,
                min_quantity=self.min_quantity,
                quantity_precision=self.quantity_precision,
            )

        else:
            raw = PositionSizer.fixed(self.quantity, self.leverage, price)

        return self._clamp_sizing(raw, price, equity)

    # ==================================================================
    # 手续费模型
    # ==================================================================

    def _compute_fee_info(self, price: float, quantity: float, sl_distance: float, tp_distance: float) -> Dict[str, Any]:
        """计算往返手续费和扣费后的有效风险回报比。

        返回手续费明细和扣费后的有效 R:R。仅供参考 — 止盈止损价格不做调整。
        """
        notional = quantity * price
        fee_per_side = notional * self.fee_rate
        round_trip_fee = fee_per_side * 2

        sl_loss = quantity * sl_distance if sl_distance > 0 else 0.0
        tp_profit = quantity * tp_distance if tp_distance > 0 else 0.0

        # 扣费后实际盈亏
        effective_sl_loss = sl_loss + round_trip_fee    # 亏损 = 止损 + 手续费
        effective_tp_profit = tp_profit - round_trip_fee  # 盈利 = 止盈 - 手续费

        if effective_sl_loss > 0 and effective_tp_profit > 0:
            effective_rr = round(effective_tp_profit / effective_sl_loss, 3)
        elif effective_sl_loss > 0:
            effective_rr = 0.0
        else:
            effective_rr = float("inf")

        # 盈亏平衡胜率: WR = 1 / (1 + R:R)
        breakeven_wr = round(1.0 / (1.0 + effective_rr), 3) if effective_rr > 0 else 1.0

        return {
            "fee_per_side": round(fee_per_side, 4),
            "round_trip_fee": round(round_trip_fee, 4),
            "sl_loss_raw": round(sl_loss, 4),
            "tp_profit_raw": round(tp_profit, 4),
            "effective_sl_loss": round(effective_sl_loss, 4),
            "effective_tp_profit": round(effective_tp_profit, 4),
            "effective_rr": effective_rr,
            "breakeven_win_rate": breakeven_wr,
            "fee_pct_of_sl": round(round_trip_fee / sl_loss * 100, 1) if sl_loss > 0 else 0.0,
        }

    # ==================================================================
    # 追踪止损
    # ==================================================================

    def _compute_trailing_stop(
        self,
        current_pos: float,
        price: float,
        atr: float,
    ) -> Dict[str, Any]:
        """计算当前追踪止损价位（基于持仓以来最佳价格）。

        调用方应在追踪止损向有利方向移动时更新 Binance 止损
        （多仓: 新止损 > 旧止损；空仓: 新止损 < 旧止损）。
        """
        if current_pos == 0 or atr <= 0:
            return {"active": False, "should_update": False, "sl_price": None,
                    "best_price": None, "entry_price": self._entry_price}

        sl_distance = atr * self.atr_sl_multiplier

        if current_pos > 0:
            # 多仓: 止损跟随最高价下方
            if self._best_price is None or price > self._best_price:
                self._best_price = price
            trailing_sl = round(self._best_price - sl_distance, 2)
        else:
            # 空仓: 止损跟随最低价上方
            if self._best_price is None or price < self._best_price:
                self._best_price = price
            trailing_sl = round(self._best_price + sl_distance, 2)

        # 判断是否需要更新交易所止损
        # 仅在止损向盈利方向移动时更新
        should_update = False
        if self._entry_price is not None:
            if current_pos > 0:
                # 多仓: 追踪止损需高于初始止损 + 10% 缓冲
                initial_sl = self._entry_price - sl_distance
                should_update = trailing_sl > initial_sl + sl_distance * 0.1
            else:
                # 空仓: 追踪止损需低于初始止损 - 10% 缓冲
                initial_sl = self._entry_price + sl_distance
                should_update = trailing_sl < initial_sl - sl_distance * 0.1

        return {
            "active": True,
            "should_update": should_update,
            "sl_price": trailing_sl,
            "best_price": self._best_price,
            "entry_price": self._entry_price,
            "sl_distance": round(sl_distance, 2),
            "unrealized_from_best": round(
                abs(price - self._best_price) if self._best_price else 0.0, 2,
            ),
        }

    # ==================================================================
    # 构建订单
    # ==================================================================

    def _build_order(
        self,
        signal: int,
        current_pos: float,
        sizing: Dict[str, float],
        price: float,
        atr: float,
    ) -> Dict[str, Any]:
        """根据信号构建 Binance 合约订单。

        Binance 单边模式 (position_side=BOTH) 下:
          BUY  数量 = 平空量 + 开多量（带止损）
          SELL 数量 = 平多量 + 开空量（带止损）
          CLOSE = reduce_only 平仓
          HOLD  = 无订单

        use_trailing_stop=True（默认）时:
          - 入场仅设止损（不设止盈）
          - 调用方根据 trailing_stop 输出每 bar 更新止损

        use_trailing_stop=False 时:
          - 入场同时设止盈和止损

        所有订单统一发送到 POST /api/order/tpsl。
        """
        cur_side = 1 if current_pos > 0 else (-1 if current_pos < 0 else 0)
        cur_amt = abs(current_pos)

        # ── HOLD: 信号与当前仓位一致 ────────────────────────
        if signal == cur_side:
            return {"signal": "HOLD", "order": None, "meta": {}}

        meta: Dict[str, Any] = {}

        # ── CLOSE: 信号=0，有仓位 → reduce_only 平仓 ────────
        if signal == 0:
            if cur_side != 0 and cur_amt > 0:
                order = {
                    "symbol": self.symbol,
                    "side": "SELL" if cur_side == 1 else "BUY",
                    "type": "MARKET",
                    "quantity": cur_amt,
                    "position_side": "BOTH",
                    "reduce_only": True,
                }
                return {"signal": "CLOSE", "order": order, "meta": {}}
            return {"signal": "HOLD", "order": None, "meta": {}}

        # ── BUY / SELL: 单笔订单完成平仓+开仓 ──────────────
        order_side = "BUY" if signal == 1 else "SELL"
        open_qty = sizing["quantity"]

        # 如果有反向持仓，数量 = 平仓量 + 开仓量
        if cur_side != 0 and cur_side != signal:
            total_qty = cur_amt + open_qty
        else:
            total_qty = open_qty

        total_qty = round(total_qty, self.quantity_precision)

        order: Dict[str, Any] = {
            "symbol": self.symbol,
            "side": order_side,
            "type": "MARKET",
            "quantity": total_qty,
            "position_side": "BOTH",
        }

        sl_distance = 0.0
        tp_distance = 0.0

        # 基于 ATR 的止损（始终设置）
        if atr > 0:
            sl_distance = atr * self.atr_sl_multiplier

            if signal == 1:  # 做多
                sl_price = round(price - sl_distance, 2)
            else:            # 做空
                sl_price = round(price + sl_distance, 2)

            order["tp_sl_mode"] = "PRICE"
            order["stop_loss"] = sl_price

            meta["sl_price"] = sl_price
            meta["sl_distance"] = round(sl_distance, 2)

            # 止盈: 仅在不使用追踪止损时设置
            if not self.use_trailing_stop:
                tp_distance = atr * self.atr_tp_multiplier
                if signal == 1:
                    tp_price = round(price + tp_distance, 2)
                else:
                    tp_price = round(price - tp_distance, 2)

                order["take_profit"] = tp_price
                meta["tp_price"] = tp_price
                meta["tp_distance"] = round(tp_distance, 2)
                meta["raw_rr"] = round(self.atr_tp_multiplier / self.atr_sl_multiplier, 2)

        # 记录入场价（用于追踪止损和盈亏自动推断）
        self._entry_price = price
        self._best_price = price

        # 手续费信息
        fee_info = self._compute_fee_info(price, open_qty, sl_distance, tp_distance)
        meta["fee"] = fee_info

        # 数量明细（始终包含）
        close_qty = cur_amt if cur_side != 0 and cur_side != signal else 0.0
        meta["entry_price"] = price
        meta["close_qty"] = close_qty
        meta["open_qty"] = open_qty
        meta["total_qty"] = total_qty
        meta["mode"] = "trailing_stop" if self.use_trailing_stop else "fixed_tpsl"

        sig_name = "BUY" if signal == 1 else "SELL"
        return {"signal": sig_name, "order": order, "meta": meta}

    # ==================================================================
    # __call__ — 主入口（与 EMA 策略相同模式）
    # ==================================================================

    async def __call__(
        self,
        df: pd.DataFrame,
        current_pos: float = 0.0,
        equity: float = 0.0,
    ) -> Dict[str, Any]:
        """根据输入 K 线数据生成 Binance 合约订单。

        参数
        ----------
        df : pd.DataFrame
            OHLCV K 线数据，需包含列: open, high, low, close, volume。
            行数应 >= ema_trend_period + 10。
        current_pos : float
            当前仓位数量（正=多仓，负=空仓，0=空仓位）。
        equity : float
            当前账户权益（USDT）。动态仓位管理必需。

        返回
        -------
        Dict[str, Any]
            signal         : str — "BUY" / "SELL" / "CLOSE" / "HOLD"
            order          : dict | None — POST /api/order/tpsl 的完整参数
            leverage       : int — 建议杠杆倍数
            sizing         : dict — 仓位管理详情（含 actual_risk_pct 实际风险百分比）
            atr            : float — 当前 ATR 值
            meta           : dict — 日志信息（止盈止损价、手续费、数量明细）
            risk           : dict — 冷却剩余、连续亏损次数、暂停已等待 bar 数
            trailing_stop  : dict — 追踪止损状态（是否激活、是否需更新、止损价、最佳价）
        """
        # 0. 提前获取当前价格（风控状态推断需要）
        price = float(df["close"].iloc[-1])

        # 1. 更新风控状态（自动根据入场价推断盈亏）
        self._update_risk_state(current_pos, price)

        # 2. 生成信号（包含风控检查、评分、持仓期限逻辑）
        signal = self._generate_signal(df, current_pos)
        sig_int = int(np.sign(signal)) if signal != 0 else 0

        # 3. 计算仓位大小和杠杆
        sizing = self._calculate_sizing(df, equity)

        # 4. 获取 ATR（用于动态止盈止损）
        closes = df["close"].astype(float)
        highs = df["high"].astype(float) if "high" in df.columns else closes
        lows = df["low"].astype(float) if "low" in df.columns else closes
        atr_series = self._calc_atr(highs, lows, closes, self.atr_period)
        current_atr = float(atr_series.iloc[-1]) if len(atr_series) > 0 and not np.isnan(atr_series.iloc[-1]) else 0.0

        # 5. 构建订单
        result = self._build_order(sig_int, current_pos, sizing, price, current_atr)

        # 6. 计算追踪止损（适用于现有仓位或即将开的新仓位）
        effective_pos = current_pos
        if result["signal"] in ("BUY", "SELL"):
            # 订单成交后将有新仓位
            if result["signal"] == "BUY":
                effective_pos = sizing["quantity"]
            else:
                effective_pos = -sizing["quantity"]
        trailing_stop = self._compute_trailing_stop(effective_pos, price, current_atr)

        return {
            "signal": result["signal"],
            "order": result["order"],
            "leverage": sizing["leverage"],
            "sizing": sizing,
            "atr": current_atr,
            "meta": result["meta"],
            "risk": {
                "cooldown_remaining": self._cooldown_remaining,
                "consecutive_losses": self._consecutive_losses,
                "loss_pause_bars": self._loss_pause_bars,
                "hold_bars": self._hold_bars,
            },
            "trailing_stop": trailing_stop,
        }
