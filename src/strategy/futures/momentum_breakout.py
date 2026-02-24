"""
动量突破策略 — Binance USDT-M 永续合约 (BTCUSDT) — 1m 时间框架版 (v3)

一个适度激进的波动率突破策略，专门捕捉 BTC "波动率压缩 → 爆发" 的模式。
针对 1m K 线设计，所有阈值按 1m 行情特性校准：
  - 1m ATR ≈ 45 USD (0.066%)
  - 5-bar ROC 中位数 ≈ 0.08%，p90 ≈ 0.26%，p93-p95 ≈ 0.40%

设计理念: **等待压缩，捕捉爆发，顺势追踪**
  - Keltner Channel + BB Squeeze 识别波动率压缩（标准 TradingView 做法）
  - BB 突破为硬性必要前置条件（不突破不入场）
  - 入场评分 >= 3.5（含 MACD/OBV/RSI/ROC/MFI/ADX 多因子）
  - EMA50 × EMA200 双均线趋势一致性过滤（顺势交易）
  - EMA(200) 价格位置过滤（200 分钟 ≈ 3.3h 趋势）
  - 入场后策略层自主管理两阶段退出（不设交易所固定 TP）:
    Phase 1: 等待追踪止损激活（盈利 >= 2.0×ATR ≈ 90 USD）
    Phase 2: 追踪最高/最低价，回撤 1.2×ATR 即止盈

信号生成 (v3):
  前置硬性条件（必须全部通过）:
    1. BB 外轨突破（price > BB_upper 或 price < BB_lower）
    2. KC-BB Squeeze 在最近 3 bar 内发生过
    3. ATR >= ATR_MA×0.85 且 ATR 正在扩张（squeeze 释放阶段）
    4. EMA50/200 双均线方向与入场方向一致
  评分（需 >= 3.5 分，满分 5.0）:
     - BB 突破确认                             → 1.0 分
     - 成交量 > 1.5× 均值                      → 0.5 分
     - OBV > OBV_MA(21)（资金流向确认）         → 0.5 分
     - MACD 柱状图方向一致且递增               → 1.0 分
     - RSI > 45 (做多) / < 55 (做空)           → 0.5 分
     - ROC(5) > 0.4%（p93-p95 级别动量）       → 0.5 分
     - MFI < 55 (做多) / > 45 (做空)           → 0.5 分
     - ADX > 20 + DI 方向一致                  → 0.5 分（加分项）

风控机制 (v3):
  - 杠杆: 5-8 倍
  - 名义价值: 15-50% 权益
  - SL: 2.0× ATR ≈ 90 USD（收窄自 2.5×，切损更快，改善 R:R）
  - 追踪止损: 盈利 >= 2.0×ATR 激活（≈ 90 USD），回撤 1.2×ATR 止盈（收紧保护）
  - 安全 TP: 4×ATR（追踪未激活时的极端跳空保护）
  - 亏损冷却: 20 bar（20 分钟）/ 盈利冷却: 8 bar（8 分钟）
  - 最多连续 2 次亏损 → 暂停 200 bar（3.3 小时）
  - 最大持仓: 120 bar（2 小时）

v3 改进点 (vs v2):
  - BB 突破升级为必要前置条件（非评分项），防止"凑分"型假突破
  - min_entry_score 3.0 → 3.5（更严格）
  - roc_threshold 0.3% → 0.4%（更强动量要求）
  - ATR 门控放宽至 ATR >= ATR_MA×0.85 且 ATR 扩张（修复与 squeeze 互斥问题）
  - 止损 2.5→2.0×ATR，追踪激活 1.5→2.0×ATR，追踪间距 1.5→1.2×ATR（改善 R:R）
  - 新增 EMA50+EMA200 双均线方向过滤（解决 61% 逆势空头问题）
  - 冷却期 30 → 20 bar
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


class MomentumBreakoutStrategy(Strategy):
    """动量突破策略 — 波动率压缩突破 + 策略层追踪止损。"""

    # ── 策略元信息 ────────────────────────────────────────────
    name: str = Field(default="momentum_breakout", description="策略名称")
    description: str = Field(
        default="动量突破策略 — 波动率压缩突破、策略层追踪止损",
        description="策略描述",
    )
    factor_names: List[str] = Field(
        default=["bb", "macd", "roc", "atr", "adx", "ema", "rsi", "obv", "mfi"],
        description="使用的因子（ema 因子会计算 ema_50 和 ema_200 双均线）",
    )

    # ── 交易参数 ──────────────────────────────────────────────
    symbol: str = Field(default="BTCUSDT", description="交易对")
    quantity_precision: int = Field(default=3, description="数量精度")
    min_quantity: float = Field(default=0.02, description="最小下单数量")

    # ── 仓位管理 ──────────────────────────────────────────────
    risk_per_trade: float = Field(default=0.02, description="每笔风险 2% 权益")
    atr_sl_multiplier: float = Field(
        default=1.5,
        description=(
            "止损 = 1.5× ATR（修复 B: 2.0→1.5，更快止损以改善 R:R）。"
            "配合固定 TP=3.0×ATR 实现 R:R=2.0，满足费后正期望条件。"
        ),
    )
    atr_tp_multiplier: float = Field(
        default=3.0,
        description=(
            "固定 TP = 3.0× ATR（修复 B: 4.0→3.0，实际可触达的目标位）。"
            "配合 SL=1.5×ATR 实现 R:R=2.0: E[gross]=0.75×ATR×qty > 4 USDT（ATR≥80）。"
        ),
    )
    use_trailing_stop_mode: bool = Field(
        default=False,
        description=(
            "修复 B: 控制是否使用追踪止损模式。"
            "False（默认）= 使用固定 TP+SL（R:R=2.0，费后正期望）；"
            "True = 使用追踪止损模式（策略内部管理退出，适合强趋势行情）。"
        ),
    )
    trailing_activation: float = Field(
        default=2.0,
        description=(
            "盈利 >= 2.0× ATR 后激活追踪止损（≈ 90 USD @ 1m）。"
            "提高自 1.5×ATR，只追踪真正有效的强势突破，过滤噪声回弹。"
        ),
    )
    trailing_atr_mult: float = Field(
        default=1.2,
        description=(
            "追踪止损间距 = 1.2× ATR。"
            "收紧自 1.5×ATR，激活后更快锁定利润。"
        ),
    )
    min_leverage: int = Field(default=5, description="最小杠杆 5 倍")
    max_leverage: int = Field(default=10, description="最大杠杆 10 倍")
    min_notional_pct: float = Field(
        default=1.0,
        description="最小名义价值 100% 权益（≈20%保证金@5x，统一仓位风格）",
    )
    max_notional_pct: float = Field(default=1.0, description="最大名义价值 100% 权益（固定）")
    fee_rate: float = Field(default=DEFAULT_TAKER_FEE, description="单边手续费率")

    # ── Squeeze / Keltner Channel 参数 ─────────────────────────
    bb_period: int = Field(default=20, description="布林带周期")
    kc_atr_mult: float = Field(
        default=1.5,
        description=(
            "Keltner Channel ATR 倍数。KC = BB_middle ± kc_atr_mult × ATR。"
            "Squeeze: BB 收窄到 KC 内部（BB_upper < KC_upper AND BB_lower > KC_lower）。"
            "KC squeeze 比 BB Width 百分位更标准，与 TradingView 主流用法一致。"
        ),
    )
    squeeze_recent_bars: int = Field(
        default=3,
        description="KC-BB squeeze 检测窗口 — 最近 3 bar 内发生过 squeeze 即可",
    )
    bb_freshness_bars: int = Field(
        default=2,
        description=(
            "BB 突破新鲜度检测窗口（修复 C）。"
            "要求入场前最近 bb_freshness_bars 根 bar 内，价格曾有至少一根在 BB 内部。"
            "防止在'旧突破'（价格已在 BB 外运行多 bar）上追涨/追跌。"
            "设为 0 可禁用此过滤。"
        ),
    )

    # ── MACD 参数 ────────────────────────────────────────────
    macd_fast: int = Field(default=12, description="MACD 快线")
    macd_slow: int = Field(default=26, description="MACD 慢线")
    macd_signal: int = Field(default=9, description="MACD 信号线")

    # ── ROC 参数 ─────────────────────────────────────────────
    roc_period: int = Field(default=5, description="ROC 周期")
    roc_threshold: float = Field(
        default=0.4,
        description=(
            "ROC 阈值 (%)。1m 校准: 5-bar 移动 > 0.4% ≈ p93-p95 动量水平（≈ 270 USD）。"
            "调高至 0.4% 以过滤噪声型动量，减少低质量入场。"
        ),
    )

    # ── ATR 参数 & 活跃度过滤 ────────────────────────────────
    atr_period: int = Field(default=14, description="ATR 周期")
    atr_filter_enabled: bool = Field(
        default=True,
        description=(
            "ATR 活跃度门控: 要求 ATR >= ATR_MA×atr_filter_slack 且 ATR 正在扩张（atr > atr_prev），"
            "确保在 squeeze 释放阶段（而非仍处于压缩中）入场。"
            "放宽 15% 余量避免与 KC-BB Squeeze 门控逻辑互斥。"
        ),
    )
    atr_filter_period: int = Field(default=20, description="ATR 均值周期（活跃度基准）")
    atr_filter_slack: float = Field(
        default=0.85,
        description=(
            "ATR 门控宽松系数。ATR >= ATR_MA × atr_filter_slack 即通过。"
            "设为 0.85 允许 squeeze 刚结束时 ATR 仍处于恢复阶段（不要求严格高于均值），"
            "同时配合 ATR 扩张检查防止在真正压缩时入场。"
        ),
    )
    atr_entry_min: float = Field(
        default=70.0,
        description=(
            "ATR 绝对值下限（USD）。ATR < 此值时拒绝所有入场。"
            "根因: 低 ATR 环境下行情移动不足以覆盖往返手续费（4 USDT）。"
            "计算依据: R:R=2.0 时需 ATR >= 74 USD（0.75×ATR×0.072 > 4）。"
            "设为 0 可禁用此过滤。"
        ),
    )
    atr_entry_max: float = Field(
        default=120.0,
        description=(
            "ATR 绝对值上限（USD）。ATR > 此值时拒绝所有入场。"
            "调整: 100 → 120，在 long_only 模式下多头方向在高 ATR 区间（100-120）仍有正期望，"
            "放宽窗口可恢复被过滤的有效多头机会并提升信号频率。"
            "ATR>120 时 SL=1.5×120=180 USD，单笔风险过高，仍予以过滤。"
            "设为 0 可禁用此过滤。"
        ),
    )

    # ── ADX 参数 ────────────────────────────────────────────
    adx_period: int = Field(default=14, description="ADX 周期")
    adx_threshold: float = Field(default=20.0, description="ADX 趋势确认阈值")

    # ── 成交量参数 ───────────────────────────────────────────
    vol_lookback: int = Field(default=20, description="成交量均值回看")
    vol_surge_mult: float = Field(default=1.5, description="成交量放大倍数")

    # ── OBV 参数 (NEW) ───────────────────────────────────────
    obv_ma_period: int = Field(
        default=21,
        description="OBV 均线周期（保留兼容，当前趋势判断已改为斜率方式）",
    )
    obv_slope_period: int = Field(
        default=5,
        description=(
            "OBV 斜率判断回看周期。比较当前 OBV 与 N 根 bar 前的值判断趋势方向。"
            "改进原因: OBV 是累积求和序列，用 SMA 均值比较会在 OBV 长期上涨后持续触发看多，"
            "即使 OBV 已走平或掉头；斜率方向判断能即时反映近期资金流向变化。"
        ),
    )

    # ── RSI 参数 (NEW) ───────────────────────────────────────
    rsi_period: int = Field(default=14, description="RSI 周期")
    rsi_long_threshold: float = Field(
        default=55.0,
        description=(
            "做多需 RSI > 55（上行动量已建立，避免 45-55 中性区间双向计分）。"
            "原值 45 与空头阈值 55 重叠，导致 RSI 在 45-55 时多空各得 +0.5，失去区分效果。"
        ),
    )
    rsi_short_threshold: float = Field(
        default=45.0,
        description=(
            "做空需 RSI < 45（下行动量已建立，避免 45-55 中性区间双向计分）。"
            "原值 55 与多头阈值 45 重叠，调整后与多头阈值 55 之间存在 10 点死区，RSI 方向清晰。"
        ),
    )

    # ── MFI 参数 (NEW) ───────────────────────────────────────
    mfi_period: int = Field(default=14, description="MFI 周期")
    mfi_long_threshold: float = Field(
        default=50.0,
        description=(
            "做多需 MFI > 50（资金净流入，标准 MFI 多空分界线）。"
            "MFI > 50 表示近期典型价格×成交量加权的正向资金流多于反向，确认买压占优。"
        ),
    )
    mfi_short_threshold: float = Field(
        default=50.0,
        description=(
            "做空需 MFI < 50（资金净流出，标准 MFI 多空分界线）。"
            "MFI < 50 表示近期卖压方向的资金流占优，确认空头资金流向。"
        ),
    )

    # ── 评分 & EMA 趋势 ──────────────────────────────────────
    min_entry_score: float = Field(
        default=3.5,
        description=(
            "最低入场分数。满分 5.0，需 >= 3.5（已从 3.0 调高以减少低质量信号）。"
            "评分项: BB突破(1.0) + Volume_surge(0.5) + OBV趋势(0.5) "
            "+ MACD(1.0) + RSI(0.5) + ROC(0.5) + MFI(0.5) + ADX(0.5)。"
            "注意: BB 突破已升级为硬性必要前置条件 (非评分项)，"
            "无 BB 突破则直接拒绝入场，不进入评分流程。"
        ),
    )
    ema_trend_period: int = Field(
        default=200,
        description="EMA 宏观趋势过滤周期（200 分钟 ≈ 3.3h）",
    )
    ema_trend_filter: bool = Field(
        default=True,
        description="EMA 趋势过滤 — 只在 EMA 方向入场",
    )
    ema_fast_period: int = Field(
        default=50,
        description=(
            "短期 EMA 周期（50根1m bar ≈ 50分钟）。"
            "配合 ema_trend_period(200) 构成双均线趋势过滤: "
            "EMA50 > EMA200 = 多头趋势，EMA50 < EMA200 = 空头趋势。"
        ),
    )
    ema_crossover_filter: bool = Field(
        default=True,
        description=(
            "双均线趋势一致性过滤: EMA50 vs EMA200 方向须与入场方向一致。"
            "解决回测中 61% 逆势空头的问题，只做趋势顺势方向的 squeeze 突破。"
        ),
    )
    long_only: bool = Field(
        default=True,
        description=(
            "只做多模式（默认开启）。禁用所有空头信号。"
            "根因: v4 回测中空头 0W/4L（0% 胜率），1m BB 下轨突破在震荡市是超卖反弹点而非空头动能释放，"
            "多头方向 75% 胜率且净正收益。设为 False 可恢复双向交易。"
        ),
    )
    bb_extension_max: float = Field(
        default=0.5,
        description=(
            "BB 突破后允许的最大超涨/超跌幅度（单位: ATR 倍数）。"
            "若当前价格已超出 BB 上轨（或下轨）超过 bb_extension_max × ATR，拒绝入场。"
            "防止在突破瞬间高点/低点追涨杀跌：BB 刚突破时入场 vs 已偏移 0.5×ATR（≈40 USD）再入场是两种完全不同的风险。"
            "设为 0 可禁用此过滤。"
        ),
    )

    # ── 风控 ──────────────────────────────────────────────────
    min_hold_bars: int = Field(default=5, description="最小持仓 5 bar")
    max_hold_bars: int = Field(default=120, description="最大持仓 120 bar")
    cooldown_bars: int = Field(default=20, description="亏损冷却 20 bar（原 30 bar，适度缩短避免过度压制机会）")
    win_cooldown_bars: int = Field(
        default=8,
        description="盈利冷却 8 bar — 突破成功后短暂观望",
    )
    max_consecutive_losses: int = Field(default=2, description="最多连续 2 次亏损")
    loss_pause_timeout: int = Field(default=200, description="暂停 200 bar")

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

    # ── 反追价过滤（breakout 专用，更宽松）──────────────────────
    use_no_chase_filter: bool = Field(default=True, description="是否启用不追价过滤（仅入场时）")
    max_chase_pct: float = Field(
        default=0.008,
        description="相对 EMA50 最大追价偏离（0.008=0.8%）。超过则拒绝入场，等待更好回踩。",
    )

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
        self._reverse_cooldown_remaining: int = 0

    # ==================================================================
    # 风控
    # ==================================================================

    def _update_risk_state(
        self,
        current_pos: float,
        price: float,
        exit_price: Optional[float] = None,
    ):
        """自动推断盈亏并更新风控状态。

        Args:
            current_pos: 当前持仓量（来自模拟客户端）
            price: 当前 bar 收盘价（fallback）
            exit_price: 实际成交价（由 TP/SL 触发时从 filled_orders 中传入）。
                        当提供时，使用精确成交价计算 PnL，而非 bar 收盘价。
        """
        old_exited = (
            (self._last_position != 0.0 and current_pos == 0.0)
            or (self._last_position > 0 and current_pos < 0)
            or (self._last_position < 0 and current_pos > 0)
        )

        if old_exited and self._entry_price is not None:
            # Use actual fill price when available; fall back to bar close.
            fill = exit_price if exit_price is not None else price
            if self._last_position > 0:
                pnl = (fill - self._entry_price) * abs(self._last_position)
            else:
                pnl = (self._entry_price - fill) * abs(self._last_position)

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
        """动量突破信号生成 — v3 改进版。

        v3 改进内容 (vs v2):
          - BB 突破升级为硬性必要前置条件（不再仅是评分项），无突破直接拒绝
          - min_entry_score 提高至 3.5（原 3.0），过滤"凑分"型弱信号
          - roc_threshold 提高至 0.4%（原 0.3%），要求更强的 5-bar 动量
          - ATR 门控放宽至 ATR >= ATR_MA×0.85 且 ATR 正在扩张（修复与 squeeze 的逻辑互斥）
          - 止损收窄至 2.0×ATR（原 2.5×），追踪激活提高至 2.0×ATR，改善 R:R
          - EMA50+EMA200 双均线趋势一致性过滤，解决逆势空头偏差问题

        v2 升级内容 (vs v1):
          - Keltner Channel squeeze 取代 BB Width 百分位
          - OBV/MFI/RSI 多因子评分系统
        """
        curr_side = 1 if current_pos > 0 else (-1 if current_pos < 0 else 0)

        # ── 反向平仓后的等待期（close_then_wait）──────────────────
        if curr_side == 0 and self._reverse_cooldown_remaining > 0:
            self._reverse_cooldown_remaining -= 1
            return 0.0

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
        atr   = safe_float(df[f"atr_{self.atr_period}"].iloc[-1])
        bb_upper = safe_float(df[f"bb_upper_{self.bb_period}"].iloc[-1])
        bb_lower = safe_float(df[f"bb_lower_{self.bb_period}"].iloc[-1])
        macd_hist      = safe_float(df["macd_hist"].iloc[-1], 0.0)
        macd_hist_prev = safe_float(df["macd_hist"].iloc[-2], 0.0) if len(df) > 1 else 0.0
        adx = safe_float(df[f"adx_{self.adx_period}"].iloc[-1], 15.0)

        if price <= 0:
            return 0.0

        # ── 持仓管理（策略层自主管理退出）──────────────────
        if curr_side != 0:
            if curr_side == self._last_side:
                self._hold_bars += 1
            else:
                self._hold_bars = 1
                self._last_side = curr_side

            # (1) 最大持仓 → 平仓
            if self._hold_bars >= self.max_hold_bars:
                return float(-curr_side)

            # (2) 两阶段追踪止损 — 策略层自主管理
            if self._entry_price is not None and atr > 0:
                if curr_side == 1:
                    unrealized = price - self._entry_price
                else:
                    unrealized = self._entry_price - price

                if not self._trailing_active:
                    if unrealized >= self.trailing_activation * atr:
                        self._trailing_active = True
                        if self._best_price is None:
                            self._best_price = price
                    elif unrealized >= self.atr_tp_multiplier * atr:
                        return float(-curr_side)  # 保底 TP（跳空等极端情况）

                if self._trailing_active:
                    if curr_side == 1:
                        if self._best_price is None or price > self._best_price:
                            self._best_price = price
                        trail_sl = self._best_price - self.trailing_atr_mult * atr
                        if price <= trail_sl and self._hold_bars >= self.min_hold_bars:
                            return float(-curr_side)
                    else:
                        if self._best_price is None or price < self._best_price:
                            self._best_price = price
                        trail_sl = self._best_price + self.trailing_atr_mult * atr
                        if price >= trail_sl and self._hold_bars >= self.min_hold_bars:
                            return float(-curr_side)

            return 0.0

        # ═══ 无持仓 — 入场信号评估 ═══════════════════════════

        # ── 门控 1: ATR 活跃度（修复与 KC-BB Squeeze 的逻辑互斥）──────
        # 改进: ATR >= ATR_MA×slack（宽松 15%）且 ATR 正在扩张
        # 原逻辑 (ATR >= ATR_MA) 与 KC-BB Squeeze（ATR 偏低）互斥，导致有效 squeeze 信号被过滤
        if self.atr_filter_enabled and len(df) >= self.atr_filter_period + 1:
            atr_series = df[f"atr_{self.atr_period}"]
            atr_ma = float(atr_series.iloc[-self.atr_filter_period:].mean())
            atr_prev = safe_float(atr_series.iloc[-2])
            atr_expanding = atr > atr_prev               # squeeze 正在释放
            atr_above_floor = atr_ma > 0 and atr >= atr_ma * self.atr_filter_slack
            if not (atr_above_floor and atr_expanding):
                return 0.0  # ATR 低于阈值 或 仍在收缩 → 拒绝入场

        # ── ATR 绝对值窗口过滤（修复 A）──────────────────────────────
        # 低 ATR: 行情移动不足以覆盖往返手续费；高 ATR: 止损过宽单笔风险失控
        if self.atr_entry_min > 0 and atr < self.atr_entry_min:
            return 0.0
        if self.atr_entry_max > 0 and atr > self.atr_entry_max:
            return 0.0

        # ── 门控 2: Keltner Channel Squeeze（BB 必须曾收缩进入 KC 内）──
        # KC = BB_middle ± kc_atr_mult × ATR(14)
        # Squeeze: BB_upper < KC_upper AND BB_lower > KC_lower
        bb_middle_col = f"bb_middle_{self.bb_period}"
        if bb_middle_col not in df.columns or len(df) < self.squeeze_recent_bars + 1:
            return 0.0

        bb_upper_s = df[f"bb_upper_{self.bb_period}"]
        bb_lower_s = df[f"bb_lower_{self.bb_period}"]
        bb_mid_s   = df[bb_middle_col]
        atr_s      = df[f"atr_{self.atr_period}"]

        kc_upper_s = bb_mid_s + self.kc_atr_mult * atr_s
        kc_lower_s = bb_mid_s - self.kc_atr_mult * atr_s
        squeeze_s  = (bb_upper_s < kc_upper_s) & (bb_lower_s > kc_lower_s)

        recent_n = min(self.squeeze_recent_bars, len(squeeze_s))
        had_recent_squeeze = bool(squeeze_s.iloc[-recent_n:].any())
        if not had_recent_squeeze:
            return 0.0  # 最近没有压缩 → 当前突破没有 squeeze 基础

        # ── EMA 宏观趋势 + 双均线方向 ──────────────────────
        ema_col = f"ema_{self.ema_trend_period}"
        ema_val = safe_float(df[ema_col].iloc[-1]) if ema_col in df.columns else 0.0
        ema_fast_col = f"ema_{self.ema_fast_period}"
        ema_fast_val = safe_float(df[ema_fast_col].iloc[-1]) if ema_fast_col in df.columns else 0.0

        # ── 读取新因子 ──────────────────────────────────────
        obv_val     = safe_float(df["obv"].iloc[-1]) if "obv" in df.columns else 0.0
        rsi_val     = safe_float(df[f"rsi_{self.rsi_period}"].iloc[-1], 50.0)
        mfi_val     = safe_float(df[f"mfi_{self.mfi_period}"].iloc[-1], 50.0)

        # OBV 趋势: 比较当前 OBV 与 N 根 bar 前的值（斜率方向）
        # 改进: 累积型指标用 SMA 均值比较会在长期上涨后持续触发看多（即使 OBV 已掉头）
        obv_bull = False
        obv_bear = False
        if "obv" in df.columns and len(df) > self.obv_slope_period:
            obv_series = df["obv"]
            n = min(self.obv_slope_period, len(obv_series) - 1)
            obv_prev = safe_float(obv_series.iloc[-n - 1])
            obv_bull = obv_val > obv_prev   # OBV 上升 → 近期买量累积占优
            obv_bear = obv_val < obv_prev   # OBV 下降 → 近期卖量累积占优

        # ── 前置硬性条件: BB 必须已突破外轨（升级为必要条件，非评分项）──
        # 无 BB 突破则直接拒绝，防止"凑分"型假突破入场
        bb_bull_break = price > bb_upper
        bb_bear_break = price < bb_lower
        if not bb_bull_break and not bb_bear_break:
            return 0.0  # 价格仍在 BB 内部 → 尚未突破，不入场

        # ── BB 突破新鲜度检查（修复 C）─────────────────────────────
        # 要求最近 bb_freshness_bars 根 bar 内，价格曾至少一次处于 BB 内部
        # 防止在"旧突破"（已在 BB 外连续运行多 bar）上追涨/追跌
        if self.bb_freshness_bars > 0 and len(df) > self.bb_freshness_bars + 1:
            n = min(self.bb_freshness_bars, len(df) - 1)
            prev_close = df[PRICE_COL].iloc[-n - 1:-1]
            prev_upper = df[f"bb_upper_{self.bb_period}"].iloc[-n - 1:-1]
            prev_lower = df[f"bb_lower_{self.bb_period}"].iloc[-n - 1:-1]
            was_inside = ((prev_close <= prev_upper) & (prev_close >= prev_lower)).any()
            if not was_inside:
                return 0.0  # 连续多 bar 都在 BB 外 → 追涨杀跌，拒绝

        # ── BB 超涨/超跌过滤（改进 bb_extension_max）──────────────────
        # 若入场价已超出 BB 上轨/下轨超过 bb_extension_max × ATR，说明当前 bar 追涨过度
        # 例: bb_extension_max=0.5, ATR=80 → 允许超出上轨最多 40 USD；超过则放弃
        if self.bb_extension_max > 0 and atr > 0:
            if bb_bull_break and price > bb_upper + self.bb_extension_max * atr:
                return 0.0  # 已超涨，入场成本过高，R:R 恶化
            if bb_bear_break and price < bb_lower - self.bb_extension_max * atr:
                return 0.0  # 已超跌，入场成本过低（对空头），R:R 恶化

        # ── 不追价过滤（breakout 专用）────────────────────────────
        if self.use_no_chase_filter and ema_fast_val > 0:
            if bb_bull_break:
                chase = (price - ema_fast_val) / ema_fast_val
                if chase > self.max_chase_pct:
                    return 0.0
            if bb_bear_break:
                chase = (ema_fast_val - price) / ema_fast_val
                if chase > self.max_chase_pct:
                    return 0.0

        # ── 评分 ────────────────────────────────────────────
        # 满分 5.0，min_entry_score = 3.5
        # [1] BB 突破已作为前置条件检查，在此直接计分（已确认突破）
        bull_score = 0.0
        bear_score = 0.0

        if bb_bull_break:
            bull_score += 1.0
        if bb_bear_break:
            bear_score += 1.0

        # [2] 当前成交量放大（0.5 分）
        if VOL_COL in df.columns and len(df) > self.vol_lookback + 1:
            volumes  = df[VOL_COL].astype(float)
            curr_vol = safe_float(volumes.iloc[-1])
            vol_avg  = float(volumes.iloc[-self.vol_lookback - 1:-1].mean())
            if vol_avg > 0 and curr_vol >= vol_avg * self.vol_surge_mult:
                bull_score += 0.5
                bear_score += 0.5

        # [3] OBV 趋势（0.5 分）
        if obv_bull:
            bull_score += 0.5
        if obv_bear:
            bear_score += 0.5

        # [4] MACD 方向一致且递增（1.0 分）
        if macd_hist > 0 and macd_hist > macd_hist_prev:
            bull_score += 1.0
        if macd_hist < 0 and macd_hist < macd_hist_prev:
            bear_score += 1.0

        # [5] RSI 动量（0.5 分）— 多: RSI > 45, 空: RSI < 55
        if rsi_val > self.rsi_long_threshold:
            bull_score += 0.5
        if rsi_val < self.rsi_short_threshold:
            bear_score += 0.5

        # [6] ROC 加速（0.5 分）
        roc_val = safe_float(df[f"roc_{self.roc_period}"].iloc[-1], 1.0)
        price_change_pct = (1.0 - roc_val) * 100 if roc_val > 0 else 0.0
        if price_change_pct > self.roc_threshold:
            bull_score += 0.5
        if price_change_pct < -self.roc_threshold:
            bear_score += 0.5

        # [7] MFI 资金流向（0.5 分）— 多: MFI > 50（资金净流入）, 空: MFI < 50（资金净流出）
        if mfi_val > self.mfi_long_threshold:
            bull_score += 0.5
        if mfi_val < self.mfi_short_threshold:
            bear_score += 0.5

        # [8] ADX 趋势强度 + DI 方向（0.5 分）
        if adx > self.adx_threshold:
            plus_di  = safe_float(df[f"plus_di_{self.adx_period}"].iloc[-1])
            minus_di = safe_float(df[f"minus_di_{self.adx_period}"].iloc[-1])
            if plus_di > 0 and minus_di > 0:
                if plus_di > minus_di:
                    bull_score += 0.5
                else:
                    bear_score += 0.5

        # ── 决策（含 EMA 单均线 + EMA50/200 双均线趋势过滤）──────────
        # 双均线趋势: EMA50 > EMA200 = 多头结构；EMA50 < EMA200 = 空头结构
        # 解决回测中 61% 逆势空头问题，只做与中期趋势方向一致的突破
        htf_bull = ema_fast_val > 0 and ema_val > 0 and ema_fast_val > ema_val
        htf_bear = ema_fast_val > 0 and ema_val > 0 and ema_fast_val < ema_val

        if bull_score >= self.min_entry_score:
            # EMA200 价格过滤
            if self.ema_trend_filter and ema_val > 0 and price <= ema_val:
                pass  # 价格在 EMA200 以下，不做多
            # EMA50/200 双均线方向过滤
            elif self.ema_crossover_filter and ema_fast_val > 0 and ema_val > 0 and not htf_bull:
                pass  # EMA50 < EMA200（空头结构），不做多
            else:
                self._hold_bars = 0
                self._last_side = 1
                self._trailing_active = False
                return 1.0

        if bear_score >= self.min_entry_score and not self.long_only:
            # EMA200 价格过滤
            if self.ema_trend_filter and ema_val > 0 and price >= ema_val:
                pass  # 价格在 EMA200 以上，不做空
            # EMA50/200 双均线方向过滤
            elif self.ema_crossover_filter and ema_fast_val > 0 and ema_val > 0 and not htf_bear:
                pass  # EMA50 > EMA200（多头结构），不做空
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
        await factor_manager("macd", df)
        await factor_manager("roc", df)
        await factor_manager("atr", df)
        await factor_manager("adx", df)
        await factor_manager("ema", df, periods=[self.ema_trend_period, self.ema_fast_period])
        # v2 新增因子: OBV 趋势、RSI 动量、MFI 资金流向
        await factor_manager("obv", df)
        await factor_manager("rsi", df)
        await factor_manager("mfi", df)

        price = safe_float(df[PRICE_COL].iloc[-1])
        atr = safe_float(df[f"atr_{self.atr_period}"].iloc[-1])

        # 1. 风控 — use actual exit price when provided by the engine
        last_exit_price: Optional[float] = kwargs.get("last_exit_price")
        self._update_risk_state(current_pos, price, exit_price=last_exit_price)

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

        # 4. 下单：use_trailing_stop_mode=False（默认）→ 固定 TP+SL（R:R=2.0）
        #         use_trailing_stop_mode=True  → 策略内追踪止损管理退出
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

        if result["signal"] == "CLOSE" and self.flip_mode == "close_then_wait":
            self._reverse_cooldown_remaining = int(self.reverse_cooldown_bars)
        if result["signal"] in ("LONG", "SHORT"):
            self._entry_price = price
            self._best_price = price

        # 5. 追踪止损信息（供调用方监控）
        effective_pos = current_pos
        if result["signal"] == "LONG":
            effective_pos = sizing["quantity"]
        elif result["signal"] == "SHORT":
            effective_pos = -sizing["quantity"]

        trailing_info, self._best_price = compute_trailing_stop(
            effective_pos, price, atr, self.trailing_atr_mult,
            self._entry_price, self._best_price,
        )
        trailing_info["trailing_active"] = self._trailing_active

        factors_json = build_factors_json(df, [
            f"rsi_{self.rsi_period}",
            f"adx_{self.adx_period}", f"plus_di_{self.adx_period}", f"minus_di_{self.adx_period}",
            f"atr_{self.atr_period}",
            f"bb_upper_{self.bb_period}", f"bb_lower_{self.bb_period}", f"bb_middle_{self.bb_period}",
            f"macd_hist",
            f"roc_{self.roc_period}",
            f"ema_{self.ema_trend_period}", f"ema_{self.ema_fast_period}",
            "obv",
            f"mfi_{self.mfi_period}",
        ], extra={
            "hold_bars": self._hold_bars,
            "consecutive_losses": self._consecutive_losses,
            "cooldown_remaining": self._cooldown_remaining,
        })

        meta = result["meta"]
        meta["factors_json"] = factors_json

        return {
            "signal": result["signal"],
            "order": result["order"],
            "leverage": sizing["leverage"],
            "sizing": sizing,
            "atr": atr,
            "meta": meta,
            "factors_json": factors_json,
            "risk": {
                "cooldown_remaining": self._cooldown_remaining,
                "consecutive_losses": self._consecutive_losses,
                "loss_pause_bars": self._loss_pause_bars,
                "hold_bars": self._hold_bars,
            },
            "trailing_stop": trailing_info,
        }
