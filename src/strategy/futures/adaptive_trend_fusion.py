"""
自适应趋势融合策略 — Binance USDT-M 永续合约 (BTCUSDT)

一个保守的多因子趋势跟踪策略，针对 BTC 永续合约的稳定、低风险盈利进行优化。

设计理念: **少交易、交易好、让盈利奔跑（在 1m 上优先捕捉 squeeze→breakout 的“少数爆发行情”）**
  - 仅在趋势方向明确时入场（EMA 趋势过滤 + EMA 交叉共同确认）
  - 需要多个入场条件同时满足（评分系统，而非单一指标）
  - 默认使用追踪止损 — 不设固定止盈，让盈利在趋势中持续奔跑
  - 1m 重点优化：从“压缩禁止交易”升级为“压缩识别→放量突破入场”
  - 可选固定止盈止损模式（更偏波段），并报告扣除手续费后的实际风险回报比
  - 内置风控机制：止损后冷却、连续亏损暂停（带自动超时重置，防止永久锁死）
  - 手续费/滑点模型，计算真实有效的风险回报比

信号生成（多因子评分系统）:
  1. 市场状态检测: squeeze（BB Width 低位持续）→ 进入“待发射”状态
  2. squeeze breakout 入场（优先级最高）: BB Width 扩张 + 放量 + 突破 swing high/low
  3. 趋势方向判定（趋势延续模式）: 价格 vs EMA(100) + EMA(20/50) 排列
  4. 方向偏置过滤: VWAP(100) / 宏观 EMA(500) 方向一致才允许入场
  5. 趋势延续入场触发条件（需要 >= min_entry_conditions=2.5 分数）:
     - EMA 金叉/死叉（过渡信号）       → 1 分
     - 突破波动高低点 + 成交量放大      → 1 分（lookback=60bar）
     - RSI 从超卖/超买极值回升 (38/62)  → 1 分
     - 价格回踩 EMA 后继续趋势方向      → 1 分
  6. 置信度加分项:
     - ADX 确认强趋势（> 20）         → +0.5 分
     - 成交量高于均值                  → +0.5 分

风控机制:
  - 止损后冷却期（20 bar = 1分钟图上 20 分钟）
  - 最多连续 3 次亏损 → 暂停开仓（200 bar 后自动重置，防止永久锁死）
  - 动态持仓时间: 强趋势持仓最长 2.5 × min_hold_bars(180) = 450 bar（7.5小时）
  - 仓位管理: 杠杆 5 倍，名义价值 15-30% 权益（max $3k per trade）
  - 止损止盈: 默认追踪止损（百分比距离），可选固定 TP/SL；支持结构止损（swing high/low）并限制最大/最小风险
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
from src.factor import factor_manager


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
        min_quantity: float = 0.02,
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
        min_quantity: float = 0.02,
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
        min_quantity: float = 0.02,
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
        default=["ema", "rsi", "adx", "atr", "bb_width", "vwap", "er"],
        description="使用的因子名称列表",
    )

    # ── 交易参数 ──────────────────────────────────────────────
    symbol: str = Field(default="BTCUSDT", description="交易对")
    quantity: float = Field(default=0.02, description="固定下单数量（sizing_mode='fixed' 时使用）")
    leverage: int = Field(default=5, description="固定杠杆倍数（sizing_mode='fixed' 时使用）")
    quantity_precision: int = Field(default=3, description="下单数量小数位数")
    min_quantity: float = Field(default=0.02, description="最小下单数量")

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
        default=2.0,
        description=(
            "止损 ATR 倍数（优化: 2.5→2.0，追踪止损模式下初始 SL 更紧，"
            "单笔亏损更小，与 W/L ratio=1.59 配合可提升期望值）"
        ),
    )
    target_vol: float = Field(default=0.10, description="目标日波动率（波动率模式）")
    kelly_win_rate: float = Field(default=0.55, description="历史胜率（凯利模式）")
    kelly_avg_win: float = Field(default=1.5, description="平均盈亏比（凯利模式）")
    kelly_fraction: float = Field(default=0.5, description="凯利分数（0.5 = 半凯利，更安全）")

    # ── 硬性限制（约束所有动态仓位模式） ──────────────────────
    # 目标：杠杆基本在 5-10 之间，同时单笔保证金占权益约 20%
    # 近似关系：margin_pct ≈ notional_pct / leverage
    # 在 min_leverage=5 约束下，只要把名义价值占比固定在 ~100%，即可得到 1.0/5≈20% 的保证金占用。
    # （若希望实际杠杆更接近 10，还要把名义价值提高到 ~200% equity，手续费/风险会显著上升。）
    min_leverage: int = Field(default=5, description="最小杠杆倍数（保持 5-10 区间）")
    max_leverage: int = Field(default=10, description="最大杠杆倍数（10 倍封顶）")
    min_notional_pct: float = Field(
        default=1.00,
        description=(
            "最小名义价值占权益比例（用于仓位自适应下限）。"
            "与 min_leverage/max_notional_pct 一起决定保证金占用：margin_pct ≈ notional_pct / leverage。"
        ),
    )
    max_notional_pct: float = Field(
        default=1.00,
        description=(
            "最大名义价值占权益比例（用于仓位自适应上限）。"
            "默认配合 min_leverage=5 使单笔保证金占用约为 20%（1.0/5）。"
        ),
    )

    # ── 止盈 / 止损 ──────────────────────────────────────────
    #   模式一（ATR 倍数，默认）:
    #     SL 距离 = atr_sl_multiplier × ATR（1m BTC ATR≈$30-100，SL≈$60-200，幅度 0.1%-0.33%）
    #     TP 距离 = atr_tp_multiplier × ATR（仅 use_trailing_stop=False 时）
    #   模式二（百分比，use_pct_sl_tp=True）:
    #     SL 距离 = sl_pct × 入场价（如 3% → BTC@60k 止损 $1,800）
    #     TP 距离 = tp_pct × 入场价（如 10% → BTC@60k 止盈 $6,000）
    #     适合趋势跟踪 / 波段策略，不依赖 ATR 量级；追踪止损同样支持。
    use_trailing_stop: bool = Field(
        default=True,
        description=(
            "是否使用追踪止损（False=固定止盈止损，True=追踪止损）。"
            "1m 策略默认开启追踪止损以避免固定 TP 限制盈利空间；"
            "固定 TP/SL 更偏“波段出场”，与趋势系统可能存在冲突（见 md 评估）。"
        ),
    )
    atr_tp_multiplier: float = Field(
        default=5.0,
        description="止盈 ATR 倍数（仅在 use_pct_sl_tp=False 且 use_trailing_stop=False 时使用）",
    )
    use_pct_sl_tp: bool = Field(
        default=True,
        description=(
            "百分比止损止盈模式（True=百分比模式，False=ATR 倍数模式）。"
            "百分比模式适合波段/趋势策略，SL/TP 幅度直观固定，不随 ATR 波动；"
            "ATR 模式适合高频 1m 轻仓，止损随波动率自适应。"
        ),
    )
    sl_pct: float = Field(
        default=0.03,
        description=(
            "百分比止损幅度（仅 use_pct_sl_tp=True 时生效）。"
            "默认 3% 用作追踪止损距离（用来承受 1m 噪音，同时不至于过宽）。"
            "若启用结构止损，会根据 swing high/low 动态调整，并限制最大/最小风险区间。"
        ),
    )
    tp_pct: float = Field(
        default=0.10,
        description=(
            "百分比止盈幅度（仅 use_pct_sl_tp=True 且 use_trailing_stop=False 时生效）。"
            "默认 10%（仅固定 TP/SL 模式使用）。趋势模式建议关闭固定 TP，让利润奔跑。"
        ),
    )

    # ── ROI 止盈止损（你要求的模式：ROI 到点就卖，TP/SL 都用 ROI）──────
    use_roi_tpsl: bool = Field(
        default=True,
        description=(
            "是否使用 ROI 模式的 TP/SL（tp_sl_mode='ROI'）。"
            "开启后 take_profit/stop_loss 都填 ROI 百分比（例如 20 表示 20% ROI），"
            "触发价格由交易所/撮合端按 entry_price 与 leverage 自动换算。"
            "注意：开启后将忽略 PRICE 模式下的 take_profit 价格，并且不使用追踪止损更新。"
        ),
    )
    tp_roi_pct: float = Field(
        default=20.0,
        description="止盈 ROI（百分比点，例如 20=20% ROI）。仅 use_roi_tpsl=True 时使用。",
    )
    sl_roi_pct: float = Field(
        default=7.5,
        description="止损 ROI（百分比点，例如 7.5=7.5% ROI）。仅 use_roi_tpsl=True 时使用。",
    )
    roi_sl_use_structure: bool = Field(
        default=False,
        description=(
            "ROI 模式下是否允许用结构止损（swing）折算出来的等效 ROI 覆盖 sl_roi_pct。"
            "默认 False：止损始终固定为 sl_roi_pct，避免出现“某些单子 SL 特别宽→亏很多”的尾部风险。"
        ),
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
        default=20.0,
        description=(
            "ADX 禁止交易阈值（优化: 15→20，与 adx_threshold 对齐）。"
            "ADX 15-20 仍属浅震荡区间，升至 20 可过滤大量低质量入场，"
            "避免在中等震荡市中频繁交易并被手续费侵蚀。"
        ),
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
    swing_lookback: int = Field(
        default=60,
        description=(
            "波动高低点回看周期（优化: 20→60）。"
            "20根1m bar仅覆盖20分钟的高低点，$68k BTC上区间仅~$100-200，"
            "极易被噪声突破产生假信号。60 bar=1小时，对应更有意义的日内支撑阻力。"
        ),
    )
    vol_surge_lookback: int = Field(
        default=60,
        description=(
            "成交量放大回看周期（优化: 20→60）。与 swing_lookback 保持一致，"
            "用1小时均量作为成交量放大判断基准，更稳定地识别真实量能突破。"
        ),
    )
    vol_surge_multiplier: float = Field(default=1.5, description="成交量放大倍数阈值")
    atr_period: int = Field(default=14, description="ATR 周期")

    # ── DI 方向确认（新增，降低“方向判断错→连续止损”）───────────────
    use_di_filter: bool = Field(
        default=True,
        description=(
            "是否启用 +DI/-DI 方向确认。"
            "做多要求 plus_di > minus_di（做空相反），用于过滤 EMA/ADX 仍滞后时的反向入场。"
        ),
    )
    di_min_diff: float = Field(
        default=2.0,
        description="DI 最小优势差值（plus_di - minus_di）。默认 2 表示需要轻微方向优势，减少无效开仓。",
    )

    # ── 趋势度 / 震荡过滤（新增，降低“亏损次数>盈利次数”的核心手段） ─────
    er_period: int = Field(
        default=60,
        description="Efficiency Ratio 周期（60=1小时）。越低越敏感，越高越稳健。",
    )
    er_min_entry: float = Field(
        default=0.28,
        description=(
            "趋势延续模式入场最低趋势度阈值（低于该值视为震荡噪声）。"
            "注意：squeeze→breakout 阶段 ER 往往偏低，因此该阈值不用于 breakout 分支。"
        ),
    )
    er_min_entry_breakout: float = Field(
        default=0.18,
        description=(
            "squeeze→breakout 分支的最低趋势度阈值（更宽松）。"
            "用于过滤极端噪声区间，但避免把 squeeze 结束初期的真实突破全部挡掉。"
        ),
    )
    er_min_reverse_close: float = Field(
        default=0.30,
        description="触发反向平仓（reduce-only close）所需的最低趋势度。避免在低趋势度下被噪声反向信号频繁平仓锁亏。",
    )

    # ── squeeze→breakout 结构确认（新增，降低假突破）─────────────────
    breakout_confirm_window: int = Field(
        default=12,
        description="突破后等待回踩确认的窗口 bar 数（1m 默认 12=12分钟）。",
    )
    breakout_retest_buf_pct: float = Field(
        default=0.0008,
        description="回踩允许偏离突破位的缓冲百分比（0.0008=0.08%）。",
    )
    breakout_confirm_buf_pct: float = Field(
        default=0.0003,
        description="确认入场时要求价格超过/跌破突破位的百分比（0.0003=0.03%）。",
    )
    breakout_cancel_buf_pct: float = Field(
        default=0.0010,
        description="若价格明显回到突破位另一侧（0.1%），则取消 pending breakout。",
    )

    # ── BB Width squeeze / regime（1m 关键优化）───────────────
    bb_width_period: int = Field(
        default=20,
        description="Bollinger Band Width 计算周期（20 bar 标准 BB 参数）",
    )
    bb_width_min_entry: float = Field(
        default=0.008,
        description=(
            "BB Width squeeze 阈值（0.008 = 0.8%）。"
            "1m 优化：不再简单地“低于阈值禁止交易”，而是把它当作 squeeze 识别条件；"
            "当 squeeze 持续一段时间后出现扩张 + 放量突破，优先入场。"
        ),
    )
    bb_width_trend_min: float = Field(
        default=0.010,
        description="趋势延续模式的最小 BB Width（避免在压缩/横盘中使用 EMA 趋势系统）。",
    )
    squeeze_min_bars: int = Field(
        default=30,
        description="触发 squeeze 的最少连续 bar 数（30=30分钟）。",
    )
    squeeze_breakout_window: int = Field(
        default=20,
        description="squeeze 结束后允许突破入场的窗口 bar 数（20=20分钟）。",
    )
    bb_width_expansion_pct: float = Field(
        default=0.15,
        description="BB Width 扩张幅度阈值（当前相对上一根增长 ≥ 15% 视为释放）。",
    )
    use_squeeze_breakout: bool = Field(
        default=True,
        description="是否启用 squeeze→breakout 入场（1m 推荐开启）。",
    )

    # ── VWAP 方向偏置过滤（新增） ────────────────────────────
    vwap_period: int = Field(
        default=100,
        description="滚动 VWAP 计算周期（100 bar ≈ 1.6 小时锚点，平衡响应速度与稳定性）",
    )
    use_vwap_filter: bool = Field(
        default=True,
        description=(
            "是否启用 VWAP 方向偏置过滤（默认开启）。"
            "开启时: 做多仅在价格 > VWAP 时有效，做空仅在价格 < VWAP 时有效，"
            "消除逆 VWAP 的低胜率入场。"
        ),
    )

    # ── 宏观趋势过滤（新增）────────────────────────────────────
    use_macro_trend: bool = Field(
        default=True,
        description=(
            "是否启用宏观 EMA 趋势过滤（默认开启）。"
            "开启时要求价格与 ema_macro_period EMA 方向一致，"
            "防止在宏观下跌中做多或宏观上涨中做空。"
            "Trade 2（LONG 68072，Feb 11 宏观下跌）即为此类逆势入场，增加此过滤后可避免。"
        ),
    )
    ema_macro_period: int = Field(
        default=500,
        description=(
            "宏观趋势 EMA 周期（默认 500 bar = 1m 图上约 8.3 小时）。"
            "用于过滤 EMA(100) 无法捕捉的中期趋势反转。"
            "日内下跌行情中 EMA500 在价格上方形成压制，有效阻止逆势多头入场。"
        ),
    )

    # ── 时间过滤（可选）────────────────────────────────────────
    use_time_filter: bool = Field(
        default=False,
        description="是否启用 UTC 小时过滤（不同交易时段波动/滑点差异显著）。",
    )
    allowed_utc_hours: List[int] = Field(
        default=list(range(7, 23)),
        description="允许交易的 UTC 小时列表（默认覆盖伦敦+美盘主时段）。",
    )

    # ── 结构止损（可选，1m 推荐）────────────────────────────────
    use_structure_sl: bool = Field(
        default=True,
        description="是否启用结构止损（swing high/low）作为初始止损参考，并做最小/最大风险限制。",
    )
    structure_sl_buffer_atr: float = Field(
        default=0.2,
        description="结构止损缓冲（以 ATR 的倍数计），避免刚好扫到 swing 点位。",
    )
    structure_sl_min_pct: float = Field(
        default=0.015,
        description="结构止损最小风险百分比（防止 swing 过近导致过紧止损）。",
    )
    structure_sl_max_pct: float = Field(
        default=0.03,
        description="结构止损最大风险百分比（1m 上 3% 已很宽，防止 swing 过远导致风险过大）。",
    )

    # ── 风控参数 ──────────────────────────────────────────────
    min_hold_bars: int = Field(
        default=180,
        description=(
            "基础最小持仓周期（优化: 30→180）。"
            "1m EMA(20/50) 交叉周期约 500 bar（8 小时），原值 30 bar 完全无法防止快速反转。"
            "新值 180 bar = 3 小时，由 ADX 动态调整上限可达 450 bar（7.5 小时），"
            "与 EMA 实际翻转周期匹配，有效阻止震荡市中的高频来回。"
        ),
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
        default=2.8,
        description=(
            "最低入场分数（优化: 1.5→2.5）。"
            "满分 5.0（4 个触发条件各 1 分 + 2 个加分项各 0.5 分）。"
            "原值 1.5 仅需 EMA 金叉(1.0) + ADX 加分(0.5) 即可入场，几乎每次 EMA 波动都触发。"
            "新值 2.5 要求至少两个完整触发条件共同确认，大幅减少低质量信号频率。"
        ),
    )
    long_only: bool = Field(
        default=False,
        description=(
            "只做多模式（默认关闭，允许双向）。"
            "若开启，将屏蔽空头信号；建议配合 use_macro_trend/use_squeeze_breakout 使用。"
        ),
    )

    # ── 反向信号处理（核心改进：减少 flip 手续费与回吐）──────────────
    flip_mode: str = Field(
        default="close_then_wait",
        description=(
            "反向信号处理模式："
            "'flip' = 直接反手（旧仓平掉并开反向仓，手续费最高）；"
            "'close_only' = 只平仓不反手（减少无效换向与手续费）；"
            "'close_then_wait' = 先平仓，再等待 reverse_cooldown_bars 后才允许反向开仓（默认）。"
        ),
    )
    reverse_cooldown_bars: int = Field(
        default=60,
        description="触发 close_then_wait 后，平仓后等待的 bar 数（1m 上默认 60 分钟）。",
    )

    # ── 金字塔加仓参数 ────────────────────────────────────────
    max_pyramid_adds: int = Field(
        default=0,
        description=(
            "同方向最多加仓次数（优化: 3→0，禁用金字塔加仓）。"
            "1m BTC 的高波动环境中加仓在趋势逆转时倍增亏损，"
            "回测中 4 次双仓出场额外产生 $30 手续费。"
            "设为 0 禁用加仓（仅保留首次入场）。"
        ),
    )
    pyramid_score_boost: float = Field(
        default=1.0,
        description="加仓比首次入场额外需要的评分（首次 1.5，加仓需 1.5+1.0=2.5）",
    )
    pyramid_min_interval: int = Field(
        default=5,
        description="两次加仓之间最少间隔 bar 数（1 分钟图上 5 bar = 5 分钟）",
    )
    pyramid_profit_atr: float = Field(
        default=1.0,
        description="价格必须朝有利方向移动 >= 此值 × ATR 后才允许加仓",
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
        # 金字塔加仓状态
        self._pyramid_count: int = 0       # 当前方向已加仓次数
        self._last_add_bar: int = 0        # 上次加仓时的 _hold_bars 值
        # squeeze / breakout 状态
        self._squeeze_count: int = 0
        self._squeeze_armed: bool = False
        self._squeeze_window_left: int = 0
        # 最近 swing 点（用于结构止损）
        self._last_swing_high: Optional[float] = None
        self._last_swing_low: Optional[float] = None
        # 反向信号冷却（用于 close_then_wait）
        self._reverse_cooldown_remaining: int = 0
        # breakout pending（用于“突破→回踩确认→入场”）
        self._pending_breakout_dir: int = 0
        self._pending_breakout_level: Optional[float] = None
        self._pending_breakout_ttl: int = 0
        self._pending_breakout_retested: bool = False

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

        强趋势（ADX 高）→ 持仓更久，让盈利奔跑，上限 2.5 倍基础值。
        弱趋势（ADX ≤ adx_threshold）→ 维持基础持仓周期（不再缩短）。

        修复: 原来弱趋势 multiplier=0.5 会将 hold 缩短至 90 bar（1.5h），
        与 adx_no_trade=20 冲突——已持仓进入弱趋势时反而更快翻仓。
        改为 multiplier=1.0，弱趋势下保持 min_hold_bars 不变。
        """
        base = self.min_hold_bars
        if adx > self.adx_threshold:
            multiplier = min(adx / self.adx_threshold, 2.5)  # 上限 2.5 倍
        else:
            multiplier = 1.0  # 弱趋势维持基础持仓，不提前翻仓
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
            # 重置金字塔加仓状态
            self._pyramid_count = 0
            self._last_add_bar = 0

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
            return 0.0

        if self._consecutive_losses >= self.max_consecutive_losses:
            self._loss_pause_bars += 1
            if self._loss_pause_bars >= self.loss_pause_timeout:
                # 超时自动重置: 等待太久，恢复交易
                self._consecutive_losses = 0
                self._loss_pause_bars = 0
            else:
                # 仍在暂停: 持有现有仓位，不开新仓
                return 0.0

        # ── 反向平仓后的等待期（close_then_wait）──────────────────
        # 仅在空仓时生效，避免刚平仓就立刻反手开仓导致高频 flip。
        if curr_side == 0 and self._reverse_cooldown_remaining > 0:
            self._reverse_cooldown_remaining -= 1
            return 0.0

        # ── 读取因子值（由 __call__ 中 factor_manager 预计算）──
        closes = df[PRICE_COL].astype(float)
        highs = df["high"].astype(float) if "high" in df.columns else closes
        lows = df["low"].astype(float) if "low" in df.columns else closes
        volumes = df[VOL_COL].astype(float)

        current_price = closes.iloc[-1]
        current_vol = volumes.iloc[-1]

        ema_trend = float(df[f"ema_{self.ema_trend_period}"].iloc[-1])
        ema_fast_val = float(df[f"ema_{self.ema_fast}"].iloc[-1])
        ema_slow_val = float(df[f"ema_{self.ema_slow}"].iloc[-1])
        ema_macro_val = float(df[f"ema_{self.ema_macro_period}"].iloc[-1]) if f"ema_{self.ema_macro_period}" in df.columns else float("nan")
        rsi = float(df[f"rsi_{self.rsi_period}"].iloc[-1])
        rsi_prev = float(df[f"rsi_{self.rsi_period}"].iloc[-2]) if len(df) > 1 else rsi
        adx = float(df[f"adx_{self.adx_period}"].iloc[-1])
        plus_di_col = f"plus_di_{self.adx_period}"
        minus_di_col = f"minus_di_{self.adx_period}"
        plus_di = float(df[plus_di_col].iloc[-1]) if plus_di_col in df.columns else float("nan")
        minus_di = float(df[minus_di_col].iloc[-1]) if minus_di_col in df.columns else float("nan")

        bb_width_col = f"bb_width_{self.bb_width_period}"
        bb_width_val = float(df[bb_width_col].iloc[-1]) if bb_width_col in df.columns else float("nan")

        vwap_col = f"vwap_{self.vwap_period}"
        vwap_val = float(df[vwap_col].iloc[-1]) if vwap_col in df.columns else float("nan")

        er_col = f"er_{self.er_period}"
        er_val = float(df[er_col].iloc[-1]) if er_col in df.columns else float("nan")
        er_prev = float(df[er_col].iloc[-2]) if er_col in df.columns and len(df) >= 2 else float("nan")

        # NaN 安全处理 → HOLD
        if any(np.isnan(v) for v in [ema_trend, ema_fast_val, ema_slow_val, rsi, adx]):
            return 0.0

        # NOTE: ER 过滤放在各分支内部：
        # - squeeze→breakout: 使用更宽松阈值（避免“完全不交易”）
        # - trend continuation: 使用 er_min_entry（过滤震荡来回）

        # ── pending breakout：突破后等待回踩确认再入场 ─────────────
        if (
            curr_side == 0
            and self._pending_breakout_dir != 0
            and self._pending_breakout_ttl > 0
            and self._pending_breakout_level is not None
        ):
            lvl = float(self._pending_breakout_level)
            d = int(self._pending_breakout_dir)
            self._pending_breakout_ttl -= 1

            # Cancel: breakout failed decisively
            if d == 1 and current_price < lvl * (1 - self.breakout_cancel_buf_pct):
                self._pending_breakout_dir = 0
                self._pending_breakout_level = None
                self._pending_breakout_ttl = 0
                self._pending_breakout_retested = False
                return 0.0
            if d == -1 and current_price > lvl * (1 + self.breakout_cancel_buf_pct):
                self._pending_breakout_dir = 0
                self._pending_breakout_level = None
                self._pending_breakout_ttl = 0
                self._pending_breakout_retested = False
                return 0.0

            # Retest detection
            if d == 1:
                if float(lows.iloc[-1]) <= lvl * (1 + self.breakout_retest_buf_pct):
                    self._pending_breakout_retested = True
            else:
                if float(highs.iloc[-1]) >= lvl * (1 - self.breakout_retest_buf_pct):
                    self._pending_breakout_retested = True

            # Confirm entry after retest
            if self._pending_breakout_retested:
                if d == 1 and current_price > lvl * (1 + self.breakout_confirm_buf_pct):
                    if self.use_di_filter and (not np.isnan(plus_di)) and (not np.isnan(minus_di)):
                        if not (plus_di - minus_di >= self.di_min_diff):
                            return 0.0
                    self._pending_breakout_dir = 0
                    self._pending_breakout_level = None
                    self._pending_breakout_ttl = 0
                    self._pending_breakout_retested = False
                    return 1.0
                if d == -1 and current_price < lvl * (1 - self.breakout_confirm_buf_pct):
                    if self.use_di_filter and (not np.isnan(plus_di)) and (not np.isnan(minus_di)):
                        if not (minus_di - plus_di >= self.di_min_diff):
                            return 0.0
                    self._pending_breakout_dir = 0
                    self._pending_breakout_level = None
                    self._pending_breakout_ttl = 0
                    self._pending_breakout_retested = False
                    return -1.0

            # TTL expired → clear
            if self._pending_breakout_ttl <= 0:
                self._pending_breakout_dir = 0
                self._pending_breakout_level = None
                self._pending_breakout_ttl = 0
                self._pending_breakout_retested = False

        # ── 时间过滤（可选）────────────────────────────────────
        if self.use_time_filter and curr_side == 0:
            ts = None
            if isinstance(df.index, pd.DatetimeIndex) and len(df.index) > 0:
                ts = df.index[-1]
            elif "timestamp" in df.columns:
                ts = pd.to_datetime(df["timestamp"].iloc[-1], errors="coerce", utc=True)
            if ts is not None and not pd.isna(ts):
                try:
                    if ts.tzinfo is None:
                        ts = ts.tz_localize("UTC")
                    hour = int(ts.hour)
                    if hour not in self.allowed_utc_hours:
                        self._last_ema_fast = ema_fast_val
                        self._last_ema_slow = ema_slow_val
                        return 0.0
                except Exception:
                    # 解析失败则不启用时间过滤
                    pass

        # ── 结构信息（swing / volume）───────────────────────────
        swing_high, swing_low = self._find_swing_points(highs, lows, self.swing_lookback)
        self._last_swing_high = swing_high
        self._last_swing_low = swing_low
        vol_surge = self._check_volume_surge(
            volumes, current_vol, self.vol_surge_lookback, self.vol_surge_multiplier,
        )

        # ══════════════════════════════════════════════════════════
        # 1m 优先模式：squeeze → breakout（替代“压缩禁止交易”）
        # ══════════════════════════════════════════════════════════
        bb_width_prev = float("nan")
        if bb_width_col in df.columns and len(df) >= 2 and not np.isnan(df[bb_width_col].iloc[-2]):
            bb_width_prev = float(df[bb_width_col].iloc[-2])

        if self.use_squeeze_breakout and curr_side == 0 and not np.isnan(bb_width_val):
            in_squeeze = bb_width_val < self.bb_width_min_entry

            if in_squeeze:
                self._squeeze_count += 1
                if self._squeeze_count >= self.squeeze_min_bars:
                    self._squeeze_armed = True
                    self._squeeze_window_left = self.squeeze_breakout_window
            else:
                # squeeze 解除后进入有限窗口等待突破；窗口耗尽则重置
                if self._squeeze_armed and self._squeeze_window_left > 0:
                    self._squeeze_window_left -= 1
                else:
                    self._squeeze_armed = False
                    self._squeeze_count = 0
                    self._squeeze_window_left = 0

            expanding = (
                not np.isnan(bb_width_prev)
                and bb_width_prev > 0
                and (bb_width_val - bb_width_prev) / bb_width_prev >= self.bb_width_expansion_pct
            )

            if self._squeeze_armed and expanding and vol_surge and swing_high is not None and swing_low is not None:
                # squeeze→breakout 中 ER 常偏低；仅过滤极端噪声
                if (not np.isnan(er_val)) and er_val < self.er_min_entry_breakout:
                    return 0.0
                prev_close = float(closes.iloc[-2])
                breakout_dir = 0
                if current_price > swing_high and prev_close <= swing_high:
                    breakout_dir = 1
                elif current_price < swing_low and prev_close >= swing_low:
                    breakout_dir = -1

                if breakout_dir != 0:
                    # VWAP / 宏观趋势过滤
                    if self.use_vwap_filter and not np.isnan(vwap_val):
                        if breakout_dir == 1 and current_price < vwap_val:
                            breakout_dir = 0
                        elif breakout_dir == -1 and current_price > vwap_val:
                            breakout_dir = 0
                    if breakout_dir != 0 and self.use_macro_trend and not np.isnan(ema_macro_val):
                        macro_buf = 0.001
                        if breakout_dir == 1 and current_price < ema_macro_val * (1 - macro_buf):
                            breakout_dir = 0
                        elif breakout_dir == -1 and current_price > ema_macro_val * (1 + macro_buf):
                            breakout_dir = 0
                    if breakout_dir != 0 and self.long_only and breakout_dir == -1:
                        breakout_dir = 0

                if breakout_dir != 0:
                    # 触发后重置 squeeze 状态（避免重复开仓）
                    self._squeeze_armed = False
                    self._squeeze_count = 0
                    self._squeeze_window_left = 0
                    # DI 方向确认（breakout 也需要）
                    if self.use_di_filter and (not np.isnan(plus_di)) and (not np.isnan(minus_di)):
                        if breakout_dir == 1 and not (plus_di - minus_di >= self.di_min_diff):
                            return 0.0
                        if breakout_dir == -1 and not (minus_di - plus_di >= self.di_min_diff):
                            return 0.0

                    # 不再“第一次突破就进”，改为进入 pending 等待回踩确认
                    self._pending_breakout_dir = int(breakout_dir)
                    self._pending_breakout_level = float(swing_high if breakout_dir == 1 else swing_low)
                    self._pending_breakout_ttl = max(1, int(self.breakout_confirm_window))
                    self._pending_breakout_retested = False
                    return 0.0

        # ══════════════════════════════════════════════════════════
        # 趋势延续模式 gate：ADX + BBWidth（避免在压缩区用趋势系统）
        # ══════════════════════════════════════════════════════════
        if curr_side == 0:
            if adx < self.adx_no_trade:
                self._last_ema_fast = ema_fast_val
                self._last_ema_slow = ema_slow_val
                return 0.0
            if not np.isnan(bb_width_val) and bb_width_val < self.bb_width_trend_min:
                self._last_ema_fast = ema_fast_val
                self._last_ema_slow = ema_slow_val
                return 0.0
            # 趋势延续分支的 ER 过滤：减少震荡/假趋势入场
            if (not np.isnan(er_val)) and er_val < self.er_min_entry:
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
            # 趋势不明确 → HOLD
            self._last_ema_fast = ema_fast_val
            self._last_ema_slow = ema_slow_val
            if curr_side != 0:
                # 同步更新 _last_side，避免后续评分分支因不匹配而重置计数器
                if curr_side == self._last_side:
                    self._hold_bars += 1
                else:
                    self._hold_bars = 1
                    self._last_side = curr_side
            return 0.0

        direction = 1 if trend_long else -1

        # ── DI 方向确认：减少 EMA/ADX 滞后导致的反向入场 ─────────────
        if self.use_di_filter and (not np.isnan(plus_di)) and (not np.isnan(minus_di)) and curr_side == 0:
            if direction == 1 and not (plus_di - minus_di >= self.di_min_diff):
                self._last_ema_fast = ema_fast_val
                self._last_ema_slow = ema_slow_val
                return 0.0
            if direction == -1 and not (minus_di - plus_di >= self.di_min_diff):
                self._last_ema_fast = ema_fast_val
                self._last_ema_slow = ema_slow_val
                return 0.0

        # ── VWAP 方向偏置过滤：禁止逆 VWAP 方向入场 ───────────────
        if self.use_vwap_filter and not np.isnan(vwap_val) and curr_side == 0:
            if direction == 1 and current_price < vwap_val:
                # 做多信号但价格在 VWAP 下方 → 逆势多头，拒绝
                self._last_ema_fast = ema_fast_val
                self._last_ema_slow = ema_slow_val
                return 0.0
            if direction == -1 and current_price > vwap_val:
                # 做空信号但价格在 VWAP 上方 → 逆势空头，拒绝
                self._last_ema_fast = ema_fast_val
                self._last_ema_slow = ema_slow_val
                return 0.0

        # ── 宏观 EMA 趋势过滤：禁止逆宏观趋势入场 ─────────────────
        # EMA500（≈8.3小时）作为宏观方向锚定，防止在日内下跌中做多
        if self.use_macro_trend and not np.isnan(ema_macro_val) and curr_side == 0:
            macro_buf = 0.001  # 0.1% 容差，避免价格紧贴 EMA 时频繁屏蔽
            if direction == 1 and current_price < ema_macro_val * (1 - macro_buf):
                # 做多但宏观趋势向下（价格显著低于 EMA500）→ 拒绝
                self._last_ema_fast = ema_fast_val
                self._last_ema_slow = ema_slow_val
                return 0.0
            if direction == -1 and current_price > ema_macro_val * (1 + macro_buf):
                # 做空但宏观趋势向上（价格显著高于 EMA500）→ 拒绝
                self._last_ema_fast = ema_fast_val
                self._last_ema_slow = ema_slow_val
                return 0.0

        # ── long_only 模式：屏蔽空头方向信号 ─────────────────────
        if self.long_only and direction == -1:
            # 更新持仓计数器并 HOLD
            if curr_side != 0:
                if curr_side == self._last_side:
                    self._hold_bars += 1
                else:
                    self._hold_bars = 1
                    self._last_side = curr_side
            self._last_ema_fast = ema_fast_val
            self._last_ema_slow = ema_slow_val
            return 0.0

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
            # 置信度不足 → HOLD
            if curr_side != 0:
                dynamic_hold = self._dynamic_hold_bars(adx)
                if curr_side == self._last_side:
                    self._hold_bars += 1
                else:
                    self._hold_bars = 1
                    self._last_side = curr_side
            return 0.0

        signal = float(direction)

        # ── 持仓期限检查（防止过早反转） ─────────────────────
        if curr_side == 0:
            self._hold_bars = 0
            self._last_side = 0
            self._pyramid_count = 0
            self._last_add_bar = 0
        else:
            if curr_side == self._last_side:
                self._hold_bars += 1
            else:
                self._hold_bars = 1
                self._last_side = curr_side

        # 已有同向仓位 → 检查是否满足金字塔加仓条件
        if curr_side != 0 and int(np.sign(signal)) == curr_side:
            atr_col = f"atr_{self.atr_period}"
            current_atr = float(df[atr_col].iloc[-1]) if atr_col in df.columns else 0.0

            can_add = True
            # 条件 1: 加仓次数未超限
            if self._pyramid_count >= self.max_pyramid_adds:
                can_add = False
            # 条件 2: 评分够高（首次门槛 + 加仓额外门槛）
            if score < self.min_entry_conditions + self.pyramid_score_boost:
                can_add = False
            # 条件 3: 距离上次加仓 >= N 根 bar
            if (self._hold_bars - self._last_add_bar) < self.pyramid_min_interval:
                can_add = False
            # 条件 4: 价格已朝有利方向移动 >= pyramid_profit_atr × ATR
            if self._entry_price is not None and current_atr > 0:
                if curr_side == 1:
                    profit_move = current_price - self._entry_price
                else:
                    profit_move = self._entry_price - current_price
                if profit_move < self.pyramid_profit_atr * current_atr:
                    can_add = False

            if not can_add:
                return 0.0

            # 满足条件 → 记录加仓并返回信号
            self._pyramid_count += 1
            self._last_add_bar = self._hold_bars
            return signal

        # 如果信号与当前仓位方向相反，需要满足动态持仓周期才允许反转
        if curr_side != 0 and int(np.sign(signal)) != curr_side:
            dynamic_hold = self._dynamic_hold_bars(adx)
            if self._hold_bars < dynamic_hold:
                return 0.0  # 持仓周期未满，HOLD

            # 反向平仓触发过滤：趋势度不足时，反向信号往往来自噪声（容易“亏损次数多”）
            if (not np.isnan(er_val)) and er_val < self.er_min_reverse_close:
                return 0.0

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

        atr_col = f"atr_{self.atr_period}"
        atr = float(df[atr_col].iloc[-1]) if atr_col in df.columns else 0.0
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
        if self.use_roi_tpsl:
            return {"active": False, "should_update": False, "sl_price": None,
                    "best_price": None, "entry_price": self._entry_price}
        if current_pos == 0 or not self.use_trailing_stop or (atr <= 0 and not self.use_pct_sl_tp):
            return {"active": False, "should_update": False, "sl_price": None,
                    "best_price": None, "entry_price": self._entry_price}

        if self.use_pct_sl_tp:
            ref_price = self._entry_price if self._entry_price else price
            sl_distance = ref_price * self.sl_pct
        else:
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
          BUY  = 做多（反向持仓时自动平仓+开仓）
          SELL = 做空（反向持仓时自动平仓+开仓）
          HOLD = 无订单

        use_trailing_stop=True（默认）时:
          - 入场仅设止损（不设止盈）
          - 调用方根据 trailing_stop 输出每 bar 更新止损

        use_trailing_stop=False 时:
          - 入场同时设止盈和止损

        所有订单统一发送到 POST /api/order/tpsl。
        """
        cur_side = 1 if current_pos > 0 else (-1 if current_pos < 0 else 0)
        cur_amt = abs(current_pos)

        # ── HOLD: signal=0 → 不操作 ─────────────────────────
        if signal == 0:
            return {"signal": "HOLD", "order": None, "meta": {}}

        meta: Dict[str, Any] = {}

        # ── BUY / SELL ─────────────────────────────────────────
        order_side = "BUY" if signal == 1 else "SELL"
        open_qty = sizing["quantity"]

        # ── 反向信号处理：优先“只平不反 / 平后等待”，减少 flip ─────────
        if cur_side != 0 and cur_side != signal and self.flip_mode in ("close_only", "close_then_wait"):
            close_side = "SELL" if current_pos > 0 else "BUY"
            close_qty = round(cur_amt, self.quantity_precision)
            if close_qty <= 0:
                return {"signal": "HOLD", "order": None, "meta": {}}

            order: Dict[str, Any] = {
                "symbol": self.symbol,
                "side": close_side,
                "type": "MARKET",
                "quantity": close_qty,
                "position_side": "BOTH",
                "reduce_only": True,
            }
            meta: Dict[str, Any] = {
                "mode": "close_only",
                "flip_mode": self.flip_mode,
                "close_qty": close_qty,
                "close_side": close_side,
                "requested_signal": "BUY" if signal == 1 else "SELL",
            }

            if self.flip_mode == "close_then_wait":
                self._reverse_cooldown_remaining = max(0, int(self.reverse_cooldown_bars))
                meta["reverse_cooldown_bars"] = int(self.reverse_cooldown_bars)

            return {"signal": "CLOSE", "order": order, "meta": meta}

        # 默认 flip（旧逻辑）：反向持仓时直接平旧仓并开新仓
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
        lev_for_roi = int(sizing.get("leverage", 1) or 1)
        lev_for_roi = max(1, lev_for_roi)

        # 计算止损距离: 百分比模式 或 ATR 倍数模式
        if self.use_pct_sl_tp:
            sl_distance = price * self.sl_pct
        elif atr > 0:
            sl_distance = atr * self.atr_sl_multiplier

        # 结构止损（swing high/low）: 在 1m 噪音下比固定百分比更稳健
        # 但必须限制最大/最小风险，避免 swing 过近/过远导致不合理止损。
        if self.use_structure_sl and sl_distance > 0:
            buffer = (atr * self.structure_sl_buffer_atr) if atr and atr > 0 else (price * 0.001)
            struct_sl: Optional[float] = None
            if signal == 1 and self._last_swing_low is not None:
                struct_sl = float(self._last_swing_low) - buffer
                if struct_sl >= price:  # 无效
                    struct_sl = None
            if signal == -1 and self._last_swing_high is not None:
                struct_sl = float(self._last_swing_high) + buffer
                if struct_sl <= price:  # 无效
                    struct_sl = None

            if struct_sl is not None:
                struct_dist = abs(price - struct_sl)
                min_dist = price * self.structure_sl_min_pct
                max_dist = price * self.structure_sl_max_pct
                struct_dist = min(max(struct_dist, min_dist), max_dist)
                # 用 clamp 后的距离重建止损价位
                if signal == 1:
                    struct_sl = price - struct_dist
                else:
                    struct_sl = price + struct_dist

                sl_distance = struct_dist
                meta["sl_structure"] = {
                    "enabled": True,
                    "swing_high": self._last_swing_high,
                    "swing_low": self._last_swing_low,
                    "buffer": round(buffer, 2),
                }

        if sl_distance > 0:
            # ROI 模式：TP/SL 都用 ROI 百分比点（撮合端根据 entry_price/leverage 换算成触发价）
            if self.use_roi_tpsl:
                # 结构止损的等效 ROI（仅用于 meta 观测；是否用于真实止损由 roi_sl_use_structure 控制）
                sl_roi_struct_equiv = (sl_distance / price) * lev_for_roi * 100.0 if price > 0 else float(self.sl_roi_pct)
                sl_roi_struct_equiv = float(sl_roi_struct_equiv) if np.isfinite(sl_roi_struct_equiv) else float(self.sl_roi_pct)

                # 默认：止损 ROI 固定为 sl_roi_pct（不被结构止损放宽）
                sl_roi = float(self.sl_roi_pct)
                if self.roi_sl_use_structure:
                    sl_roi = float(sl_roi_struct_equiv)

                order["tp_sl_mode"] = "ROI"
                order["stop_loss"] = float(sl_roi)
                order["take_profit"] = float(self.tp_roi_pct)

                # 仅用于报告/调参：把 ROI 换回等效价格距离
                tp_distance = price * (float(self.tp_roi_pct) / 100.0) / lev_for_roi

                meta["sl_roi_pct"] = round(float(sl_roi), 4)
                meta["sl_roi_struct_equiv"] = round(float(sl_roi_struct_equiv), 4)
                meta["roi_sl_use_structure"] = bool(self.roi_sl_use_structure)
                meta["tp_roi_pct"] = round(float(self.tp_roi_pct), 4)
                meta["sl_distance"] = round(sl_distance, 2)
                meta["sl_pct_actual"] = round(sl_distance / price * 100, 3)
                meta["tp_distance_equiv"] = round(tp_distance, 2)
                meta["tp_pct_equiv"] = round(tp_distance / price * 100, 3) if price > 0 else 0.0
                if sl_distance > 0:
                    meta["raw_rr_equiv"] = round(tp_distance / sl_distance, 2)
            else:
                # PRICE 模式（原逻辑）
                if signal == 1:  # 做多
                    sl_price = round(price - sl_distance, 2)
                else:            # 做空
                    sl_price = round(price + sl_distance, 2)

                order["tp_sl_mode"] = "PRICE"
                order["stop_loss"] = sl_price

                meta["sl_price"] = sl_price
                meta["sl_distance"] = round(sl_distance, 2)
                meta["sl_pct_actual"] = round(sl_distance / price * 100, 3)

                # 止盈: 仅在不使用追踪止损时设置
                if not self.use_trailing_stop:
                    if self.use_pct_sl_tp:
                        tp_distance = price * self.tp_pct
                    else:
                        tp_distance = atr * self.atr_tp_multiplier

                    if signal == 1:
                        tp_price = round(price + tp_distance, 2)
                    else:
                        tp_price = round(price - tp_distance, 2)

                    order["take_profit"] = tp_price
                    meta["tp_price"] = tp_price
                    meta["tp_distance"] = round(tp_distance, 2)
                    meta["tp_pct_actual"] = round(tp_distance / price * 100, 3)
                    meta["raw_rr"] = round(tp_distance / sl_distance, 2)

        # 记录入场价（用于追踪止损和盈亏自动推断）
        self._entry_price = price
        self._best_price = price

        # 手续费信息（仅 meta，不影响下单）
        fee_info = self._compute_fee_info(price, open_qty, sl_distance, tp_distance)
        meta["fee"] = fee_info
        meta["fee_analysis"] = fee_info
        meta["sizing"] = sizing

        # 数量明细
        meta["entry_price"] = price
        meta["open_qty"] = open_qty
        if self.use_roi_tpsl:
            meta["mode"] = "roi_tpsl"
        else:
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
        **kwargs: Any,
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
            signal         : str — "BUY" / "SELL" / "HOLD"
            order          : dict | None — POST /api/order/tpsl 的完整参数
            leverage       : int — 建议杠杆倍数
            sizing         : dict — 仓位管理详情（含 actual_risk_pct 实际风险百分比）
            atr            : float — 当前 ATR 值
            meta           : dict — 日志信息（止盈止损价、手续费、数量明细）
            risk           : dict — 冷却剩余、连续亏损次数、暂停已等待 bar 数
            trailing_stop  : dict — 追踪止损状态（是否激活、是否需更新、止损价、最佳价）
        """
        # 0. 通过 factor_manager 计算因子
        await factor_manager("ema", df)       # ema_20, ema_50
        await factor_manager("rsi", df)       # rsi_14
        await factor_manager("atr", df)       # atr_14
        await factor_manager("adx", df)       # adx_14
        await factor_manager("bb_width", df, periods=[self.bb_width_period])  # bb_width_{period}
        await factor_manager("vwap", df, periods=[self.vwap_period])          # vwap_{period}
        # NOTE: factor type name is "er" (see src/factor/factors/er.py)
        await factor_manager("er", df, periods=[self.er_period])  # er_{period}

        # 确保所有需要的 EMA 周期都存在（处理非默认周期，如 ema_100）
        for period in [self.ema_trend_period, self.ema_fast, self.ema_slow, self.ema_macro_period]:
            col = f"ema_{period}"
            if col not in df.columns:
                df[col] = df["close"].ewm(span=period, adjust=False).mean()

        price = float(df["close"].iloc[-1])

        # 1. 更新风控状态（自动根据入场价推断盈亏）
        self._update_risk_state(current_pos, price)

        # 2. 生成信号（包含风控检查、评分、持仓期限逻辑）
        signal = self._generate_signal(df, current_pos)
        sig_int = int(np.sign(signal)) if signal != 0 else 0

        # 3. 计算仓位大小和杠杆
        sizing = self._calculate_sizing(df, equity)

        # 4. 获取 ATR（已由 factor_manager 预计算）
        atr_col = f"atr_{self.atr_period}"
        current_atr = float(df[atr_col].iloc[-1]) if atr_col in df.columns and not np.isnan(df[atr_col].iloc[-1]) else 0.0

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
