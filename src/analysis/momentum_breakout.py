"""
Factor analysis for the Momentum Breakout strategy.

Sections:
  1. 概览（占位）            — basic price chart + overview text
  2. 波动率与可交易性        — inherited from FactorAnalysis base
  3. 因子统计附录            — inherited from FactorAnalysis base

Full implementation will cover:
  - BB / BBWidth distribution & compression detection
  - TTM Squeeze statistics
  - ROC momentum analysis
  - ADX + DI direction agreement
  - Entry gate pass-rate simulation
  - False breakout detection (BB breakout that reverts quickly)
  - Volume profile during breakouts
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd

from src.analysis.types import (
    COLORS,
    FactorAnalysis,
    llm_analyze, md_table, save_chart, style_ax,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


class MomentumBreakoutAnalysis(FactorAnalysis):
    """Factor analysis report for the Momentum Breakout strategy."""

    strategy_name = "momentum_breakout"

    # ── Abstract method implementations ─────────────────────────────────

    def get_cfg(self) -> Dict[str, Any]:
        from src.strategy.futures.momentum_breakout import MomentumBreakoutStrategy
        s = MomentumBreakoutStrategy()
        return {k: getattr(s, k) for k in s.model_fields}

    def get_factor_calls(self) -> List[Tuple[str, dict]]:
        c = self.c
        return [
            ("bb",          {}),
            ("ttm_squeeze", {"periods": [c["squeeze_period"]]}),
            ("bb_width",    {"periods": [c["bb_width_period"]]}),
            ("roc",         {"windows": [c["roc_window"]]}),
            ("atr",         {}),
            ("adx",         {}),
            ("ema",         {"periods": [c["ema_trend_period"], c["ema_fast_period"]]}),
            ("rsi",         {}),
            ("chop",        {"periods": [c["chop_period"]]}),
            ("supertrend",  {"periods": [c["supertrend_period"]],
                             "multipliers": [c["supertrend_mult"]]}),
        ]

    def get_factor_names(self) -> List[str]:
        return ["bb", "ttm_squeeze", "bb_width", "roc", "atr", "adx", "ema", "rsi", "chop", "supertrend"]

    def get_appendix_factor_info(self) -> List[Tuple[str, str, List[Tuple[float, str]]]]:
        c = self.c
        return [
            (f"adx_{c['adx_period']}", "ADX", [(c["adx_threshold"], "thr")]),
            (f"atr_{c['atr_period']}", "ATR", [(c["atr_min_usdt"], "min")]),
            (f"rsi_{c['rsi_period']}", "RSI", []),
            (f"chop_{c['chop_period']}", "CHOP", []),
        ]

    def get_atr_info(self) -> Tuple[str, float, float]:
        c = self.c
        return (f"atr_{c['atr_period']}", c["atr_min_usdt"], c.get("fee_rate", 0.0004))

    def get_sections(self) -> list:
        kw = dict(model_name=self.model_name, use_llm=self.use_llm)
        return [
            self.sec_overview(**kw),
            self.sec_volatility(),        # inherited from FactorAnalysis
            self.sec_factor_appendix(),   # inherited from FactorAnalysis
        ]

    # ── Strategy-specific sections ───────────────────────────────────────

    async def sec_overview(self, model_name: str = "", use_llm: bool = True) -> dict:
        """Basic price overview (placeholder for future full implementation)."""
        df, d = self.df, self.report_dir
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        price = df["close"].astype(float)

        fig, ax = plt.subplots(figsize=(16, 4), facecolor=COLORS["bg"])
        style_ax(ax)
        ax.plot(ts, price, linewidth=0.8, color=COLORS["price"])
        ax.set_title("Momentum Breakout — 价格概览",
                     color=COLORS["text"], fontsize=11, fontweight="bold")
        ax.set_ylabel("价格", fontsize=9)
        fig.autofmt_xdate(rotation=0)
        chart_path = save_chart(fig, d, "price_overview")

        body = (
            "完整的动量突破因子分析尚未实现。\n\n"
            "计划分析章节：BB/BBWidth 分布、TTM Squeeze 统计、"
            "ROC 动量分析、ADX+DI 方向一致性、入场门控模拟、"
            "假突破检测、成交量分布。\n\n"
            "![Price Overview](price_overview.png)"
        )
        if use_llm and model_name:
            price_change = (price.iloc[-1] / price.iloc[0] - 1) * 100 if len(price) > 1 else 0
            prompt = (
                f"以下是动量突破策略的价格概览：\n"
                f"K线数量：{len(df)}, 价格变化：{price_change:.2f}%\n"
                f"价格范围：{price.min():.2f} ~ {price.max():.2f}\n\n"
                "请简要分析该时段的市场走势特征，以及对动量突破策略的适用性。"
            )
            analysis = await llm_analyze(model_name, prompt, image_paths=[chart_path])
            body += f"\n\n### 分析\n\n{analysis}"
        return {"title": "概览（占位）", "body": body}
