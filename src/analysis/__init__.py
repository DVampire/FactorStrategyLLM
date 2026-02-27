"""
Factor analysis module — per-strategy statistical reports.

Registry maps strategy name → async analysis entry-point coroutine factory.
Each factory is ``lambda args: XxxAnalysis(args).run()`` so that the caller
only needs to await the returned coroutine with an ``argparse.Namespace``.
"""

from __future__ import annotations

from typing import Any, Callable, Coroutine, Dict

# Each value is an async function(args) -> str (report directory path)
AnalysisFunc = Callable[..., Coroutine[Any, Any, str]]

ANALYSIS_REGISTRY: Dict[str, tuple[str, AnalysisFunc]] = {}


def _lazy_load(strategy_name: str) -> AnalysisFunc:
    if strategy_name == "adaptive_trend_fusion":
        from src.analysis.adaptive_trend_fusion import AdaptiveTrendFusionAnalysis
        return lambda args: AdaptiveTrendFusionAnalysis(args).run()
    if strategy_name == "momentum_breakout":
        from src.analysis.momentum_breakout import MomentumBreakoutAnalysis
        return lambda args: MomentumBreakoutAnalysis(args).run()
    raise ValueError(f"No analysis module for strategy '{strategy_name}'")


ANALYSIS_STRATEGIES: Dict[str, str] = {
    "adaptive_trend_fusion": "自适应趋势融合：因子阈值 / Regime / 假趋势 / 入场评分分析",
    "momentum_breakout":     "动量突破：BB突破 / 压缩 / 趋势一致性分析",
}


def get_analysis_func(strategy_name: str) -> AnalysisFunc:
    return _lazy_load(strategy_name)
