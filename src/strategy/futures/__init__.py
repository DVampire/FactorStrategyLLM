"""
Futures trading strategies for Binance USDT-M perpetual contracts.

These strategies integrate directly with the Binance Futures API to
execute real trades, unlike the backtesting strategies in single_trading/.
"""

from src.strategy.futures.adaptive_trend_fusion import AdaptiveTrendFusionStrategy

__all__ = ["AdaptiveTrendFusionStrategy"]
