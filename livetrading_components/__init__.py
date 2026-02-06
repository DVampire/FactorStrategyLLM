"""
FactorStrategyLLM Custom Components for Langflow

This package contains custom Langflow components for the FactorStrategyLLM backend.

## Factor Mining Components:
- FactorMiningAgentComponent: All-in-one factor mining agent
- ConfigLoaderComponent: Configuration loader for workflow
- FactorGeneratorComponent: Generate factor code using LLM
- FactorBacktesterComponent: Run backtests on factor code
- FactorAnalyzerComponent: Analyze backtest results
- FactorOptimizerComponent: Optimize factor code based on analysis
- FactorCodeEvaluatorComponent: Evaluate factor code with detailed metrics

## Strategy Mining Components:
- StrategyMiningAgentComponent: All-in-one strategy mining agent
- StrategyGeneratorComponent: Generate strategy code using LLM
- StrategyBacktesterComponent: Run backtests on strategy code
- StrategyAnalyzerComponent: Analyze strategy performance
- StrategyOptimizerComponent: Optimize strategy code based on analysis
- StrategyCodeEvaluatorComponent: Evaluate strategy code with detailed metrics

## Live Trading Components:
- LiveDashboardComponent: Real-time trading dashboard with K-line charts, account & position info
- WebViewerComponent: Embedded browser viewer that renders any URL as an inline iframe

Note: Components are loaded individually by Langflow, so we don't import them here
to avoid path issues. Each component handles its own path setup.
"""

# Don't import components here - Langflow loads them directly from files
# This avoids circular import and path issues

__all__ = [
    # Factor Mining Components
    "FactorMiningAgentComponent",
    "ConfigLoaderComponent",
    "FactorGeneratorComponent",
    "FactorBacktesterComponent",
    "FactorAnalyzerComponent",
    "FactorOptimizerComponent",
    "FactorCodeEvaluatorComponent",
    # Strategy Mining Components
    "StrategyMiningAgentComponent",
    "StrategyGeneratorComponent",
    "StrategyBacktesterComponent",
    "StrategyAnalyzerComponent",
    "StrategyOptimizerComponent",
    "StrategyCodeEvaluatorComponent",
    # Live Trading Components
    "LiveDashboardComponent",
    "WebViewerComponent",
]
