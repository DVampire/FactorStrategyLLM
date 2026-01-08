"""
Strategy Code Evaluator Component for Langflow

This component takes strategy code (from Strategy Mining Agent or other sources)
and runs a backtest to evaluate its performance metrics.
"""

import os
import sys
from pathlib import Path

# Get project root from environment variable or fallback to relative path
ROOT_PATH = os.environ.get(
    "FACTOR_STRATEGY_LLM_ROOT",
    str(Path(__file__).resolve().parents[1])
)

# Add the project root to path BEFORE any other imports
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

# Now import the rest
import asyncio
from typing import Optional, Dict, Any

from langflow.custom import Component
from langflow.io import (
    HandleInput,
    StrInput,
    DropdownInput,
    IntInput,
    FloatInput,
    Output,
)
from langflow.schema import Data
from langflow.schema.message import Message


class StrategyCodeEvaluatorComponent(Component):
    """
    Strategy Code Evaluator Component

    Takes strategy code as input and runs a backtest to evaluate performance.
    Use this to evaluate the final code output from Strategy Mining Agent
    or any other strategy code source.

    Outputs detailed metrics: Return, Sharpe Ratio, Max Drawdown, etc.
    """

    display_name = "Strategy Code Evaluator"
    description = "Evaluate strategy code by running backtest and calculating metrics"
    icon = "check-circle"
    name = "StrategyCodeEvaluator"

    inputs = [
        HandleInput(
            name="strategy_code",
            display_name="Strategy Code",
            info="Strategy code to evaluate (from Strategy Mining Agent or other source)",
            input_types=["Data"],
            required=True,
        ),
        StrInput(
            name="config_path",
            display_name="Config Path",
            info="Path to the configuration file",
            value="configs/strategy_mining_agent.py",
            advanced=False,
        ),
        StrInput(
            name="symbol",
            display_name="Symbol",
            info="Trading symbol (e.g., BTCUSDT)",
            value="BTCUSDT",
            advanced=False,
        ),
        StrInput(
            name="start_timestamp",
            display_name="Start Date",
            info="Backtest start date (YYYY-MM-DD)",
            value="2025-06-01",
            advanced=True,
        ),
        StrInput(
            name="end_timestamp",
            display_name="End Date",
            info="Backtest end date (YYYY-MM-DD)",
            value="2026-01-01",
            advanced=True,
        ),
        DropdownInput(
            name="level",
            display_name="Time Level",
            info="Data granularity level",
            options=["1min", "5min", "15min", "1hour", "4hour", "1day"],
            value="1day",
            advanced=True,
        ),
        IntInput(
            name="history_timestamps",
            display_name="History Timestamps",
            info="Number of historical timestamps",
            value=16,
            advanced=True,
        ),
        FloatInput(
            name="initial_amount",
            display_name="Initial Amount",
            info="Initial capital for backtesting",
            value=1000.0,
            advanced=True,
        ),
        FloatInput(
            name="transaction_cost_pct",
            display_name="Transaction Cost (%)",
            info="Transaction cost percentage (0.001 = 0.1%)",
            value=0.001,
            advanced=True,
        ),
    ]

    outputs = [
        Output(display_name="Evaluation Result", name="result", method="evaluate"),
        Output(display_name="Metrics Summary", name="metrics_summary", method="get_metrics_summary"),
        Output(display_name="Detailed Report", name="report", method="get_report"),
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._result: Optional[Any] = None
        self._initialized = False

    async def _run_evaluation(self):
        """Run the strategy backtest evaluation."""
        from argparse import Namespace
        from dotenv import load_dotenv
        load_dotenv(verbose=True)

        from src.config import config
        from src.logger import logger
        from src.model import model_manager
        from src.factor import factor_manager
        from src.strategy import strategy_manager
        from src.tool import tool_manager
        from src.version import version_manager
        from src.registry import DATASET, ENVIRONMENT, METRIC, BACKTEST

        # Get strategy code data
        strategy_data = self.strategy_code.data if hasattr(self.strategy_code, 'data') else self.strategy_code
        code = strategy_data.get("code", "")

        if not code:
            raise ValueError("No strategy code provided for evaluation")

        # Build config path
        config_path = os.path.join(ROOT_PATH, self.config_path)

        # Initialize config only if not already initialized
        if not hasattr(config, '_initialized') or not config._initialized:
            args = Namespace(config=config_path, cfg_options=None)
            config.initialize(config_path=args.config, args=args)
            logger.initialize(config=config)

            # Initialize managers only if config was just initialized
            await model_manager.initialize()
            await factor_manager.initialize(factor_names=config.factors)
            await strategy_manager.initialize(strategy_names=None)
            await tool_manager.initialize(tool_names=config.tools)
            await version_manager.initialize()

        # Build dataset
        dataset_config = config.dataset.copy()
        dataset = DATASET.build(dataset_config)

        # Build environment
        environment_config = config.environment.copy()
        environment_config["dataset"] = dataset
        environment = ENVIRONMENT.build(environment_config)

        # Build metrics (with level and symbol_info)
        metrics = {}
        for metric_name, metric_config in config.metric.items():
            metric_config_copy = metric_config.copy()
            metric_config_copy.update({
                "level": environment.level,
                "symbol_info": environment.symbol_info,
            })
            metrics[metric_name] = METRIC.build(metric_config_copy)

        # Build backtest
        backtest_config = config.backtest.copy()
        backtest_config.update(dict(environment=environment, metric_functions=metrics))
        backtest = BACKTEST.build(backtest_config)

        # Run backtest
        logger.info(f"| Evaluating strategy code...")
        self._result = await backtest.run(code=code)
        logger.info(f"| Strategy evaluation completed")

    def _ensure_result(self):
        """Ensure evaluation has been run."""
        if self._result is None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(self._run_evaluation())
            finally:
                loop.close()

    def evaluate(self) -> Data:
        """Return evaluation result data."""
        self._ensure_result()

        # Get input strategy name if available
        strategy_data = self.strategy_code.data if hasattr(self.strategy_code, 'data') else self.strategy_code
        input_strategy_name = strategy_data.get("strategy_name", None)

        return Data(data={
            "strategy_name": self._result.strategy_name,
            "input_strategy_name": input_strategy_name,
            "strategy_description": self._result.strategy_description,
            "initial_value": self._result.initial_value,
            "final_value": self._result.final_value,
            "total_return": self._result.total_return,
            "total_profit_pct": self._result.total_profit_pct,
            "total_trades": self._result.total_trades,
            "buy_trades": self._result.buy_trades,
            "sell_trades": self._result.sell_trades,
            "hold_trades": self._result.hold_trades,
            "metrics": self._result.metrics,
        })

    def get_metrics_summary(self) -> Data:
        """Return a summary of key metrics."""
        self._ensure_result()

        summary = {
            "strategy_name": self._result.strategy_name,
            "total_return": self._result.total_return,
            "total_profit_pct": self._result.total_profit_pct,
            "total_trades": self._result.total_trades,
            "initial_value": self._result.initial_value,
            "final_value": self._result.final_value,
        }

        # Add key performance metrics
        for metric_name, value in self._result.metrics.items():
            if value is not None:
                summary[metric_name.lower()] = value

        return Data(data=summary)

    def get_report(self) -> Message:
        """Return a detailed evaluation report."""
        self._ensure_result()

        # Get input strategy name if available
        strategy_data = self.strategy_code.data if hasattr(self.strategy_code, 'data') else self.strategy_code
        input_strategy_name = strategy_data.get("strategy_name", "N/A")

        profit_pct = self._result.total_profit_pct

        lines = [
            "## Strategy Evaluation Report",
            "",
            "### Strategy Information",
            f"**Input Strategy Name:** {input_strategy_name}",
            f"**Registered Strategy Name:** {self._result.strategy_name}",
            f"**Description:** {self._result.strategy_description}",
            "",
            "### Portfolio Performance",
            f"**Initial Value:** ${self._result.initial_value:,.2f}",
            f"**Final Value:** ${self._result.final_value:,.2f}",
            f"**Total Return:** {self._result.total_return:.4f}",
            f"**Total Profit:** {profit_pct:+.2f}%",
            "",
            "### Trading Statistics",
            f"**Total Trades:** {self._result.total_trades}",
            f"**Buy Trades:** {self._result.buy_trades}",
            f"**Sell Trades:** {self._result.sell_trades}",
            f"**Hold Actions:** {self._result.hold_trades}",
            "",
            "### Performance Metrics",
        ]

        for metric_name, value in self._result.metrics.items():
            if value is not None:
                lines.append(f"  - **{metric_name}:** {value:.4f}")

        # Add quality assessment
        lines.extend([
            "",
            "### Quality Assessment",
        ])

        # Assess return
        return_quality = "Excellent" if profit_pct > 20 else "Good" if profit_pct > 10 else "Moderate" if profit_pct > 0 else "Poor"
        lines.append(f"**Return Quality:** {return_quality} ({profit_pct:+.2f}%)")

        # Assess Sharpe Ratio if available
        sr = self._result.metrics.get("sr") or self._result.metrics.get("SR")
        if sr is not None:
            sr_quality = "Excellent" if sr > 1.5 else "Good" if sr > 1.0 else "Moderate" if sr > 0.5 else "Poor"
            lines.append(f"**Risk-Adjusted Return:** {sr_quality} (SR: {sr:.4f})")

        # Assess Max Drawdown if available
        mdd = self._result.metrics.get("mdd") or self._result.metrics.get("MDD")
        if mdd is not None:
            mdd_quality = "Excellent" if abs(mdd) < 0.1 else "Good" if abs(mdd) < 0.2 else "Moderate" if abs(mdd) < 0.3 else "High Risk"
            lines.append(f"**Drawdown Risk:** {mdd_quality} (MDD: {mdd:.2%})")

        # Overall assessment
        lines.extend([
            "",
            "### Overall Verdict",
        ])

        # Simple scoring
        score = 0
        if profit_pct > 0:
            score += 1
        if profit_pct > 10:
            score += 1
        if sr is not None and sr > 0.5:
            score += 1
        if sr is not None and sr > 1.0:
            score += 1
        if mdd is not None and abs(mdd) < 0.2:
            score += 1

        if score >= 4:
            verdict = "**STRONG** - Strategy shows excellent performance characteristics"
        elif score >= 3:
            verdict = "**GOOD** - Strategy shows promising results"
        elif score >= 2:
            verdict = "**MODERATE** - Strategy needs improvement"
        else:
            verdict = "**WEAK** - Strategy requires significant optimization"

        lines.append(verdict)

        return Message(text="\n".join(lines))
