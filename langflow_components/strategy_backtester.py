"""
Strategy Backtester Component for Langflow

This component runs backtests on strategy code and calculates performance metrics.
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
    Output,
)
from langflow.schema import Data
from langflow.schema.message import Message


class StrategyBacktesterComponent(Component):
    """
    Strategy Backtester Component

    Runs backtest on strategy code and calculates performance metrics
    (Return, Sharpe Ratio, Max Drawdown, etc.).
    """

    display_name = "Strategy Backtester"
    description = "Run backtest on trading strategy code"
    icon = "bar-chart-2"
    name = "StrategyBacktester"

    inputs = [
        HandleInput(
            name="config",
            display_name="Config",
            info="Configuration from Config Loader",
            input_types=["Data"],
            required=True,
        ),
        HandleInput(
            name="strategy_code",
            display_name="Strategy Code",
            info="Strategy code to backtest",
            input_types=["Data"],
            required=True,
        ),
    ]

    outputs = [
        Output(display_name="Backtest Result", name="result", method="run_backtest"),
        Output(display_name="Metrics Summary", name="metrics", method="get_metrics"),
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._result: Optional[Any] = None

    async def _run_backtest(self):
        """Run the backtest."""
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

        config_data = self.config.data if hasattr(self.config, 'data') else self.config
        strategy_data = self.strategy_code.data if hasattr(self.strategy_code, 'data') else self.strategy_code

        # Initialize config
        args = Namespace(config=config_data.get("config_path"), cfg_options=None)
        config.initialize(config_path=args.config, args=args)
        logger.initialize(config=config)

        # Initialize managers
        await model_manager.initialize()
        await factor_manager.initialize(factor_names=config.factors)
        await strategy_manager.initialize(strategy_names=None)
        await tool_manager.initialize(tool_names=config.tools)
        await version_manager.initialize()

        # Build components
        dataset = DATASET.build(config.dataset)
        config.environment["dataset"] = dataset
        environment = ENVIRONMENT.build(config.environment)

        metrics = {}
        for metric_name, metric_config in config.metric.items():
            metric_config_copy = metric_config.copy()
            metric_config_copy.update({
                "level": environment.level,
                "symbol_info": environment.symbol_info,
            })
            metrics[metric_name] = METRIC.build(metric_config_copy)

        backtest_config = config.backtest.copy()
        backtest_config.update(dict(environment=environment, metric_functions=metrics))
        backtest = BACKTEST.build(backtest_config)

        # Get strategy code
        code = strategy_data.get("code", "")

        # Run backtest
        self._result = await backtest.run(code=code)

    def _ensure_result(self):
        """Ensure backtest has been run."""
        if self._result is None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(self._run_backtest())
            finally:
                loop.close()

    def run_backtest(self) -> Data:
        """Return backtest result."""
        self._ensure_result()
        return Data(data={
            "strategy_name": self._result.strategy_name,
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

    def get_metrics(self) -> Message:
        """Return metrics as formatted message."""
        self._ensure_result()

        lines = [
            "## Strategy Backtest Metrics",
            "",
            f"**Strategy:** {self._result.strategy_name}",
            f"**Description:** {self._result.strategy_description}",
            "",
            "### Performance",
            f"**Initial Value:** ${self._result.initial_value:,.2f}",
            f"**Final Value:** ${self._result.final_value:,.2f}",
            f"**Total Return:** {self._result.total_return:.4f}",
            f"**Total Profit:** {self._result.total_profit_pct:.2f}%",
            "",
            "### Trading Statistics",
            f"**Total Trades:** {self._result.total_trades}",
            f"**Buy Trades:** {self._result.buy_trades}",
            f"**Sell Trades:** {self._result.sell_trades}",
            f"**Hold Trades:** {self._result.hold_trades}",
            "",
            "### Performance Metrics",
        ]

        for metric_name, value in self._result.metrics.items():
            if value is not None:
                lines.append(f"- {metric_name}: {value:.4f}")

        return Message(text="\n".join(lines))
