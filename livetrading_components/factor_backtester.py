"""
Factor Backtester Component for Langflow

This component runs backtests on factor code and calculates performance metrics.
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


class FactorBacktesterComponent(Component):
    """
    Factor Backtester Component

    Runs backtest on factor code and calculates IC, RankIC, RankICIR metrics.
    """

    display_name = "Factor Backtester"
    description = "Run backtest on factor code"
    icon = "bar-chart-2"
    name = "FactorBacktester"

    inputs = [
        HandleInput(
            name="config",
            display_name="Config",
            info="Configuration from Config Loader",
            input_types=["Data"],
            required=True,
        ),
        HandleInput(
            name="factor_code",
            display_name="Factor Code",
            info="Factor code to backtest",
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
        from src.tool import tool_manager
        from src.version import version_manager
        from src.registry import DATASET, ENVIRONMENT, METRIC, BACKTEST

        config_data = self.config.data if hasattr(self.config, 'data') else self.config
        factor_data = self.factor_code.data if hasattr(self.factor_code, 'data') else self.factor_code

        # Initialize config
        args = Namespace(config=config_data.get("config_path"), cfg_options=None)
        config.initialize(config_path=args.config, args=args)
        logger.initialize(config=config)

        # Initialize managers
        await model_manager.initialize()
        await factor_manager.initialize(factor_names=config.factors)
        await tool_manager.initialize(tool_names=config.tools)
        await version_manager.initialize()

        # Build components
        dataset = DATASET.build(config.dataset)
        config.environment["dataset"] = dataset
        environment = ENVIRONMENT.build(config.environment)
        metrics = {name: METRIC.build(cfg) for name, cfg in config.metric.items()}

        backtest_config = config.backtest.copy()
        backtest_config.update(dict(environment=environment, metric_functions=metrics))
        backtest = BACKTEST.build(backtest_config)

        # Get factor code
        code = factor_data.get("code", "")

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
            "factor_name": self._result.factor_name,
            "factor_description": self._result.factor_description,
            "num_samples": self._result.num_samples,
            "num_nan": self._result.num_nan,
            "metrics": self._result.metrics,
        })

    def get_metrics(self) -> Message:
        """Return metrics as formatted message."""
        self._ensure_result()

        lines = [
            "## Backtest Metrics",
            "",
            f"**Factor:** {self._result.factor_name}",
            f"**Samples:** {self._result.num_samples}",
            f"**NaN:** {self._result.num_nan}",
            "",
        ]

        for ret_col, period_metrics in self._result.metrics.items():
            lines.append(f"### {ret_col}")
            for metric_name, value in period_metrics.items():
                lines.append(f"- {metric_name}: {value:.4f}")
            lines.append("")

        return Message(text="\n".join(lines))
