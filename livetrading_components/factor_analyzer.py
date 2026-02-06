"""
Factor Analyzer Component for Langflow

This component analyzes backtest results and suggests improvements.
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
from typing import Optional, Any

from langflow.custom import Component
from langflow.io import (
    HandleInput,
    Output,
)
from langflow.schema import Data
from langflow.schema.message import Message


class FactorAnalyzerComponent(Component):
    """
    Factor Analyzer Component

    Analyzes backtest results using LLM and provides improvement suggestions.
    """

    display_name = "Factor Analyzer"
    description = "Analyze factor performance and suggest improvements"
    icon = "search"
    name = "FactorAnalyzer"

    inputs = [
        HandleInput(
            name="config",
            display_name="Config",
            info="Configuration from Config Loader",
            input_types=["Data"],
            required=True,
        ),
        HandleInput(
            name="backtest_result",
            display_name="Backtest Result",
            info="Result from Factor Backtester",
            input_types=["Data"],
            required=True,
        ),
    ]

    outputs = [
        Output(display_name="Analysis", name="analysis", method="analyze"),
        Output(display_name="Analysis Report", name="report", method="get_report"),
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._analysis: Optional[Any] = None

    async def _analyze(self):
        """Analyze backtest results."""
        from argparse import Namespace
        from dotenv import load_dotenv
        load_dotenv(verbose=True)

        from src.config import config
        from src.logger import logger
        from src.model import model_manager
        from src.backtest.factor_backtest import FactorBacktestResult
        from src.agent.factor_mining_agent import FactorMiningAgent
        from src.registry import DATASET, ENVIRONMENT, METRIC, BACKTEST
        import pandas as pd

        config_data = self.config.data if hasattr(self.config, 'data') else self.config
        result_data = self.backtest_result.data if hasattr(self.backtest_result, 'data') else self.backtest_result

        # Initialize config
        args = Namespace(config=config_data.get("config_path"), cfg_options=None)
        config.initialize(config_path=args.config, args=args)
        logger.initialize(config=config)

        await model_manager.initialize()

        # Reconstruct FactorBacktestResult
        result = FactorBacktestResult(
            factor_name=result_data.get("factor_name", "unknown"),
            factor_description=result_data.get("factor_description", ""),
            factor_values=pd.DataFrame(),  # Empty placeholder
            metrics=result_data.get("metrics", {}),
            num_samples=result_data.get("num_samples", 0),
            num_nan=result_data.get("num_nan", 0),
        )

        # Create agent for analysis
        dataset = DATASET.build(config.dataset)
        config.environment["dataset"] = dataset
        environment = ENVIRONMENT.build(config.environment)
        metrics = {name: METRIC.build(cfg) for name, cfg in config.metric.items()}

        backtest_config = config.backtest.copy()
        backtest_config.update(dict(environment=environment, metric_functions=metrics))
        backtest = BACKTEST.build(backtest_config)

        agent = FactorMiningAgent(
            backtest=backtest,
            model_name=config_data.get("model_name", "openrouter/gemini-3-flash-preview"),
            max_iterations=1,
        )

        self._analysis = await agent.analyze_backtest_results(result, iteration=1)

    def _ensure_analyzed(self):
        """Ensure analysis has been done."""
        if self._analysis is None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(self._analyze())
            finally:
                loop.close()

    def analyze(self) -> Data:
        """Return analysis data."""
        self._ensure_analyzed()
        return Data(data={
            "defects": self._analysis.defects,
            "improvements": [
                {"priority": imp.priority, "description": imp.description}
                for imp in self._analysis.improvements
            ],
            "analysis": self._analysis.analysis,
        })

    def get_report(self) -> Message:
        """Return analysis as formatted report."""
        self._ensure_analyzed()

        lines = [
            "## Factor Analysis Report",
            "",
            "### Identified Defects",
        ]

        for defect in self._analysis.defects:
            lines.append(f"- {defect}")

        lines.extend(["", "### Improvement Suggestions"])

        for imp in sorted(self._analysis.improvements, key=lambda x: x.priority):
            lines.append(f"**[Priority {imp.priority}]** {imp.description}")

        lines.extend(["", "### Overall Analysis", "", self._analysis.analysis])

        return Message(text="\n".join(lines))
