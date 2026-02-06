"""
Factor Code Evaluator Component for Langflow

This component takes factor code (from Factor Mining Agent or other sources)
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


class FactorCodeEvaluatorComponent(Component):
    """
    Factor Code Evaluator Component

    Takes factor code as input and runs a backtest to evaluate performance.
    Use this to evaluate the final code output from Factor Mining Agent
    or any other factor code source.

    Outputs detailed metrics: IC, RankIC, RankICIR for multiple return periods.
    """

    display_name = "Factor Code Evaluator"
    description = "Evaluate factor code by running backtest and calculating metrics"
    icon = "check-circle"
    name = "FactorCodeEvaluator"

    inputs = [
        HandleInput(
            name="factor_code",
            display_name="Factor Code",
            info="Factor code to evaluate (from Factor Mining Agent or other source)",
            input_types=["Data"],
            required=True,
        ),
        StrInput(
            name="config_path",
            display_name="Config Path",
            info="Path to the configuration file",
            value="configs/factor_mining_agent.py",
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
        """Run the factor backtest evaluation."""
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

        # Get factor code data
        factor_data = self.factor_code.data if hasattr(self.factor_code, 'data') else self.factor_code
        code = factor_data.get("code", "")

        if not code:
            raise ValueError("No factor code provided for evaluation")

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
            await tool_manager.initialize(tool_names=config.tools)
            await version_manager.initialize()

        # Build dataset
        dataset_config = config.dataset.copy()
        dataset = DATASET.build(dataset_config)

        # Build environment
        environment_config = config.environment.copy()
        environment_config["dataset"] = dataset
        environment = ENVIRONMENT.build(environment_config)

        # Build metrics
        metrics = {}
        for metric_name, metric_config in config.metric.items():
            metric_config_copy = metric_config.copy()
            metrics[metric_name] = METRIC.build(metric_config_copy)

        # Build backtest
        backtest_config = config.backtest.copy()
        backtest_config.update(dict(environment=environment, metric_functions=metrics))
        backtest = BACKTEST.build(backtest_config)

        # Run backtest
        logger.info(f"| Evaluating factor code...")
        self._result = await backtest.run(code=code)
        logger.info(f"| Factor evaluation completed")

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

        # Get input factor name if available
        factor_data = self.factor_code.data if hasattr(self.factor_code, 'data') else self.factor_code
        input_factor_name = factor_data.get("factor_name", None)

        return Data(data={
            "factor_name": self._result.factor_name,
            "input_factor_name": input_factor_name,
            "factor_description": self._result.factor_description,
            "num_samples": self._result.num_samples,
            "num_nan": self._result.num_nan,
            "nan_ratio": self._result.num_nan / (self._result.num_samples + self._result.num_nan) if (self._result.num_samples + self._result.num_nan) > 0 else 0,
            "metrics": self._result.metrics,
        })

    def get_metrics_summary(self) -> Data:
        """Return a summary of key metrics."""
        self._ensure_result()

        # Extract key metrics across return periods
        summary = {
            "factor_name": self._result.factor_name,
            "num_samples": self._result.num_samples,
            "nan_ratio": self._result.num_nan / (self._result.num_samples + self._result.num_nan) if (self._result.num_samples + self._result.num_nan) > 0 else 0,
        }

        # Aggregate metrics by type
        ic_values = []
        rankic_values = []
        rankicir_values = []

        for ret_col, period_metrics in self._result.metrics.items():
            for metric_name, value in period_metrics.items():
                if value is not None:
                    if 'ic' in metric_name.lower() and 'rank' not in metric_name.lower():
                        ic_values.append(value)
                    elif 'rankicir' in metric_name.lower():
                        rankicir_values.append(value)
                    elif 'rankic' in metric_name.lower():
                        rankic_values.append(value)

        if ic_values:
            summary["avg_ic"] = sum(ic_values) / len(ic_values)
        if rankic_values:
            summary["avg_rankic"] = sum(rankic_values) / len(rankic_values)
        if rankicir_values:
            summary["avg_rankicir"] = sum(rankicir_values) / len(rankicir_values)

        summary["all_metrics"] = self._result.metrics

        return Data(data=summary)

    def get_report(self) -> Message:
        """Return a detailed evaluation report."""
        self._ensure_result()

        # Get input factor name if available
        factor_data = self.factor_code.data if hasattr(self.factor_code, 'data') else self.factor_code
        input_factor_name = factor_data.get("factor_name", "N/A")

        nan_ratio = self._result.num_nan / (self._result.num_samples + self._result.num_nan) if (self._result.num_samples + self._result.num_nan) > 0 else 0

        lines = [
            "## Factor Evaluation Report",
            "",
            "### Factor Information",
            f"**Input Factor Name:** {input_factor_name}",
            f"**Registered Factor Name:** {self._result.factor_name}",
            f"**Description:** {self._result.factor_description}",
            "",
            "### Data Quality",
            f"**Valid Samples:** {self._result.num_samples}",
            f"**NaN Values:** {self._result.num_nan}",
            f"**NaN Ratio:** {nan_ratio:.2%}",
            "",
            "### Performance Metrics by Return Period",
        ]

        for ret_col, period_metrics in self._result.metrics.items():
            lines.append(f"\n**{ret_col}:**")
            for metric_name, value in period_metrics.items():
                if value is not None:
                    lines.append(f"  - {metric_name}: {value:.4f}")

        # Add quality assessment
        lines.extend([
            "",
            "### Quality Assessment",
        ])

        # Calculate averages for assessment
        ic_values = []
        rankicir_values = []
        for ret_col, period_metrics in self._result.metrics.items():
            for metric_name, value in period_metrics.items():
                if value is not None:
                    if 'ic' in metric_name.lower() and 'rank' not in metric_name.lower():
                        ic_values.append(value)
                    elif 'rankicir' in metric_name.lower():
                        rankicir_values.append(value)

        if ic_values:
            avg_ic = sum(ic_values) / len(ic_values)
            ic_quality = "Good" if avg_ic > 0.05 else "Moderate" if avg_ic > 0.02 else "Poor"
            lines.append(f"**Average IC:** {avg_ic:.4f} ({ic_quality})")

        if rankicir_values:
            avg_rankicir = sum(rankicir_values) / len(rankicir_values)
            ir_quality = "Good" if avg_rankicir > 0.5 else "Moderate" if avg_rankicir > 0.2 else "Poor"
            lines.append(f"**Average RankICIR:** {avg_rankicir:.4f} ({ir_quality})")

        nan_quality = "Good" if nan_ratio < 0.1 else "Moderate" if nan_ratio < 0.2 else "Poor"
        lines.append(f"**Data Quality:** {nan_quality} (NaN ratio: {nan_ratio:.2%})")

        return Message(text="\n".join(lines))
