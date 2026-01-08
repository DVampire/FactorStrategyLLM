"""
Strategy Optimizer Component for Langflow

This component optimizes trading strategy code based on analysis feedback.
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


class StrategyOptimizerComponent(Component):
    """
    Strategy Optimizer Component

    Optimizes trading strategy code using LLM based on analysis feedback.
    """

    display_name = "Strategy Optimizer"
    description = "Optimize trading strategy code based on analysis"
    icon = "zap"
    name = "StrategyOptimizer"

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
            info="Current strategy code",
            input_types=["Data"],
            required=True,
        ),
        HandleInput(
            name="analysis",
            display_name="Analysis",
            info="Analysis from Strategy Analyzer",
            input_types=["Data"],
            required=True,
        ),
    ]

    outputs = [
        Output(display_name="Optimized Code", name="optimized_code", method="optimize"),
        Output(display_name="Optimization Info", name="info", method="get_info"),
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._optimized_code: Optional[str] = None
        self._reason: Optional[str] = None

    async def _optimize(self):
        """Optimize strategy code."""
        from argparse import Namespace
        from dotenv import load_dotenv
        load_dotenv(verbose=True)

        from src.config import config
        from src.logger import logger
        from src.model import model_manager
        from src.agent.strategy_mining_agent import (
            StrategyMiningAgent,
            StrategyAnalysisResult,
            ImprovementSuggestion
        )
        from src.registry import DATASET, ENVIRONMENT, METRIC, BACKTEST

        config_data = self.config.data if hasattr(self.config, 'data') else self.config
        strategy_data = self.strategy_code.data if hasattr(self.strategy_code, 'data') else self.strategy_code
        analysis_data = self.analysis.data if hasattr(self.analysis, 'data') else self.analysis

        # Initialize config
        args = Namespace(config=config_data.get("config_path"), cfg_options=None)
        config.initialize(config_path=args.config, args=args)
        logger.initialize(config=config)

        await model_manager.initialize()

        # Initialize other managers
        from src.factor import factor_manager
        from src.strategy import strategy_manager
        from src.tool import tool_manager
        from src.version import version_manager

        await factor_manager.initialize(factor_names=config.factors)
        await strategy_manager.initialize(strategy_names=None)
        await tool_manager.initialize(tool_names=config.tools)
        await version_manager.initialize()

        # Reconstruct analysis result
        improvements = [
            ImprovementSuggestion(priority=imp["priority"], description=imp["description"])
            for imp in analysis_data.get("improvements", [])
        ]

        analysis = StrategyAnalysisResult(
            defects=analysis_data.get("defects", []),
            improvements=improvements,
            analysis=analysis_data.get("analysis", ""),
        )

        # Create agent for optimization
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

        agent = StrategyMiningAgent(
            backtest=backtest,
            model_name=config_data.get("model_name", "openrouter/gemini-3-flash-preview"),
            max_iterations=1,
        )

        current_code = strategy_data.get("code", "")
        result = await agent.optimize_strategy_code(current_code, analysis, iteration=1)

        self._optimized_code = result.code
        self._reason = result.reason

    def _ensure_optimized(self):
        """Ensure optimization has been done."""
        if self._optimized_code is None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(self._optimize())
            finally:
                loop.close()

    def optimize(self) -> Data:
        """Return optimized strategy code."""
        self._ensure_optimized()
        strategy_data = self.strategy_code.data if hasattr(self.strategy_code, 'data') else self.strategy_code
        return Data(data={
            "strategy_name": strategy_data.get("strategy_name", "optimized_strategy"),
            "code": self._optimized_code,
            "reason": self._reason,
        })

    def get_info(self) -> Message:
        """Return optimization info as message."""
        self._ensure_optimized()
        strategy_data = self.strategy_code.data if hasattr(self.strategy_code, 'data') else self.strategy_code
        strategy_name = strategy_data.get("strategy_name", "optimized_strategy")
        return Message(text=f"## Strategy Optimized\n\n**Strategy Name:** {strategy_name}\n\n**Reason:** {self._reason}")
