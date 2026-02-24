"""
Strategy Generator Component for Langflow

This component generates initial strategy code using LLM based on task description.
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
from typing import Optional

from langflow.custom import Component
from langflow.io import (
    HandleInput,
    MessageTextInput,
    Output,
)
from langflow.schema import Data
from langflow.schema.message import Message


class StrategyGeneratorComponent(Component):
    """
    Strategy Generator Component

    Uses LLM to generate initial strategy code based on task description.
    """

    display_name = "Strategy Generator"
    description = "Generate trading strategy code using LLM"
    icon = "code"
    name = "StrategyGenerator"

    inputs = [
        HandleInput(
            name="config",
            display_name="Config",
            info="Configuration from Config Loader",
            input_types=["Data"],
            required=True,
        ),
        MessageTextInput(
            name="task",
            display_name="Task Description",
            info="Describe the trading strategy to generate",
            value="Please generate a trading strategy based on RSI and moving average factors.",
            required=True,
        ),
    ]

    outputs = [
        Output(display_name="Strategy Code", name="strategy_code", method="generate_strategy"),
        Output(display_name="Generation Info", name="info", method="get_info"),
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._code: Optional[str] = None
        self._reason: Optional[str] = None
        self._strategy_name: Optional[str] = None

    async def _generate(self):
        """Generate strategy code using LLM."""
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

        # Get config data
        config_data = self.config.data if hasattr(self.config, 'data') else self.config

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

        # Import agent and generate
        from src.agent.strategy_mining_agent import StrategyMiningAgent
        from src.registry import DATASET, ENVIRONMENT, METRIC, BACKTEST

        # Get task text
        task = self.task
        if isinstance(task, Message):
            task = task.text

        # Create components for agent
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

        result = await agent.generate_strategy_code(task)
        self._code = result.code
        self._reason = result.reason

        # Extract strategy name from generated code
        self._strategy_name = self._extract_strategy_name(self._code)

    def _extract_strategy_name(self, code: str) -> str:
        """Extract strategy class name from generated code."""
        import re
        # Look for class definition like "class StrategyName(Strategy):"
        match = re.search(r'class\s+(\w+)\s*\([^)]*Strategy[^)]*\)', code)
        if match:
            return match.group(1)
        # Fallback: look for name field like 'name: str = Field(default="strategy_name"'
        match = re.search(r'name:\s*str\s*=\s*Field\s*\(\s*default\s*=\s*["\'](\w+)["\']', code)
        if match:
            return match.group(1)
        return "GeneratedStrategy"

    def _ensure_generated(self):
        """Ensure strategy has been generated."""
        if self._code is None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(self._generate())
            finally:
                loop.close()

    def generate_strategy(self) -> Data:
        """Return generated strategy code."""
        self._ensure_generated()
        return Data(data={
            "strategy_name": self._strategy_name,
            "code": self._code,
            "reason": self._reason,
        })

    def get_info(self) -> Message:
        """Return generation info as message."""
        self._ensure_generated()
        return Message(text=f"**Strategy Generated**\n\n**Strategy Name:** {self._strategy_name}\n\n**Reason:** {self._reason}")
