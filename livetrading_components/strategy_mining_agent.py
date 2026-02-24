"""
Strategy Mining Agent Component for Langflow

This component wraps the StrategyMiningAgent from FactorStrategyLLM backend,
allowing users to mine and optimize trading strategies through a visual workflow.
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
from typing import Any, Dict, List, Optional

from langflow.custom import Component
from langflow.io import (
    StrInput,
    IntInput,
    FloatInput,
    DropdownInput,
    Output,
    MessageTextInput,
)
from langflow.schema import Data
from langflow.schema.message import Message


class StrategyMiningAgentComponent(Component):
    """
    Strategy Mining Agent Component

    This component uses LLM to automatically generate, backtest, analyze,
    and optimize trading strategies iteratively.

    Workflow:
    1. Generate initial strategy code based on task description
    2. Run backtest and calculate metrics (Return, SR, MDD, etc.)
    3. Analyze results and identify improvements
    4. Optimize strategy code
    5. Repeat until max iterations or quality threshold reached
    """

    display_name = "Strategy Mining Agent"
    description = "LLM-powered agent that automatically mines and optimizes trading strategies"
    icon = "activity"
    name = "StrategyMiningAgent"

    # Component inputs
    inputs = [
        MessageTextInput(
            name="task",
            display_name="Task Description",
            info="Describe the trading strategy you want to generate",
            value="Please generate a trading strategy based on RSI and moving average factors.",
            required=True,
        ),
        StrInput(
            name="config_path",
            display_name="Config Path",
            info="Path to the configuration file (relative to project root)",
            value="configs/strategy_mining_agent.py",
            advanced=False,
        ),
        StrInput(
            name="symbol",
            display_name="Symbol",
            info="Trading symbol (e.g., BTCUSDT, ETHUSDT)",
            value="BTCUSDT",
            advanced=False,
        ),
        DropdownInput(
            name="model_name",
            display_name="LLM Model",
            info="LLM model to use for strategy generation and optimization",
            options=[
                "openrouter/gemini-3-flash-preview",
                "openrouter/claude-3.5-sonnet",
                "openrouter/gpt-4o",
                "openrouter/deepseek-chat",
            ],
            value="openrouter/gemini-3-flash-preview",
            advanced=False,
        ),
        IntInput(
            name="max_iterations",
            display_name="Max Iterations",
            info="Maximum number of optimization iterations",
            value=5,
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
            info="Number of historical timestamps to use",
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

    # Component outputs
    outputs = [
        Output(display_name="Final Strategy Code", name="final_code", method="get_final_code"),
        Output(display_name="Backtest Metrics", name="metrics", method="get_metrics"),
        Output(display_name="Optimization History", name="history", method="get_history"),
        Output(display_name="Summary Message", name="summary", method="get_summary"),
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._result: Optional[Dict[str, Any]] = None
        self._initialized = False

    async def _initialize_managers(self):
        """Initialize all required managers and components."""
        if self._initialized:
            return

        from argparse import Namespace
        from dotenv import load_dotenv
        load_dotenv(verbose=True)

        from src.config import config
        from src.logger import logger
        from src.model import model_manager
        from src.version import version_manager
        from src.factor import factor_manager
        from src.strategy import strategy_manager
        from src.tool import tool_manager

        # Build config path
        config_path = os.path.join(ROOT_PATH, self.config_path)

        # Create args namespace for config initialization
        args = Namespace(config=config_path, cfg_options=None)

        # Initialize config
        config.initialize(config_path=args.config, args=args)

        # Initialize logger
        logger.initialize(config=config)

        # Initialize managers
        await model_manager.initialize()
        await factor_manager.initialize(factor_names=config.factors)
        await strategy_manager.initialize(strategy_names=None)
        await tool_manager.initialize(tool_names=config.tools)
        await version_manager.initialize()

        self._initialized = True

        return config, logger

    async def _run_agent(self) -> Dict[str, Any]:
        """Run the strategy mining agent and return results."""
        from src.config import config
        from src.logger import logger
        from src.registry import DATASET, ENVIRONMENT, METRIC, BACKTEST, AGENT

        # Initialize managers
        await self._initialize_managers()

        # Build dataset
        dataset = DATASET.build(config.dataset)

        # Build environment
        config.environment["dataset"] = dataset
        environment = ENVIRONMENT.build(config.environment)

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

        # Build agent with max_iterations from component input
        agent_config = config.agent.copy()
        agent_config.update(dict(
            backtest=backtest,
            model_name=self.model_name,
            max_iterations=self.max_iterations,
        ))
        agent = AGENT.build(agent_config)

        # Get task from input
        task = self.task
        if isinstance(task, Message):
            task = task.text

        # Run agent
        logger.info(f"| Running Strategy Mining Agent with task: {task}")
        logger.info(f"| Max iterations: {self.max_iterations}")
        result = await agent.run(task=task)

        return result

    def _ensure_result(self):
        """Ensure agent has been run and result is available."""
        if self._result is None:
            # Run the async agent in an event loop
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                self._result = loop.run_until_complete(self._run_agent())
            finally:
                loop.close()
        return self._result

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

    def get_final_code(self) -> Data:
        """Return the final optimized strategy code."""
        result = self._ensure_result()
        final_code = result.get("final_code", "")
        final_result = result.get("final_result")

        data = {"code": final_code}
        if final_result:
            data["strategy_name"] = final_result.strategy_name
            data["strategy_description"] = final_result.strategy_description
        else:
            data["strategy_name"] = self._extract_strategy_name(final_code)

        return Data(data=data)

    def get_metrics(self) -> Data:
        """Return the backtest metrics from the final iteration."""
        result = self._ensure_result()
        final_result = result.get("final_result")

        if final_result is None:
            return Data(data={"error": "No backtest result available"})

        metrics_data = {
            "strategy_name": final_result.strategy_name,
            "strategy_description": final_result.strategy_description,
            "initial_value": final_result.initial_value,
            "final_value": final_result.final_value,
            "total_return": final_result.total_return,
            "total_profit_pct": final_result.total_profit_pct,
            "total_trades": final_result.total_trades,
            "buy_trades": final_result.buy_trades,
            "sell_trades": final_result.sell_trades,
            "hold_trades": final_result.hold_trades,
            "metrics": final_result.metrics,
        }
        return Data(data=metrics_data)

    def get_history(self) -> List[Data]:
        """Return the optimization history."""
        result = self._ensure_result()
        history = result.get("history", [])

        history_data = []
        for item in history:
            iteration_data = {
                "iteration": item.get("iteration"),
                "code": item.get("code", ""),
                "error": item.get("error"),
            }

            # Add metrics if available
            if item.get("result"):
                iteration_data["total_return"] = item["result"].total_return
                iteration_data["total_profit_pct"] = item["result"].total_profit_pct
                iteration_data["metrics"] = item["result"].metrics

            # Add analysis if available
            if item.get("analysis"):
                iteration_data["defects"] = item["analysis"].defects
                iteration_data["improvements"] = [
                    {"priority": imp.priority, "description": imp.description}
                    for imp in item["analysis"].improvements
                ]

            # Add evaluation if available
            if item.get("evaluation"):
                iteration_data["should_stop"] = item["evaluation"].should_stop
                iteration_data["quality_score"] = item["evaluation"].quality_score

            history_data.append(Data(data=iteration_data))

        return history_data

    def get_summary(self) -> Message:
        """Return a formatted summary message."""
        result = self._ensure_result()

        final_result = result.get("final_result")
        history = result.get("history", [])
        final_code = result.get("final_code", "")

        # Build summary text
        summary_lines = [
            "## Strategy Mining Agent - Results Summary",
            "",
            f"**Total Iterations:** {len(history)}",
        ]

        if final_result:
            summary_lines.extend([
                "",
                "### Strategy Information",
                f"**Strategy Name:** {final_result.strategy_name}",
                f"**Description:** {final_result.strategy_description}",
                "",
                "### Performance",
                f"**Initial Value:** ${final_result.initial_value:,.2f}",
                f"**Final Value:** ${final_result.final_value:,.2f}",
                f"**Total Return:** {final_result.total_return:.4f}",
                f"**Total Profit:** {final_result.total_profit_pct:.2f}%",
                "",
                "### Trading Statistics",
                f"**Total Trades:** {final_result.total_trades}",
                f"**Buy Trades:** {final_result.buy_trades}",
                f"**Sell Trades:** {final_result.sell_trades}",
                f"**Hold Trades:** {final_result.hold_trades}",
                "",
                "### Performance Metrics",
            ])

            for metric_name, value in final_result.metrics.items():
                if value is not None:
                    summary_lines.append(f"  - {metric_name}: {value:.4f}")

        # Add iteration history summary
        if len(history) > 1:
            summary_lines.extend([
                "",
                "### Iteration History",
            ])
            for item in history:
                iteration = item.get("iteration", "?")
                eval_info = item.get("evaluation")
                if eval_info:
                    summary_lines.append(
                        f"- Iteration {iteration}: quality_score={eval_info.quality_score:.3f}, "
                        f"should_stop={eval_info.should_stop}"
                    )
                else:
                    summary_lines.append(f"- Iteration {iteration}: completed")

        # Add final code snippet
        summary_lines.extend([
            "",
            "### Final Strategy Code",
            "```python",
            final_code[:800] + "\n..." if len(final_code) > 800 else final_code,
            "```",
        ])

        summary_text = "\n".join(summary_lines)
        return Message(text=summary_text)
