"""
Portfolio Backtest Module

This module provides a backtest class for testing portfolio allocation strategies
on historical data using the portfolio environment. Supports factor-driven weight
allocation and periodic rebalancing.
"""

from typing import Any, Dict, List, Optional
import pandas as pd
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.strategy import strategy_manager
from src.logger import logger
from src.utils import PortfolioRecords
from src.utils import dedent
from src.registry import BACKTEST


class PortfolioBacktestResult(BaseModel):
    """Portfolio backtest result data structure."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    # Strategy information
    strategy_name: str = Field(description="Name of the strategy")
    strategy_description: str = Field(description="Description of the strategy")

    # Performance metrics
    total_return: float = Field(description="Total return value")
    total_profit_pct: float = Field(description="Total profit percentage")
    final_value: float = Field(description="Final portfolio value")
    initial_value: float = Field(description="Initial portfolio value")

    # Portfolio statistics
    total_rebalances: int = Field(description="Total number of rebalancing events")
    symbols: List[str] = Field(description="List of symbols in portfolio")

    # Records (list of dictionaries)
    records: List[Dict[str, Any]] = Field(description="List of portfolio records as dictionaries")

    # Additional metrics (calculated from returns)
    metrics: Dict[str, Optional[float]] = Field(default_factory=dict, description="Dictionary of calculated metrics from returns")


@BACKTEST.register_module(force=True)
class PortfolioBacktest(BaseModel):
    """Backtest class for testing portfolio allocation strategies.

    This class runs a portfolio strategy on a portfolio environment and collects
    performance metrics and rebalancing records. The strategy outputs target weights
    instead of trading signals.

    Attributes:
        environment: Portfolio environment instance
        metric_functions: Optional dictionary of metric functions to use
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    def __init__(
        self,
        environment: Any = None,
        metric_functions: Optional[Dict[str, Any]] = None,
        **kwargs
    ):
        """Initialize the PortfolioBacktest.

        Args:
            environment: PortfolioEnvironment instance
            metric_functions: Optional dictionary of metric functions to use for backtest
        """
        super().__init__(**kwargs)

        self.environment = environment
        self.metric_functions = metric_functions
        self.symbols = environment.symbols
        self.level = environment.level
        self.assets_info = environment.assets_info

    async def _prepare_strategy(self, name: Optional[str] = None, code: Optional[str] = None, config: Optional[Dict[str, Any]] = None):
        """Prepare strategy instance from name or code.

        If name is provided, get strategy from strategy_manager.
        If name is not found and code is provided, register strategy from code first.

        Args:
            name: Strategy name to get from strategy_manager
            code: Strategy code string to register if name is not found
            config: Optional configuration dict for strategy initialization

        Returns:
            Strategy instance and strategy name tuple
        """
        if name:
            # Try to get strategy by name
            try:
                strategy_instance = await strategy_manager.get(name)
                if strategy_instance is not None:
                    logger.info(f"| ✅ Strategy found by name: {name}")
                    return strategy_instance, name
            except Exception as e:
                logger.warning(f"| ⚠️ Strategy '{name}' not found: {e}")

        # If name not found and code is provided, register from code
        if code:
            logger.info(f"| 📝 Registering strategy from code...")
            try:
                strategy_config = await strategy_manager.register(
                    code,
                    config=config or {},
                    override=True
                )
                strategy_instance = await strategy_manager.get(strategy_config.name)
                logger.info(f"| ✅ Strategy registered and loaded: {strategy_config.name}")
                return strategy_instance, strategy_config.name
            except Exception as e:
                raise ValueError(f"Failed to register strategy from code: {e}")

        # Neither name nor code provided, or both failed
        if name:
            raise ValueError(f"Strategy '{name}' not found and no code provided to register")
        else:
            raise ValueError("Either strategy name or code must be provided")

    async def run(self,
                  name: Optional[str] = None,
                  code: Optional[str] = None,
                  config: Optional[Dict[str, Any]] = None
                  ) -> PortfolioBacktestResult:
        """Run the portfolio backtest.

        Workflow:
        1. _prepare_strategy() → get strategy instance
        2. environment.reset() → (state, info)
        3. Loop until done:
           - current_data = state["assets_data"]
           - strategy_output = await strategy(current_data, current_weights)
           - action = strategy_output (target weights)
           - next_state, reward, done, truncated, info = environment.step(action)
           - record info
        4. calculate_metrics()
        5. return PortfolioBacktestResult

        Args:
            name: Strategy name to get from strategy_manager. If not found and code is provided, will register from code.
            code: Strategy code string to register if name is not found or not provided.
            config: Optional configuration dict for strategy initialization.

        Returns:
            PortfolioBacktestResult containing performance metrics and rebalancing records

        Raises:
            ValueError: If neither name nor code is provided, or if strategy cannot be loaded
        """
        # Prepare strategy
        self.strategy_instance, self.strategy_name = await self._prepare_strategy(name=name, code=code, config=config)

        # Reset environment
        state, step_info = self.environment.reset()

        # Initialize portfolio records
        records = PortfolioRecords()

        # Initial record
        initial_weights = {symbol: 0.0 for symbol in self.symbols}
        initial_prices = state.get("current_prices", {})
        records.add(
            dict(
                timestamp=step_info["timestamp"],
                price=[initial_prices.get(symbol, 0.0) for symbol in self.symbols],
                position=[0.0 for _ in self.symbols],  # Initial positions are 0
                cash=self.environment.initial_amount,
                value=step_info["initial_value"],
                action="INIT",
                ret=0.0,
            ),
        )

        # Initialize tracking variables
        initial_value = self.environment.initial_amount
        final_value = initial_value
        rebalance_count = 0

        # Run backtest loop
        while True:
            # Get current state data
            current_data = state.get("assets_data", {})  # Dict[symbol, DataFrame]
            current_weights = state.get("current_weights", {})  # Current portfolio weights
            current_prices = state.get("current_prices", {})  # Current prices

            # Call strategy to get target weights
            try:
                strategy_output = await self.strategy_instance(current_data, current_weights)
                logger.info(f"| 📊 Strategy output (target weights): {strategy_output}")
            except Exception as e:
                logger.error(f"| ❌ Strategy execution error: {e}")
                # Default to current weights on error (no rebalancing)
                strategy_output = current_weights

            action = strategy_output
            logger.info(f"| 📊 Backtest: action={action}")

            # Step environment with target weights
            next_state, reward, done, truncated, step_info = self.environment.step(action)

            # Get step information
            timestamp = step_info.get("timestamp")
            portfolio_value = step_info.get("portfolio_value", 0.0)
            rebalanced = step_info.get("rebalanced", False)

            # Count rebalances
            if rebalanced:
                rebalance_count += 1

            # Get positions and prices from environment
            positions = [self.environment.positions.get(symbol, 0.0) for symbol in self.symbols]
            prices = [step_info.get("current_prices", {}).get(symbol, 0.0) for symbol in self.symbols]

            # Determine action label
            if rebalanced:
                action_label = "REBALANCE"
            else:
                action_label = "HOLD"

            # Record this step
            records.add(
                dict(
                    timestamp=timestamp,
                    price=prices,
                    position=positions,
                    cash=self.environment.cash,
                    value=portfolio_value,
                    action=action_label,
                    ret=reward,
                ),
            )

            final_value = portfolio_value

            # Update state for next iteration
            state = next_state

            # Check if done
            if done or truncated:
                logger.info(f"| ✅ Backtest completed: done={done}, truncated={truncated}")
                break

        # Calculate performance metrics
        total_return = final_value - initial_value
        total_profit_pct = (total_return / initial_value * 100) if initial_value > 0 else 0.0

        logger.info(
            f"| 📊 Backtest Summary: Initial=${initial_value:.2f}, Final=${final_value:.2f}, "
            f"Profit={total_profit_pct:.2f}%, Rebalances={rebalance_count}"
        )

        # Calculate additional metrics from returns
        metrics_dict = await self._calculate_metrics(records)

        # Get strategy description
        strategy_description = getattr(self.strategy_instance, 'description', '')

        # Create result
        result = PortfolioBacktestResult(
            strategy_name=self.strategy_name,
            strategy_description=strategy_description,
            total_return=total_return,
            total_profit_pct=total_profit_pct,
            final_value=final_value,
            initial_value=initial_value,
            total_rebalances=rebalance_count,
            symbols=self.symbols,
            records=[records.data],  # Store the records data dict
            metrics=metrics_dict,
        )

        return result

    async def _calculate_metrics(self, records: PortfolioRecords) -> Dict[str, Optional[float]]:
        """Calculate performance metrics from trading records.

        Args:
            records: PortfolioRecords instance containing backtest history

        Returns:
            Dictionary of metric names and values
        """
        metrics_dict = {}

        # Extract returns from records
        returns = np.array(records.data["ret"])

        # Use provided metric_functions or initialize default ones
        if self.metric_functions is None:
            # Could initialize default metrics here
            metric_functions = {}
        else:
            metric_functions = self.metric_functions

        # Calculate each metric
        for metric_name, metric_func in metric_functions.items():
            try:
                metric_value = metric_func(returns)
                if not np.isnan(metric_value) and not np.isinf(metric_value):
                    metrics_dict[metric_name] = float(metric_value)
                    logger.info(f"| ✅ {metric_name}: {metric_value:.4f}")
                else:
                    metrics_dict[metric_name] = None
                    logger.warning(f"| ⚠️ {metric_name}: Invalid value (NaN or Inf)")
            except Exception as e:
                logger.warning(f"| ⚠️ Failed to calculate {metric_name}: {e}")
                metrics_dict[metric_name] = None

        return metrics_dict

    async def get_summary(self, result: PortfolioBacktestResult) -> str:
        """Get a formatted summary of portfolio backtest results.

        Args:
            result: PortfolioBacktestResult instance

        Returns:
            Formatted summary string
        """
        # Format metrics
        metrics_str = await self._format_metrics(result.metrics)

        summary = dedent(f"""
            {'=' * 60}
            Portfolio Backtest Summary
            {'=' * 60}
            Strategy: {result.strategy_name}
            Description: {result.strategy_description}

            Symbols: {', '.join(result.symbols)}

            Performance:
            Initial Value: ${result.initial_value:,.2f}
            Final Value: ${result.final_value:,.2f}
            Total Return: ${result.total_return:,.2f}
            Total Profit: {result.total_profit_pct:.2f}%

            Statistics:
            Total Rebalances: {result.total_rebalances}
            Total Steps: {len(result.records)}

            Metrics:
            {metrics_str}

            {'=' * 60}
        """)
        return summary

    async def _format_metrics(self, metrics: Dict[str, Optional[float]]) -> str:
        """Format metrics dictionary for display in summary.

        Args:
            metrics: Dictionary of metrics

        Returns:
            Formatted string of metrics
        """
        if not metrics:
            return "            No metrics calculated"

        lines = []
        for metric_name, value in sorted(metrics.items()):
            if value is not None and not np.isnan(value) and not np.isinf(value):
                lines.append(f"            {metric_name}: {value:.4f}")
            else:
                lines.append(f"            {metric_name}: N/A")

        return "\n".join(lines) if lines else "            No valid metrics"


__all__ = ['PortfolioBacktest', 'PortfolioBacktestResult']
