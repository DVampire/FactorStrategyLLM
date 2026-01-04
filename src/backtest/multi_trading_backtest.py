"""
Multi-Trading Backtest Module

This module provides a backtest class for testing multi-asset trading strategies
on historical data using the multi-trading environment. Follows the same architecture
as TradingBacktest.
"""

from typing import Any, Dict, List, Optional
import pandas as pd
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.strategy import strategy_manager
from src.logger import logger
from src.utils import MultiTradingRecords
from src.utils import dedent
from src.registry import BACKTEST


class MultiTradingBacktestResult(BaseModel):
    """Multi-trading backtest result data structure."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    # Strategy information
    strategy_name: str = Field(description="Name of the strategy")
    strategy_description: str = Field(description="Description of the strategy")

    # Performance metrics
    total_return: float = Field(description="Total return value")
    total_profit_pct: float = Field(description="Total profit percentage")
    final_value: float = Field(description="Final portfolio value")
    initial_value: float = Field(description="Initial portfolio value")

    # Trading statistics
    total_actions: int = Field(description="Total number of actions across all symbols")
    symbols: List[str] = Field(description="List of symbols traded")

    # Records (list of dictionaries)
    records: List[Dict[str, Any]] = Field(description="List of trading records as dictionaries")

    # Additional metrics (calculated from returns)
    metrics: Dict[str, Optional[float]] = Field(default_factory=dict, description="Dictionary of calculated metrics from returns")


@BACKTEST.register_module(force=True)
class MultiTradingBacktest(BaseModel):
    """Backtest class for testing multi-asset trading strategies.

    This class runs a multi-trading strategy on a multi-trading environment and collects
    performance metrics and trading records. Follows the same architecture as TradingBacktest.

    Attributes:
        environment: Multi-trading environment instance
        metric_functions: Optional dictionary of metric functions to use
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    def __init__(
        self,
        environment: Any = None,
        metric_functions: Optional[Dict[str, Any]] = None,
        **kwargs
    ):
        """Initialize the MultiTradingBacktest.

        Args:
            environment: MultiTradingEnvironment instance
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
                  ) -> MultiTradingBacktestResult:
        """Run the backtest.

        Follows the same flow as TradingBacktest.run():
        1. _prepare_strategy() → get strategy instance
        2. environment.reset() → (state, info)
        3. Loop until done:
           - current_data = state["data"]
           - strategy_output = await strategy(current_data)
           - action = strategy_output
           - next_state, reward, done, truncated, info = environment.step(action)
           - record info
        4. calculate_metrics()
        5. return BacktestResult

        Args:
            name: Strategy name to get from strategy_manager. If not found and code is provided, will register from code.
            code: Strategy code string to register if name is not found or not provided.
            config: Optional configuration dict for strategy initialization.

        Returns:
            MultiTradingBacktestResult containing performance metrics and trading records

        Raises:
            ValueError: If neither name nor code is provided, or if strategy cannot be loaded
        """
        # Prepare strategy
        self.strategy_instance, self.strategy_name = await self._prepare_strategy(name=name, code=code, config=config)

        # Reset environment
        state, step_info = self.environment.reset()

        # Initialize trading records
        records = MultiTradingRecords()
        records.add(
            dict(
                timestamp=step_info["timestamp"],
                prices=step_info["prices"],
                cash=step_info["cash"],
                positions=step_info["positions"],
                actions=step_info["actions"],
                value=step_info["value"],
                ret=step_info["ret"],
                total_profit=step_info["total_profit"],
            ),
        )

        # Initialize tracking variables
        initial_value = self.environment.initial_amount
        final_value = initial_value

        action_count = 0

        # Run backtest loop (first iteration will execute strategy immediately after reset)
        while True:
            # Get current state data
            current_data = state.get("data")  # Dict[symbol, DataFrame] from environment state

            # Call strategy to get action for all symbols
            try:
                strategy_output = await self.strategy_instance(current_data)
                logger.info(f"| 📊 Strategy output: {strategy_output}")
            except Exception as e:
                logger.error(f"| ❌ Strategy execution error: {e}")
                # Default to HOLD all symbols on error
                strategy_output = {symbol: {"signal": 0, "position": 0.0} for symbol in self.symbols}

            action = strategy_output
            logger.info(f"| 📊 Backtest: action={action}")

            # Step environment with action dict
            next_state, reward, done, truncated, step_info = self.environment.step(action)

            # Count non-HOLD actions
            for symbol_action in step_info.get("actions", {}).values():
                if symbol_action != "HOLD":
                    action_count += 1

            # Record step information using MultiTradingRecords
            records.add(
                dict(
                    timestamp=step_info["timestamp"],
                    prices=step_info["prices"],
                    cash=step_info["cash"],
                    positions=step_info["positions"],
                    actions=step_info["actions"],
                    value=step_info["value"],
                    ret=step_info["ret"],
                    total_profit=step_info["total_profit"],
                ),
            )

            # Update state
            state = next_state

            if done or truncated:
                break

        # Get final metrics from last step info
        final_value = step_info.get("value", initial_value)
        total_return = step_info.get("total_return", 0.0)
        total_profit_pct = step_info.get("total_profit", 0.0)

        # Get strategy description
        strategy_description = self.strategy_instance.description if hasattr(self.strategy_instance, 'description') else ""

        # Convert trading records to DataFrame and then to list of dictionaries
        records_df = records.to_dataframe()
        records_list = records_df.to_dict('records') if not records_df.empty else []

        # Calculate metrics from returns
        metrics_dict = await self._calculate_metrics(records_df)

        # Create result
        result = MultiTradingBacktestResult(
            strategy_name=self.strategy_name,
            strategy_description=strategy_description,
            total_return=total_return,
            total_profit_pct=total_profit_pct,
            final_value=final_value,
            initial_value=initial_value,
            total_actions=action_count,
            symbols=self.symbols,
            records=records_list,
            metrics=metrics_dict
        )

        return result

    async def _calculate_metrics(self, records_df: pd.DataFrame) -> Dict[str, Optional[float]]:
        """Calculate trading metrics from returns using metric functions.

        Args:
            records_df: DataFrame containing trading records with 'ret' column

        Returns:
            Dictionary of metric names and values
        """
        metrics_dict = {}

        # Extract returns from records
        if records_df.empty or 'ret' not in records_df.columns:
            logger.warning("| ⚠️ No returns data found in records, skipping metric calculation")
            return metrics_dict

        rets = records_df['ret'].values
        # Filter out None/NaN values
        rets = rets[~pd.isna(rets)]

        if len(rets) == 0:
            logger.warning("| ⚠️ No valid returns found, skipping metric calculation")
            return metrics_dict

        # Convert to numpy array
        rets = np.array(rets, dtype=float)[:-1]  # The last return is not used for calculation

        # Use provided metric_functions or initialize default ones
        if self.metric_functions is None:
            # Initialize default metric functions from TRADING_METRICS
            from src.metric import TRADING_METRICS
            metric_functions = {}
            # Use first symbol's info as reference
            first_symbol = self.symbols[0]
            symbol_info = self.assets_info[first_symbol]

            for metric_cls in TRADING_METRICS:
                metric_name = metric_cls.__name__
                try:
                    # Initialize metric with level and symbol_info
                    if metric_name == 'SR':
                        # SR has risk_free_rate parameter
                        metric_functions[metric_name] = metric_cls(
                            level=self.level,
                            symbol_info=symbol_info,
                            risk_free_rate=0.0
                        )
                    elif metric_name == 'SOR':
                        # SOR also has risk_free_rate parameter
                        metric_functions[metric_name] = metric_cls(
                            level=self.level,
                            symbol_info=symbol_info,
                            risk_free_rate=0.0
                        )
                    else:
                        metric_functions[metric_name] = metric_cls(
                            level=self.level,
                            symbol_info=symbol_info
                        )
                except Exception as e:
                    logger.warning(f"| ⚠️ Failed to initialize {metric_name}: {e}")
        else:
            metric_functions = self.metric_functions

        # Calculate metrics - use metric class name as key
        for metric_name, metric_func in metric_functions.items():
            try:
                value = metric_func(rets)
                metrics_dict[metric_name] = float(value)
            except Exception as e:
                logger.warning(f"| ⚠️ Failed to calculate {metric_name}: {e}")

        return metrics_dict

    async def get_summary(self, result: MultiTradingBacktestResult) -> str:
        """Get a formatted summary of backtest results.

        Args:
            result: MultiTradingBacktestResult instance

        Returns:
            Formatted summary string
        """
        # Format metrics first (async call)
        metrics_str = await self._format_metrics(result.metrics) if result.metrics else "No metrics calculated"

        summary = dedent(f"""
            {'=' * 60}
            Multi-Trading Backtest Summary
            {'=' * 60}
            Strategy: {result.strategy_name}
            Description: {result.strategy_description}
            Symbols: {', '.join(result.symbols)}

            Performance Metrics:
            Initial Value: ${result.initial_value:,.2f}
            Final Value: ${result.final_value:,.2f}
            Total Profit: {result.total_profit_pct:.2f}%

            Trading Statistics:
            Total Actions: {result.total_actions}

            Performance Metrics:
            {metrics_str}

            Records: {len(result.records)} steps
            {'=' * 60}
        """)
        return summary

    async def _format_metrics(self, metrics: Dict[str, Optional[float]]) -> str:
        """Format metrics dictionary for display in summary.

        Args:
            metrics: Dictionary of metric names and values

        Returns:
            Formatted string of metrics
        """
        if not metrics:
            return "No metrics calculated"

        lines = []
        for metric_name, value in sorted(metrics.items()):
            if value is not None:
                # Format based on metric type
                if metric_name in ['ARR', 'MDD']:
                    lines.append(f"            {metric_name}: {value:.2f}%")
                elif metric_name in ['SR', 'SOR', 'CR', 'VOL', 'DD']:
                    lines.append(f"            {metric_name}: {value:.4f}")
                else:
                    lines.append(f"            {metric_name}: {value}")
            else:
                lines.append(f"            {metric_name}: N/A")

        return "\n".join(lines)


__all__ = ['MultiTradingBacktest', 'MultiTradingBacktestResult']
