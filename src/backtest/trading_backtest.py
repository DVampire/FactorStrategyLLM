"""
Backtest Module

This module provides a backtest class for testing trading strategies
on historical data using the trading environment.
"""

from typing import Any, Dict, List, Optional
import pandas as pd
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.strategy import strategy_manager
from src.logger import logger
from src.utils import TradingRecords
from src.utils import dedent
from src.registry import BACKTEST


class TradingBacktestResult(BaseModel):
    """Backtest result data structure."""
    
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
    total_trades: int = Field(description="Total number of trades (buy + sell)")
    buy_trades: int = Field(description="Number of buy trades")
    sell_trades: int = Field(description="Number of sell trades")
    hold_trades: int = Field(description="Number of hold actions")
    
    # Records (list of dictionaries)
    records: List[Dict[str, Any]] = Field(description="List of trading records as dictionaries")
    
    # Additional metrics (calculated from returns)
    metrics: Dict[str, Optional[float]] = Field(default_factory=dict, description="Dictionary of calculated metrics from returns")


@BACKTEST.register_module(force=True)
class TradingBacktest(BaseModel):
    """
    Backtest class for testing trading strategies.
    
    This class runs a trading strategy on a trading environment and collects
    performance metrics and trading records.
    
    Attributes:
        environment: Trading environment instance
        metric_functions: Optional dictionary of metric functions to use
    """
    
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    
    def __init__(
        self,
        environment: Any = None,
        metric_functions: Optional[Dict[str, Any]] = None,
        **kwargs
    ):
        """
        Initialize the Backtest.
        
        Args:
            environment: Trading environment instance
            metric_functions: Optional dictionary of metric functions to use for backtest
        """
        super().__init__(**kwargs)
        
        self.environment = environment
        self.metric_functions = metric_functions
        self.symbol = environment.symbol
        self.level = environment.level
        self.symbol_info = environment.symbol_info
        
    async def _prepare_strategy(self, name: Optional[str] = None, code: Optional[str] = None, config: Optional[Dict[str, Any]] = None):
        """
        Prepare strategy instance from name or code.
        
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
                  ) -> TradingBacktestResult:
        """
        Run the backtest.
        
        Args:
            name: Strategy name to get from strategy_manager. If not found and code is provided, will register from code.
            code: Strategy code string to register if name is not found or not provided.
            config: Optional configuration dict for strategy initialization.
            
        Returns:
            BacktestResult containing performance metrics and trading records
            
        Raises:
            ValueError: If neither name nor code is provided, or if strategy cannot be loaded
        """
        # Prepare strategy
        self.strategy_instance, self.strategy_name = await self._prepare_strategy(name=name, code=code, config=config)
        
        # Reset environment
        state, step_info = self.environment.reset()
        
        # Initialize trading records
        records = TradingRecords()
        records.add(
            dict(
                timestamp=step_info["timestamp"],
                price=step_info["price"],
                cash=step_info["cash"],
                position=step_info["position"],
                value=step_info["value"],
            ),
        )
        
        # Initialize tracking variables
        initial_value = self.environment.initial_amount
        final_value = initial_value
        
        buy_count = 0
        sell_count = 0
        hold_count = 0
        
        # Run backtest loop (first iteration will execute strategy immediately after reset)
        while True:
            # Get current state data
            current_data = state.get("data")  # DataFrame from environment state
            
            # Call strategy to get signal
            try:
                strategy_output = await self.strategy_instance(current_data)
                signal = strategy_output.get("signal", 0)  # -1, 0, or 1
                position = strategy_output.get("position", 1.0)  # position size
                reason = strategy_output.get("reason", "")  # agent reasoning
                # logger.info(f"| 📊 Strategy output: signal={signal}, position={position}")
            except Exception as e:
                logger.error(f"| ❌ Strategy execution error: {e}")
                signal = 0  # Default to hold on error
                position = 1.0
                reason = str(e)
            
            action = signal
            # logger.info(f"| 📊 Backtest: signal={signal} -> action={action}, position_ratio={position}")
            
            # Step environment with position ratio from strategy
            next_state, reward, done, truncated, step_info = self.environment.step(action, position_ratio=position)
            
            # Record trade statistics
            action_label = step_info.get("action_label", "HOLD")
            if action_label == "BUY":
                buy_count += 1
            elif action_label == "SELL":
                sell_count += 1
            else:
                hold_count += 1
            
            # Record step information using TradingRecords
            records.add(
                dict(
                    action=step_info["action"],
                    action_label=step_info["action_label"],
                    ret=step_info["ret"],
                    total_profit=step_info["total_profit"],
                    timestamp=step_info["timestamp"],  # next timestamp
                    price=step_info["price"],  # next price
                    cash=step_info["cash"],  # next cash
                    position=step_info["position"],  # next position
                    value=step_info["value"],  # next value
                    reason=reason,
                ),
            )
            
            # Update state
            state = next_state
            
            if done or truncated:
                break
            
        
        # Add final record
        records.add(
            dict(
                action=step_info["action"],
                action_label=step_info["action_label"],
                ret=step_info["ret"],
                total_profit=step_info["total_profit"],
            ),
        )
        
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
        result = TradingBacktestResult(
            strategy_name=self.strategy_name,
            strategy_description=strategy_description,
            total_return=total_return,
            total_profit_pct=total_profit_pct,
            final_value=final_value,
            initial_value=initial_value,
            total_trades=buy_count + sell_count,
            buy_trades=buy_count,
            sell_trades=sell_count,
            hold_trades=hold_count,
            records=records_list,
            metrics=metrics_dict
        )
        
        return result
    
    async def _calculate_metrics(self, records_df: pd.DataFrame) -> Dict[str, Optional[float]]:
        """
        Calculate trading metrics from returns using metric functions.
        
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
        rets = np.array(rets, dtype=float)[:-1] # The last return is not used for calculation
        
        # Use provided metric_functions or initialize default ones
        if self.metric_functions is None:
            # Initialize default metric functions from TRADING_METRICS
            from src.metric import TRADING_METRICS
            metric_functions = {}
            for metric_cls in TRADING_METRICS:
                metric_name = metric_cls.__name__
                try:
                    # Initialize metric with level and symbol_info
                    if metric_name == 'SR':
                        # SR has risk_free_rate parameter
                        metric_functions[metric_name] = metric_cls(
                            level=self.level,
                            symbol_info=self.symbol_info,
                            risk_free_rate=0.0
                        )
                    elif metric_name == 'SOR':
                        # SOR also has risk_free_rate parameter
                        metric_functions[metric_name] = metric_cls(
                            level=self.level,
                            symbol_info=self.symbol_info,
                            risk_free_rate=0.0
                        )
                    else:
                        metric_functions[metric_name] = metric_cls(
                            level=self.level,
                            symbol_info=self.symbol_info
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
    
    async def get_summary(self, result: TradingBacktestResult) -> str:
        """
        Get a formatted summary of backtest results.
        
        Args:
            result: BacktestResult instance
            
        Returns:
            Formatted summary string
        """
        # Format metrics first (async call)
        metrics_str = await self._format_metrics(result.metrics) if result.metrics else "No metrics calculated"
        
        summary = dedent(f"""
            {'=' * 60}
            Backtest Summary
            {'=' * 60}
            Strategy: {result.strategy_name}
            Description: {result.strategy_description}

            Performance Metrics:
            Initial Value: ${result.initial_value:,.2f}
            Final Value: ${result.final_value:,.2f}
            Total Profit: {result.total_profit_pct:.2f}%

            Trading Statistics:
            Total Trades: {result.total_trades}
            Buy Trades: {result.buy_trades}
            Sell Trades: {result.sell_trades}
            Hold Trades: {result.hold_trades}

            Performance Metrics:
            {metrics_str}

            Records: {len(result.records)} steps
            {'=' * 60}
        """)
        return summary
    
    async def _format_metrics(self, metrics: Dict[str, Optional[float]]) -> str:
        """
        Format metrics dictionary for display in summary.
        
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

__all__ = ['TradingBacktest', 'TradingBacktestResult']

