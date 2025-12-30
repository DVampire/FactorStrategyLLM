"""
Backtest Module

This module provides a backtest class for testing trading strategies
on historical data using the trading environment.
"""

from typing import Any, Dict, List, Optional, Union
import pandas as pd
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.strategy import strategy_manager
from src.strategy.types import Strategy
from src.dynamic import dynamic_manager
from src.logger import logger
from src.utils import TradingRecords
from src.utils import dedent
from src.registry import BACKTEST


class BacktestResult(BaseModel):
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
class Backtest(BaseModel):
    """
    Backtest class for testing trading strategies.
    
    This class runs a trading strategy on a trading environment and collects
    performance metrics and trading records.
    
    Attributes:
        environment: Trading environment instance
        strategy: Strategy name (str) or strategy code (str) to test
        strategy_config: Optional configuration dict for strategy initialization
    """
    
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    
    def __init__(
        self,
        environment: Any = None,
        strategy: Union[str, Strategy] = None,
        strategy_config: Optional[Dict[str, Any]] = None,
        metric_functions: Optional[Dict[str, Any]] = None,
        **kwargs
    ):
        """
        Initialize the Backtest.
        
        Args:
            environment: Trading environment instance
            strategy: Strategy name (str) or strategy code (str). 
                     If code string, it will be registered as a temporary strategy.
            strategy_config: Optional configuration dict for strategy initialization
            metric_functions: Optional dictionary of metric functions to use for backtest
        """
        super().__init__(**kwargs)
        
        self.environment = environment
        self.strategy_input = strategy
        self.strategy_config = strategy_config or {}
        self.strategy_name = None
        self.strategy_instance = None
        self._temp_strategy_name = None  # For code-based strategies
        self.metric_functions = metric_functions
        self.symbol = environment.symbol
        self.level = environment.level
        self.symbol_info = environment.symbol_info
        
    async def _prepare_strategy(self):
        """
        Prepare strategy instance from input.
        
        If strategy is a code string, register it first.
        If strategy is a name, get it from strategy_manager.
        """
        if isinstance(self.strategy_input, Strategy):
            # Strategy instance provided directly
            self.strategy_instance = self.strategy_input
            self.strategy_name = self.strategy_instance.name
        elif isinstance(self.strategy_input, str):
            # Check if it's a registered strategy name
            registered_strategies = await strategy_manager.list()
            
            if self.strategy_input in registered_strategies:
                # It's a registered strategy name
                self.strategy_instance = await strategy_manager.get(self.strategy_input)
                self.strategy_name = self.strategy_input
            else:
                # It's code string, need to register it
                logger.info(f"| 📝 Registering strategy from code...")
                strategy_cls = await self._load_strategy_from_code(self.strategy_input)
                
                # Register with a temporary name
                self._temp_strategy_name = f"backtest_strategy_{id(self)}"
                strategy_config = await strategy_manager.register(
                    strategy_cls,
                    config=self.strategy_config,
                    override=True
                )
                self.strategy_instance = await strategy_manager.get(strategy_config.name)
                self.strategy_name = strategy_config.name
                logger.info(f"| ✅ Strategy registered as: {self.strategy_name}")
        else:
            raise ValueError(f"Strategy must be a string (name or code) or Strategy instance, got {type(self.strategy_input)}")
    
    async def _load_strategy_from_code(self, code: str) -> type:
        """
        Load strategy class from code string.
        
        Args:
            code: Strategy code string
            
        Returns:
            Strategy class
        """
        from src.strategy.types import Strategy as StrategyBase
        
        # Extract class name from code
        class_name = dynamic_manager.extract_class_name_from_code(code)
        if not class_name:
            raise ValueError("Could not extract class name from strategy code")
        
        # Load the class
        strategy_cls = dynamic_manager.load_class(
            code,
            class_name=class_name,
            base_class=StrategyBase,
            context="strategy"
        )
        
        if strategy_cls is None:
            raise ValueError(f"Failed to load strategy class '{class_name}' from code")
        
        return strategy_cls
    
    async def run(self) -> BacktestResult:
        """
        Run the backtest.
        
        Returns:
            BacktestResult containing performance metrics and trading records
        """
        # Prepare strategy
        await self._prepare_strategy()
        
        # Reset environment
        state, info = self.environment.reset()
        
        # Initialize trading records
        trading_records = TradingRecords()
        
        # Initialize tracking variables
        initial_value = self.environment.initial_amount
        final_value = initial_value
        
        buy_count = 0
        sell_count = 0
        hold_count = 0
        
        # Run backtest loop (first iteration will execute strategy immediately after reset)
        while not self.environment.done:
            # Get current state data
            current_data = state.get("data")  # DataFrame from environment state
            
            # Call strategy to get signal
            try:
                strategy_output = await self.strategy_instance(current_data)
                signal = strategy_output.get("signal", 0)  # -1, 0, or 1
                position = strategy_output.get("position", 1.0)  # position size
                logger.info(f"| 📊 Strategy output: signal={signal}, position={position}")
            except Exception as e:
                logger.error(f"| ❌ Strategy execution error: {e}")
                signal = 0  # Default to hold on error
                position = 1.0
            
            # Convert signal to action: signal (-1, 0, 1) -> action (0, 1, 2)
            # signal: -1 (sell) -> action: 0 (SELL)
            # signal: 0 (hold) -> action: 1 (HOLD)
            # signal: 1 (buy) -> action: 2 (BUY)
            action = signal + 1
            logger.info(f"| 📊 Backtest: signal={signal} -> action={action}, position_ratio={position}")
            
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
            record_info = {
                "timestamp": step_info.get("timestamp"),
                "price": step_info.get("price"),
                "cash": step_info.get("cash"),
                "position": step_info.get("position"),
                "value": step_info.get("value"),
                "action": action_label,
                "action_label": action_label,
                "ret": step_info.get("ret", 0.0),
                "total_profit": step_info.get("total_profit", 0.0),
            }
            
            # Get price data from current state
            if current_data is not None and isinstance(current_data, pd.DataFrame) and len(current_data) > 0:
                last_row = current_data.iloc[-1]
                record_info.update({
                    "close": float(last_row.get("close", step_info.get("price", 0.0))),
                    "high": float(last_row.get("high", step_info.get("price", 0.0))),
                    "low": float(last_row.get("low", step_info.get("price", 0.0))),
                    "open": float(last_row.get("open", step_info.get("price", 0.0))),
                    "volume": float(last_row.get("volume", 0.0)),
                })
            else:
                price = step_info.get("price", 0.0)
                record_info.update({
                    "close": price,
                    "high": price,
                    "low": price,
                    "open": price,
                    "volume": 0.0,
                })
            
            trading_records.add(record_info)
            
            # Update state
            state = next_state
        
        # Get final metrics from last step info
        final_value = step_info.get("value", initial_value)
        total_return = step_info.get("total_return", 0.0)
        total_profit_pct = step_info.get("total_profit", 0.0)
        
        # Get strategy description
        strategy_description = self.strategy_instance.description if hasattr(self.strategy_instance, 'description') else ""
        
        # Clean up temporary strategy if registered from code
        if self._temp_strategy_name:
            try:
                await strategy_manager.unregister(self.strategy_name)
                logger.info(f"| 🧹 Cleaned up temporary strategy: {self.strategy_name}")
            except Exception as e:
                logger.warning(f"| ⚠️ Failed to clean up temporary strategy: {e}")
        
        # Convert trading records to DataFrame and then to list of dictionaries
        records_df = trading_records.to_dataframe()
        records_list = records_df.to_dict('records') if not records_df.empty else []
        
        # Calculate metrics from returns
        metrics_dict = await self._calculate_metrics(records_df)
        
        # Create result
        result = BacktestResult(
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
        rets = np.array(rets, dtype=float)
        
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
    
    async def get_summary(self, result: BacktestResult) -> str:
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
            Total Return: {result.total_return:.4f}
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

__all__ = ['Backtest', 'BacktestResult']

