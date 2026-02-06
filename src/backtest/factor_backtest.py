"""
Factor Backtest Module

This module provides a backtest class for testing factors
on historical data using the factor environment.
"""

from typing import Any, Dict, Optional
import pandas as pd
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.factor.server import factor_manager
from src.logger import logger
from src.registry import BACKTEST


class FactorBacktestResult(BaseModel):
    """Factor backtest result data structure."""
    
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    
    # Factor information
    factor_name: str = Field(description="Name of the factor")
    factor_description: str = Field(description="Description of the factor")
    
    # Factor values DataFrame
    factor_values: pd.DataFrame = Field(description="DataFrame containing factor values")
    
    # Metrics for each return period
    metrics: Dict[str, Dict[str, float]] = Field(
        default_factory=dict,
        description="Dictionary of metrics for each return period (e.g., {'ret_1': {'IC': 0.1, 'RankIC': 0.15}})"
    )
    
    # Summary statistics
    num_samples: int = Field(default=0, description="Number of valid samples")
    num_nan: int = Field(default=0, description="Number of NaN values in factor")
    
    # Error handling
    success: bool = Field(default=True, description="Whether the backtest ran successfully")
    error_message: str = Field(default="", description="Error message if the backtest failed")


@BACKTEST.register_module(force=True)
class FactorBacktest(BaseModel):
    """
    Backtest class for testing factors.
    
    This class runs a factor on a factor environment and calculates
    metrics (IC, RankIC, RankICIR) for each return period.
    
    Attributes:
        environment: FactorEnvironment instance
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
        Initialize the FactorBacktest.
        
        Args:
            environment: FactorEnvironment instance
            metric_functions: Optional dictionary of metric functions to use
        """
        super().__init__(**kwargs)
        
        self.environment = environment
        self.metric_functions = metric_functions
        self.symbol = environment.symbol
        self.level = environment.level
        self.symbol_info = environment.symbol_info
        self.return_periods = environment.return_periods
        self.return_columns = environment.return_columns
    
    async def _prepare_factor(self, name: Optional[str] = None, code: Optional[str] = None):
        """
        Prepare factor instance from name or code.
        
        If name is provided, get factor from factor_manager.
        If name is not found and code is provided, register factor from code first.
        
        Args:
            name: Factor name (type) to get from factor_manager
            code: Factor code string to register if name is not found
            
        Returns:
            Factor instance
        """
        if name:
            # Try to get factor by name
            try:
                factor_instance = await factor_manager.get(name)
                if factor_instance is not None:
                    logger.info(f"| ✅ Factor found by name: {name}")
                    return factor_instance, name
            except Exception as e:
                logger.warning(f"| ⚠️ Factor '{name}' not found: {e}")
        
        # If name not found and code is provided, register from code
        if code:
            logger.info(f"| 📝 Registering factor from code...")
            try:
                factor_config = await factor_manager.register(code, config={}, override=True)
                factor_instance = await factor_manager.get(factor_config.type)
                logger.info(f"| ✅ Factor registered and loaded: {factor_config.type}")
                return factor_instance, factor_config.type
            except Exception as e:
                raise ValueError(f"Failed to register factor from code: {e}")
        
        # Neither name nor code provided, or both failed
        if name:
            raise ValueError(f"Factor '{name}' not found and no code provided to register")
        else:
            raise ValueError("Either factor name or code must be provided")
    
    async def run(self, 
                  name: Optional[str] = None,
                  code: Optional[str] = None
                  ) -> FactorBacktestResult:
        """
        Run the factor backtest.
        
        Args:
            name: Factor name (type) to get from factor_manager. If not found and code is provided, will register from code.
            code: Factor code string to register if name is not found or not provided.
            
        Returns:
            FactorBacktestResult containing factor values and metrics
            
        Raises:
            ValueError: If neither name nor code is provided, or if factor cannot be loaded
        """
        # Prepare factor
        self.factor_instance, self.factor_name = await self._prepare_factor(name=name, code=code)
        
        # Reset environment to get data
        state, info = self.environment.reset()
        
        # Get OHLCV DataFrame from environment
        df = state
        
        # Calculate factor values
        try:
            logger.info(f"| 📊 Calculating factor values...")
            factor_result = await self.factor_instance(df)
            
            # Ensure factor_result is a DataFrame
            if isinstance(factor_result, pd.Series):
                factor_result = factor_result.to_frame()
            elif not isinstance(factor_result, pd.DataFrame):
                raise ValueError(f"Factor must return DataFrame or Series, got {type(factor_result)}")
            
            # Get factor column names
            factor_columns = list(factor_result.columns)
            if len(factor_columns) == 0:
                raise ValueError("Factor returned empty DataFrame")
            
            # Merge factor values with original DataFrame
            # Use index alignment to ensure proper matching
            # Reindex factor_result to match df.index (handles index mismatch)
            factor_df = factor_result.reindex(df.index)
            
            logger.info(f"| ✅ Factor values calculated: {factor_columns}")
            logger.info(f"| 📊 Factor DataFrame shape: {factor_df.shape}, Return columns: {[f'ret_{p}' for p in self.return_periods]}")
            
        except Exception as e:
            logger.error(f"| ❌ Factor calculation error: {e}")
            return FactorBacktestResult(
                factor_name=self.factor_name or name or "unknown",
                factor_description="",
                factor_values=pd.DataFrame(),
                metrics={},
                success=False,
                error_message=str(e),
            )
        
        # Calculate metrics for each return period
        metrics_dict = {}
        
        for period in self.return_periods:
            ret_col = f'ret_{period}'
            if ret_col not in df.columns:
                logger.warning(f"| ⚠️ Return column {ret_col} not found, skipping")
                continue
            
            period_metrics = await self._calculate_metrics(
                factor_df=factor_df,
                returns=df[ret_col],
                period=period
            )
            metrics_dict[ret_col] = period_metrics
        
        # Get factor description
        factor_description = getattr(self.factor_instance, 'description', '')
        
        # Calculate summary statistics
        num_samples = len(factor_df.dropna())
        num_nan = factor_df.isna().sum().sum()
        
        # Create result
        result = FactorBacktestResult(
            factor_name=self.factor_name,
            factor_description=factor_description,
            factor_values=factor_df,
            metrics=metrics_dict,
            num_samples=num_samples,
            num_nan=num_nan
        )
        
        return result
    
    async def _calculate_metrics(
        self,
        factor_df: pd.DataFrame,
        returns: pd.Series,
        period: int
    ) -> Dict[str, float]:
        """
        Calculate metrics (IC, RankIC, RankICIR) for factor values vs returns.
        
        Args:
            factor_df: DataFrame containing factor values
            returns: Series containing returns (ret_1, ret_5, ret_10, etc.)
            period: Return period (for logging)
            
        Returns:
            Dictionary of metric names and values
        """
        metrics_dict = {}
        
        # Use provided metric_functions or initialize default ones
        if self.metric_functions is None:
            # Initialize default metric functions
            from src.metric import IC, RANKIC, RANKICIR
            
            metric_functions = {
                'ic': IC(),
                'rankic': RANKIC(),
                'rankicir': RANKICIR(),
            }
        else:
            # Normalize keys to lowercase for consistent lookup
            metric_functions = {k.lower(): v for k, v in self.metric_functions.items()}
        
        # Calculate metrics for each factor column
        rankic_time_series = {}  # Store RankIC time series for RankICIR calculation
        
        for factor_col in factor_df.columns:
            # Use pandas Series to ensure index alignment
            factor_series = factor_df[factor_col]
            return_series = returns
            
            # Align indices using pandas (handles index mismatch automatically)
            aligned = pd.DataFrame({
                'factor': factor_series,
                'return': return_series
            })
            
            # Remove NaN and inf values
            valid_mask = ~(aligned['factor'].isna() | aligned['return'].isna() | 
                          np.isinf(aligned['factor']) | np.isinf(aligned['return']))
            
            if valid_mask.sum() < 2:
                logger.warning(f"| ⚠️ Not enough valid data for {factor_col} vs ret_{period}: {valid_mask.sum()} valid points")
                continue
            
            factor_clean = aligned.loc[valid_mask, 'factor'].values
            return_clean = aligned.loc[valid_mask, 'return'].values
            
            logger.info(f"| 📊 Calculating metrics for {factor_col} vs ret_{period}: {len(factor_clean)} valid points")
            
            # Calculate IC (Pearson correlation) - overall IC
            ic_func = metric_functions.get('ic')
            if ic_func is not None:
                try:
                    ic = ic_func(return_clean, factor_clean)
                    if not np.isnan(ic) and not np.isinf(ic):
                        metrics_dict[f'{factor_col}_ic'] = float(ic)
                        logger.info(f"| ✅ IC for {factor_col} vs ret_{period}: {ic:.4f}")
                except Exception as e:
                    logger.warning(f"| ⚠️ Failed to calculate IC for {factor_col}: {e}")
            
            # Calculate RankIC - overall RankIC
            rankic_func = metric_functions.get('rankic')
            if rankic_func is None:
                # Fallback to default if not provided
                from src.metric import RANKIC
                rankic_func = RANKIC()
            
            try:
                rankic = rankic_func(return_clean, factor_clean)
                if not np.isnan(rankic) and not np.isinf(rankic):
                    metrics_dict[f'{factor_col}_rankic'] = float(rankic)
                    logger.info(f"| ✅ RankIC for {factor_col} vs ret_{period}: {rankic:.4f}")
            except Exception as e:
                logger.warning(f"| ⚠️ Failed to calculate RankIC for {factor_col}: {e}")
            
            # Calculate RankIC time series for RankICIR (use the same rankic_func)
            # RankICIR = mean(RankIC) / std(RankIC), requires a time series of RankIC values
            # 
            # For single-asset time series, we use a rolling window approach:
            # - Calculate RankIC over rolling windows to get a time series
            # - This measures the stability of factor's predictive power over time
            # - A higher RankICIR indicates more stable and consistent factor performance
            #
            # Note: In multi-asset scenarios, RankIC would be calculated cross-sectionally
            # at each time point, which is more meaningful. For single asset, rolling window
            # provides a proxy measure of factor stability.
            rankicir_func = metric_functions.get('rankicir')
            if rankicir_func is not None:
                try:
                    # Use adaptive window size: at least 20 periods or 1/4 of available data
                    # This ensures we have enough data points for meaningful RankIC calculation
                    window_size = max(5, min(20, len(factor_clean) // 4))
                    
                    if len(factor_clean) >= window_size * 2:  # Need at least 2 windows
                        rankic_ts = []
                        # Use the rankic_func from above (already defined)
                        
                        # Calculate RankIC for each rolling window
                        # This creates a time series showing how RankIC evolves over time
                        for i in range(window_size, len(factor_clean)):
                            window_factor = factor_clean[i-window_size:i]
                            window_return = return_clean[i-window_size:i]
                            
                            # Need at least 2 valid points for RankIC calculation
                            if len(window_factor) >= 2:
                                try:
                                    rankic_val = rankic_func(window_return, window_factor)
                                    if not (np.isnan(rankic_val) or np.isinf(rankic_val)):
                                        rankic_ts.append(rankic_val)
                                except Exception as e:
                                    # Skip this window if calculation fails
                                    pass
                        
                        if len(rankic_ts) > 0:
                            rankic_time_series[factor_col] = np.array(rankic_ts)
                    else:
                        logger.warning(
                            f"| ⚠️ Not enough data for RankICIR calculation: "
                            f"need at least {window_size * 2} points, got {len(factor_clean)}"
                        )
                except Exception as e:
                    logger.warning(f"| ⚠️ Failed to calculate RankIC time series for {factor_col}: {e}")
        
        # Calculate RankICIR for each factor column (using time series of RankIC)
        rankicir_func_final = metric_functions.get('rankicir')
        if rankicir_func_final is not None:
            for factor_col, rankic_ts in rankic_time_series.items():
                if len(rankic_ts) > 0:
                    try:
                        rankicir = rankicir_func_final(rankic_ts)
                        if not np.isnan(rankicir) and not np.isinf(rankicir):
                            metrics_dict[f'{factor_col}_rankicir'] = float(rankicir)
                            logger.info(f"| ✅ RankICIR for {factor_col} vs ret_{period}: {rankicir:.4f}")
                    except Exception as e:
                        logger.warning(f"| ⚠️ Failed to calculate RankICIR for {factor_col}: {e}")
        
        return metrics_dict
    
    async def get_summary(self, result: FactorBacktestResult) -> str:
        """
        Get a formatted summary of factor backtest results.
        
        Args:
            result: FactorBacktestResult instance
            
        Returns:
            Formatted summary string
        """
        from src.utils import dedent
        
        # Format metrics
        metrics_str = await self._format_metrics(result.metrics)
        
        summary = dedent(f"""
            {'=' * 60}
            Factor Backtest Summary
            {'=' * 60}
            Factor: {result.factor_name}
            Description: {result.factor_description}

            Statistics:
            Valid Samples: {result.num_samples}
            NaN Values: {result.num_nan}
            Factor Columns: {list(result.factor_values.columns)}

            Metrics by Return Period:
            {metrics_str}

            {'=' * 60}
        """)
        return summary
    
    async def _format_metrics(self, metrics: Dict[str, Dict[str, float]]) -> str:
        """
        Format metrics dictionary for display in summary.
        
        Args:
            metrics: Dictionary of metrics for each return period
            
        Returns:
            Formatted string of metrics
        """
        if not metrics:
            return "No metrics calculated"
        
        lines = []
        for ret_col, period_metrics in sorted(metrics.items()):
            lines.append(f"            {ret_col}:")
            for metric_name, value in sorted(period_metrics.items()):
                if value is not None and not np.isnan(value) and not np.isinf(value):
                    lines.append(f"                {metric_name}: {value:.4f}")
                else:
                    lines.append(f"                {metric_name}: N/A")
            lines.append("")
        
        return "\n".join(lines)

__all__ = ['FactorBacktest', 'FactorBacktestResult']

