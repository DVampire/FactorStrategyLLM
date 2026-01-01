"""
Strategy Mining Agent

This module provides an agent for automatically mining and optimizing trading strategies
using LLM to generate, analyze, and improve strategy code iteratively.
"""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field, ConfigDict
from jinja2 import Template

from src.model import model_manager
from src.message.types import HumanMessage, SystemMessage
from src.backtest.trading_backtest import TradingBacktest, TradingBacktestResult
from src.factor import factor_manager
from src.logger import logger
from src.utils import dedent
from src.registry import AGENT

class StrategyCodeResult(BaseModel):
    """Result of strategy mining."""
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    
    code: str = Field(description="The code of the strategy")
    reason: str = Field(description="The reason of the strategy")


class ImprovementSuggestion(BaseModel):
    """A single improvement suggestion."""
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    
    priority: int = Field(description="Priority of the improvement (1 is highest)")
    description: str = Field(description="Description of the improvement suggestion")


class StrategyAnalysisResult(BaseModel):
    """Result of strategy analysis."""
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    
    defects: List[str] = Field(description="List of identified defects")
    improvements: List[ImprovementSuggestion] = Field(description="List of improvement suggestions")
    analysis: str = Field(description="Overall analysis of the strategy's performance")


class OptimizedStrategyCodeResult(BaseModel):
    """Result of strategy code optimization."""
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    
    code: str = Field(description="The optimized strategy code")
    reason: str = Field(description="Explanation of the optimizations made")


class StrategyEvaluationResult(BaseModel):
    """Result of strategy evaluation for early stopping."""
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    
    should_stop: bool = Field(description="Whether optimization should stop (True if strategy meets quality criteria)")
    reason: str = Field(description="Reason for the stop/continue decision")
    quality_score: float = Field(description="Overall quality score of the strategy (0-1, higher is better)", default=0.0)

STRATEGY_CODE_EXAMPLE = """
from typing import List, Dict, Any
from pydantic import Field
import pandas as pd

from src.strategy.types import Strategy

class EMAStrategy(Strategy):
    \"\"\"Exponential Moving Average trading strategy.
    
    This strategy generates trading signals based on EMA crossover:
    - Buy signal (1): When short EMA crosses above long EMA (golden cross)
    - Sell signal (-1): When short EMA crosses below long EMA (death cross)
    - Hold signal (0): Otherwise
    \"\"\"
    
    name: str = Field(default="ema_strategy", description="The name of the strategy")
    description: str = Field(default="Exponential Moving Average trading strategy based on EMA crossover", description="The description of the strategy")
    factor_names: List[str] = Field(default=["ema_20", "ema_50"], description="The names of the factors")
    
    # Customizable parameters
    periods: List[int] = Field(default=[20, 50], description="The periods of the EMA")
    
    def __init__(self, periods: List[int] = [20, 50], **kwargs):
        \"\"\"
        Initialize EMA trading strategy.
        
        Args:
            periods: List of EMA periods. The first period is short EMA, the second is long EMA.
                     Default is [20, 50] (20-day short EMA, 50-day long EMA).
        \"\"\"
        super().__init__(**kwargs)
        if len(periods) < 2:
            raise ValueError("EMA strategy requires at least 2 periods (short and long EMA)")
        self.periods = periods
        self.factor_names = [f"ema_{period}" for period in periods]
    
    async def __call__(self, df: pd.DataFrame) -> Dict[str, Any]:
        \"\"\"Generate trading signal based on current day's EMA position.
        
        Args:
            df (pd.DataFrame): The input DataFrame with shape (d, features) containing:
                - d: Number of historical time steps (lookback window)
                - Price data: open, high, low, close, volume
                - EMA factors: ema_{short_period}, ema_{long_period} (must be pre-calculated)
                Strategy only uses the last row (current day) for decision making.
        
        Returns:
            Dict[str, Any]: The dictionary containing the strategy outputs:
                - signal: Side of the order (buy or sell), -1 for sell, 1 for buy, 0 for hold
                - position: Quantity of the order (default 1.0, can be customized)
        \"\"\"
        # Check if required EMA columns exist
        short_ema_name = f"ema_{self.periods[0]}"  # short EMA column name
        long_ema_name = f"ema_{self.periods[1]}"  # long EMA column name
        
        if short_ema_name not in df.columns:
            raise ValueError(f"Required column '{short_ema_name}' not found in DataFrame. Please calculate EMA factor first.")
        if long_ema_name not in df.columns:
            raise ValueError(f"Required column '{long_ema_name}' not found in DataFrame. Please calculate EMA factor first.")
        
        # Get the last row (current day) for decision making
        current_row = df.iloc[-1]
        short_ema_current = current_row[short_ema_name]
        long_ema_current = current_row[long_ema_name]
        
        # Generate signal based on current day's EMA position
        # Buy signal: short EMA > long EMA (bullish)
        # Sell signal: short EMA < long EMA (bearish)
        # Hold signal: short EMA == long EMA (neutral)
        if pd.isna(short_ema_current) or pd.isna(long_ema_current):
            signal = 0  # Hold if data is missing
        elif short_ema_current > long_ema_current:
            signal = 1  # Buy signal
        elif short_ema_current < long_ema_current:
            signal = -1  # Sell signal
        else:
            signal = 0  # Hold signal
        
        order: Dict[str, Any] = {
            "signal": signal,
            "position": 1.0
        }
        
        return order
"""

GENERATE_STRATEGY_CODE_SYSTEM_PROMPT = dedent("""
You are a quantitative trading strategy developer. Your task is to generate a Python strategy class based on the user's requirement.

## Available Factors
You MUST use factors from the factor manager. Here are all available factors:

{{ FACTORS_DESCRIPTION }}

## Strategy Code Format Requirements
You MUST strictly follow this format:

```python
{{ strategy_code_example }}
```

## Important Rules
1. The class MUST inherit from `Strategy` (imported from `src.strategy.types`)
2. The class MUST have `name`, `description`, and `factor_names` fields using `Field(default=...)`
3. The `__call__` method MUST be `async` and accept `df: pd.DataFrame` as the only parameter
4. The `__call__` method MUST return `Dict[str, Any]` containing:
   - `signal`: int (-1 for sell, 1 for buy, 0 for hold)
   - `position`: float (position size ratio, default 1.0)
5. The DataFrame `df` contains OHLCV data with columns: `open`, `high`, `low`, `close`, `volume`
6. The DataFrame `df` also contains factor columns specified in `factor_names` (these are pre-calculated)
7. You can access columns like `df["close"]`, `df["rsi_14"]`, etc.
8. Strategy typically uses the last row (current day) for decision making: `df.iloc[-1]`
9. The strategy should be meaningful and related to the task description
10. Make sure the code is syntactically correct and can be executed
11. You MUST use factors from the available factors list - do not create new factor calculations in the strategy code

## Output Format
You MUST return a JSON object with the following structure:
{
    "code": "The complete Python code for the strategy class (as a string, without markdown code blocks)",
    "reason": "A brief explanation of why this strategy design is appropriate for the task and how it works"
}

The code should be the pure Python code without any markdown formatting or explanations.
""")

ANALYZE_BACKTEST_RESULTS_SYSTEM_PROMPT = dedent("""
You are a quantitative trading strategy analyst. Your task is to analyze the backtest results of a strategy and identify defects and improvement opportunities.

## Analysis Task
Please analyze the strategy's performance and provide:
1. **Defects**: What are the problems with the current strategy? (e.g., low total return, high drawdown, too many trades, poor risk-adjusted returns, unstable performance, etc.)
2. **Improvement Suggestions**: Provide 1-3 specific, actionable improvement suggestions. Each suggestion should be concrete and implementable.

## Output Format
You MUST return a structured response with:
- defects: List of identified defects (strings)
- improvements: List of improvement suggestions, each with priority (1 is highest) and description
- analysis: Overall analysis of the strategy's performance (string)

Focus on actionable improvements that can be implemented in the strategy code.
""")

OPTIMIZE_STRATEGY_CODE_SYSTEM_PROMPT = dedent("""
You are a quantitative trading strategy developer. Your task is to optimize strategy code based on analysis and improvement suggestions.

## Available Factors
{{ FACTORS_DESCRIPTION }}

## Important Rules
1. Keep the same class structure and format
2. Use factors from the available factors list - do not create new factor calculations
3. Maintain the same interface (async __call__ method, return Dict with signal and position)
4. Make concrete improvements based on the suggestions
5. Ensure the code is syntactically correct

## Output Format
You MUST return a structured response with:
- code: The optimized Python code for the strategy class (as a string, without markdown code blocks)
- reason: Explanation of the optimizations made and why they address the identified defects

The code should be the pure Python code without any markdown formatting or explanations.
""")

EVALUATE_STRATEGY_SYSTEM_PROMPT = dedent("""
You are a quantitative trading strategy evaluator. Your task is to evaluate whether a strategy has reached sufficient quality and optimization should stop early.

## Evaluation Criteria
Consider the following factors when evaluating:
1. **Total Return**: Should be positive and meaningful (> 5% annualized)
2. **Risk-Adjusted Returns**: SR (Sharpe Ratio) should be positive (> 0.5) and SOR (Sortino Ratio) should be positive (> 0.5)
3. **Drawdown**: MDD (Maximum Drawdown) should be reasonable (< 30%)
4. **Trading Frequency**: Should have reasonable number of trades (not too few, not too many)
5. **Stability**: Performance metrics should be consistent and stable
6. **Improvement Potential**: If recent improvements are minimal or no significant defects remain, it may be time to stop

## Decision Guidelines
- **Stop (should_stop = True)**: Strategy shows good performance (positive return, SR > 0.5, reasonable MDD) with stable metrics and no critical defects
- **Continue (should_stop = False)**: Strategy has negative return, low SR, high MDD, or significant defects that need addressing

## Output Format
You MUST return a structured response with:
- should_stop: Boolean indicating whether optimization should stop (True if strategy meets quality criteria)
- reason: Detailed explanation of why you recommend stopping or continuing
- quality_score: Overall quality score from 0.0 to 1.0 (higher is better), considering return, SR, MDD, and stability

Be conservative: only recommend stopping if the strategy truly meets quality standards.
""")


@AGENT.register_module(force=True)
class StrategyMiningAgent(BaseModel):
    """
    Agent for automatically mining and optimizing trading strategies.
    
    The agent follows an iterative process:
    1. Generate initial strategy code based on user task
    2. Run backtest and analyze metrics (total return, SR, MDD, etc.)
    3. LLM analyzes defects and suggests improvements
    4. Optimize strategy code based on suggestions
    5. Repeat until max iterations or convergence
    """
    
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    
    # Core components
    backtest: Optional[TradingBacktest] = Field(default=None, description="Trading backtest instance")
    model_name: str = Field(default="openrouter/gemini-3-flash-preview", description="LLM model name to use")
    
    # Configuration
    max_iterations: int = Field(default=5, description="Maximum number of optimization iterations")
    
    def __init__(self, 
                 backtest: Optional[TradingBacktest] = None,
                 model_name: str = "openrouter/gemini-3-flash-preview",
                 max_iterations: int = 5,
                 **kwargs):
        # Extract backtest from kwargs if not provided as positional argument
        if backtest is None and "backtest" in kwargs:
            backtest = kwargs.pop("backtest")
        
        super().__init__(backtest=backtest, model_name=model_name, max_iterations=max_iterations, **kwargs)
        
        # Validate that backtest is provided
        if self.backtest is None:
            raise ValueError("backtest is required but not provided")
    
    async def _get_factors_description(self) -> str:
        """
        Get available factors description from factor manager contract.
        
        Returns:
            str: Factor contract content describing all available factors
        """
        try:
            contract = await factor_manager.get_contract()
            return contract if contract else "No factors available. Please initialize factor manager first."
        except Exception as e:
            logger.warning(f"| ⚠️ Failed to load factor contract: {e}")
            return "Failed to load factor contract. Please ensure factor manager is initialized."
    
    async def generate_strategy_code(self, task: str) -> StrategyCodeResult:
        """
        Generate initial strategy code based on user task.
        
        Args:
            task: User's task description for the strategy
            
        Returns:
            StrategyCodeResult containing the generated strategy code and reason
        """
        # Get available factors description
        factors_description = await self._get_factors_description()
        
        # System prompt with factors, example, and output format
        template = Template(GENERATE_STRATEGY_CODE_SYSTEM_PROMPT)
        system_prompt = template.render(
            FACTORS_DESCRIPTION=factors_description,
            strategy_code_example=STRATEGY_CODE_EXAMPLE
        )
        
        # User prompt with task description
        user_prompt = dedent(f"""## Task Description
            
            {task}
            
            Please generate a strategy class based on the task description above. Return the result as a JSON object with "code" and "reason" fields."""
        )

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        logger.info(f"| 🤖 Generating initial strategy code for task: {task}")
        response = await model_manager(self.model_name, messages=messages, response_format=StrategyCodeResult)
        
        if response.success:
            strategy_code_result = response.extra.parsed_model
            logger.info(f"| ✅ Generated initial strategy code (length: {len(strategy_code_result.code)})")
            logger.info(f"| 💡 Reason: {strategy_code_result.reason}")
            return strategy_code_result
        else:
            raise ValueError(f"Failed to generate strategy code: {response.message}")
    
    async def analyze_backtest_results(self, result: TradingBacktestResult, iteration: int) -> StrategyAnalysisResult:
        """
        Analyze backtest results and identify defects/improvements.
        
        Args:
            result: TradingBacktestResult from backtest
            iteration: Current iteration number
            
        Returns:
            StrategyAnalysisResult containing analysis and improvement suggestions
        """
        # Format metrics for display
        metrics_str = ""
        for metric_name, value in result.metrics.items():
            if value is not None:
                metrics_str += f"  {metric_name}: {value:.4f}\n"
        
        # System prompt
        system_prompt = ANALYZE_BACKTEST_RESULTS_SYSTEM_PROMPT
        
        # User prompt with strategy information and metrics
        user_prompt = dedent(f"""## Strategy Information
            - Strategy Name: {result.strategy_name}
            - Strategy Description: {result.strategy_description}
            
            ## Backtest Metrics
            - Initial Value: ${result.initial_value:,.2f}
            - Final Value: ${result.final_value:,.2f}
            - Total Return: {result.total_return:.4f}
            - Total Profit: {result.total_profit_pct:.2f}%
            - Total Trades: {result.total_trades}
            - Buy Trades: {result.buy_trades}
            - Sell Trades: {result.sell_trades}
            - Hold Trades: {result.hold_trades}
            
            ## Performance Metrics
            {metrics_str}
            
            Please analyze the strategy's performance and provide defects, improvements, and overall analysis.""")
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        logger.info(f"| 🔍 Analyzing backtest results (iteration {iteration})")
        response = await model_manager(self.model_name, messages=messages, response_format=StrategyAnalysisResult)
        
        if response.success:
            analysis_result = response.extra.parsed_model
            logger.info(f"| ✅ Analysis complete: {len(analysis_result.improvements)} improvement suggestions")
            logger.info(f"| 📝 Defects: {len(analysis_result.defects)}")
            return analysis_result
        else:
            raise ValueError(f"Failed to analyze backtest results: {response.message}")
    
    async def evaluate_strategy(self, result: TradingBacktestResult, iteration: int) -> StrategyEvaluationResult:
        """
        Evaluate whether the strategy has reached sufficient quality and optimization should stop.
        
        Args:
            result: TradingBacktestResult from backtest
            iteration: Current iteration number
            
        Returns:
            StrategyEvaluationResult containing evaluation decision and reason
        """
        # Format metrics for display
        metrics_str = ""
        for metric_name, value in result.metrics.items():
            if value is not None:
                metrics_str += f"  {metric_name}: {value:.4f}\n"
        
        # System prompt
        system_prompt = EVALUATE_STRATEGY_SYSTEM_PROMPT
        
        # User prompt with strategy information and metrics
        user_prompt = dedent(f"""## Strategy Information
            - Strategy Name: {result.strategy_name}
            - Strategy Description: {result.strategy_description}
            - Total Return: {result.total_return:.4f}
            - Total Profit: {result.total_profit_pct:.2f}%
            - Total Trades: {result.total_trades}
            - Current Iteration: {iteration}
            
            ## Backtest Metrics
            - Initial Value: ${result.initial_value:,.2f}
            - Final Value: ${result.final_value:,.2f}
            
            ## Performance Metrics
            {metrics_str}
            
            Please evaluate whether this strategy has reached sufficient quality and optimization should stop early. Consider total return, SR, MDD, trading frequency, and stability.""")
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        logger.info(f"| 🔍 Evaluating strategy quality (iteration {iteration})")
        response = await model_manager(self.model_name, messages=messages, response_format=StrategyEvaluationResult)
        
        if response.success:
            evaluation_result = response.extra.parsed_model
            logger.info(f"| ✅ Evaluation complete: should_stop={evaluation_result.should_stop}, quality_score={evaluation_result.quality_score:.3f}")
            logger.info(f"| 💡 Reason: {evaluation_result.reason}")
            return evaluation_result
        else:
            raise ValueError(f"Failed to evaluate strategy: {response.message}")
    
    async def optimize_strategy_code(self, current_code: str, analysis: StrategyAnalysisResult, iteration: int) -> OptimizedStrategyCodeResult:
        """
        Optimize strategy code based on analysis and improvement suggestions.
        
        Args:
            current_code: Current strategy code
            analysis: Analysis result from analyze_backtest_results
            iteration: Current iteration number
            
        Returns:
            OptimizedStrategyCodeResult containing the optimized code and reason
        """
        improvements_str = "\n".join([
            f"{i+1}. Priority {imp.priority}: {imp.description}"
            for i, imp in enumerate(analysis.improvements)
        ])
        
        defects_str = "\n".join([f"- {d}" for d in analysis.defects])
        
        # Get available factors description
        factors_description = await self._get_factors_description()
        
        # System prompt with factors
        template = Template(OPTIMIZE_STRATEGY_CODE_SYSTEM_PROMPT)
        system_prompt = template.render(
            FACTORS_DESCRIPTION=factors_description
        )
        
        # User prompt with current code, defects, improvements, and analysis
        user_prompt = dedent(f"""## Current Strategy Code
            ```python
            {current_code}
            ```
            
            ## Identified Defects
            {defects_str}
            
            ## Improvement Suggestions
            {improvements_str}
            
            ## Analysis Summary
            {analysis.analysis}
            
            Please optimize the strategy code to address the defects and implement the improvement suggestions.""")
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        logger.info(f"| 🔧 Optimizing strategy code (iteration {iteration})")
        response = await model_manager(self.model_name, messages=messages, response_format=OptimizedStrategyCodeResult)
        
        if response.success:
            optimized_result = response.extra.parsed_model
            logger.info(f"| ✅ Optimized strategy code (length: {len(optimized_result.code)})")
            logger.info(f"| 💡 Optimization reason: {optimized_result.reason}")
            return optimized_result
        else:
            raise ValueError(f"Failed to optimize strategy code: {response.message}")
    
    async def run(self, task: str) -> Dict[str, Any]:
        """
        Main method to mine and optimize a strategy iteratively.
        
        Args:
            task: User's task description for the strategy
            
        Returns:
            Dict containing:
                - final_code: Final optimized strategy code
                - history: List of iteration results (code, metrics, analysis)
                - final_result: Final TradingBacktestResult
        """
        logger.info(f"| 🚀 Starting strategy mining process for task: {task}")
        logger.info(f"| 📊 Max iterations: {self.max_iterations}")
        
        history = []
        current_code = None
        
        # Step 1: Generate initial strategy code
        try:
            strategy_result = await self.generate_strategy_code(task)
            current_code = strategy_result.code
            logger.info(f"| ✅ Step 1: Initial strategy code generated")
            logger.info(f"| 💡 Design reason: {strategy_result.reason}")
        except Exception as e:
            logger.error(f"| ❌ Step 1 failed: {e}")
            raise
        
        # Iterative optimization loop
        for iteration in range(1, self.max_iterations + 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"| 🔄 Iteration {iteration}/{self.max_iterations}")
            logger.info(f"{'='*60}")
            
            # Step 2: Run backtest
            try:
                logger.info(f"| 📊 Running backtest...")
                result = await self.backtest.run(code=current_code)
                logger.info(f"| ✅ Backtest completed")
                
                # Get summary
                summary = await self.backtest.get_summary(result)
                logger.info(f"\n{summary}")
                
            except Exception as e:
                logger.error(f"| ❌ Backtest failed: {e}")
                history.append({
                    "iteration": iteration,
                    "code": current_code,
                    "error": str(e),
                    "result": None,
                    "analysis": None
                })
                break
            
            # Step 3: Analyze results
            try:
                analysis = await self.analyze_backtest_results(result, iteration)
                logger.info(f"| ✅ Analysis completed")
                logger.info(f"| 📝 Defects: {len(analysis.defects)}")
                logger.info(f"| 💡 Improvements: {len(analysis.improvements)}")
                
            except Exception as e:
                logger.error(f"| ❌ Analysis failed: {e}")
                history.append({
                    "iteration": iteration,
                    "code": current_code,
                    "result": result,
                    "analysis": None,
                    "error": str(e)
                })
                break
            
            # Step 3.5: Evaluate strategy quality for early stopping
            evaluation = None
            try:
                evaluation = await self.evaluate_strategy(result, iteration)
                if evaluation.should_stop:
                    logger.info(f"| 🎯 Strategy quality evaluation: STOP (quality_score={evaluation.quality_score:.3f})")
                    logger.info(f"| 💡 Reason: {evaluation.reason}")
                    
                    # Store iteration history with evaluation and break
                    history.append({
                        "iteration": iteration,
                        "code": current_code,
                        "result": result,
                        "analysis": analysis,
                        "evaluation": evaluation
                    })
                    break
                else:
                    logger.info(f"| 🔄 Strategy quality evaluation: CONTINUE (quality_score={evaluation.quality_score:.3f})")
                    logger.info(f"| 💡 Reason: {evaluation.reason}")
            except Exception as e:
                logger.warning(f"| ⚠️ Evaluation failed: {e}, continuing optimization")
                # Continue even if evaluation fails
            
            # Store iteration history (only if we're continuing)
            history.append({
                "iteration": iteration,
                "code": current_code,
                "result": result,
                "analysis": analysis,
                "evaluation": evaluation
            })
            
            # Check if we should continue (e.g., if performance is good enough or no improvements suggested)
            if iteration >= self.max_iterations:
                logger.info(f"| ✅ Reached max iterations ({self.max_iterations})")
                break
            
            # Step 4: Optimize code
            try:
                optimized_result = await self.optimize_strategy_code(current_code, analysis, iteration)
                current_code = optimized_result.code
                logger.info(f"| ✅ Code optimized for next iteration")
                logger.info(f"| 💡 Optimization reason: {optimized_result.reason}")
            except Exception as e:
                logger.error(f"| ❌ Optimization failed: {e}")
                break
        
        # Final result
        final_result = history[-1]["result"] if history and history[-1].get("result") else None
        
        logger.info(f"\n{'='*60}")
        logger.info(f"| 🎉 Strategy mining completed!")
        logger.info(f"| 📊 Total iterations: {len(history)}")
        logger.info(f"{'='*60}")
        
        return {
            "final_code": current_code,
            "history": history,
            "final_result": final_result
        }


__all__ = ['StrategyMiningAgent']

