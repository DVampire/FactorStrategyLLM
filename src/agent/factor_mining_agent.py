"""
Factor Mining Agent

This module provides an agent for automatically mining and optimizing factors
using LLM to generate, analyze, and improve factor code iteratively.
"""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field, ConfigDict
from jinja2 import Template

from src.model import model_manager
from src.message.types import HumanMessage, SystemMessage
from src.backtest.factor_backtest import FactorBacktest, FactorBacktestResult
from src.operator.ops import OPERATORS_DESCRIPTION
from src.logger import logger
from src.utils import dedent
from src.registry import AGENT

class FactorCodeResult(BaseModel):
    """Result of factor mining."""
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    
    code: str = Field(description="The code of the factor")
    reason: str = Field(description="The reason of the factor")


class ImprovementSuggestion(BaseModel):
    """A single improvement suggestion."""
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    
    priority: int = Field(description="Priority of the improvement (1 is highest)")
    description: str = Field(description="Description of the improvement suggestion")


class FactorAnalysisResult(BaseModel):
    """Result of factor analysis."""
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    
    defects: List[str] = Field(description="List of identified defects")
    improvements: List[ImprovementSuggestion] = Field(description="List of improvement suggestions")
    analysis: str = Field(description="Overall analysis of the factor's performance")


class OptimizedFactorCodeResult(BaseModel):
    """Result of factor code optimization."""
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    
    code: str = Field(description="The optimized factor code")
    reason: str = Field(description="Explanation of the optimizations made")


class FactorEvaluationResult(BaseModel):
    """Result of factor evaluation for early stopping."""
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    
    should_stop: bool = Field(description="Whether optimization should stop (True if factor meets quality criteria)")
    reason: str = Field(description="Reason for the stop/continue decision")
    quality_score: float = Field(description="Overall quality score of the factor (0-1, higher is better)", default=0.0)

FACTOR_CODE_EXAMPLE = """
import pandas as pd
from pydantic import Field
from typing import List

from src.operator import ts_mean, delta, abs, divide, add
from src.factor.types import Factor

class RSI(Factor):
    \"\"\"Relative Strength Index (RSI) factor.\"\"\"
    
    type: str = Field(default="rsi", description="The type of the factor")
    expression: str = Field(default="rsi = 100 - 100 / (1 + rs), rs = ts_mean(gain, period) / ts_mean(loss, period)", description="The expression of the factor")
    description: str = Field(default="Relative Strength Index (RSI) indicator", description="The description of the factor")
    names: List[str] = Field(default=["rsi"], description="The returned names of the factors")
    
    def __init__(self, periods: List[int] = [14], **kwargs):
        super().__init__(**kwargs)
        self.periods = periods
        self.names = [f"rsi_{period}" for period in periods]

    async def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        \"\"\"
        Calculate the Relative Strength Index (RSI) indicator.
        
        Args:
            df (pd.DataFrame): The input DataFrame containing the price data
        
        Returns:
            pd.DataFrame: The DataFrame containing the RSI indicator
        \"\"\"
        
        for period in self.periods:
            # Calculate price change
            delta_price = delta(df["close"], 1)
            
            # Separate gains and losses
            gain = delta_price.copy()
            loss = delta_price.copy()
            gain[gain < 0] = 0
            loss[loss > 0] = 0
            loss = abs(loss)
            
            # Calculate average gain and loss
            avg_gain = ts_mean(gain, period)
            avg_loss = ts_mean(loss, period)
            
            # Calculate RS and RSI
            rs = divide(avg_gain, avg_loss)
            rsi = 100 - divide(100, add(rs, 1))
            
            df[f"rsi_{period}"] = rsi
        
        return df[self.names]
"""

GENERATE_FACTOR_CODE_SYSTEM_PROMPT = dedent("""
You are a quantitative factor developer. Your task is to generate a Python factor class based on the user's requirement.

## Available Operators
You MUST use operators from src.operator. Here are all available operators:

{{ OPERATORS_DESCRIPTION }}

## Factor Code Format Requirements
You MUST strictly follow this format:

```python
{{ factor_code_example }}
```

## Important Rules
1. The class MUST inherit from `Factor` (imported from `src.factor.types`)
2. The class MUST have `type`, `expression`, `description`, and `names` fields using `Field(default=...)`
3. The `__call__` method MUST be `async` and accept `df: pd.DataFrame` as the only parameter
4. The `__call__` method MUST return `pd.DataFrame` containing only the factor columns specified in `names`
5. You MUST use operators from `src.operator` (e.g., `ts_mean`, `delta`, `abs`, `divide`, etc.)
6. The DataFrame `df` contains OHLCV data with columns: `open`, `high`, `low`, `close`, `volume`
7. You can access columns like `df["close"]`, `df["high"]`, etc.
8. The factor should be meaningful and related to the task description
9. Make sure the code is syntactically correct and can be executed

## Output Format
You MUST return a JSON object with the following structure:
{
    "code": "The complete Python code for the factor class (as a string, without markdown code blocks)",
    "reason": "A brief explanation of why this factor design is appropriate for the task and how it works"
}

The code should be the pure Python code without any markdown formatting or explanations.
""")

ANALYZE_BACKTEST_RESULTS_SYSTEM_PROMPT = dedent("""
You are a quantitative factor analyst. Your task is to analyze the backtest results of a factor and identify defects and improvement opportunities.

## Return Periods Explanation
The backtest metrics are organized by return periods (e.g., ret_1, ret_5, ret_10, etc.):
- **ret_n**: Forward return over n periods, where n is the time horizon (e.g., ret_1 = 1-period ahead return, ret_5 = 5-period ahead return, ret_10 = 10-period ahead return)
- These represent different time scales for evaluating the factor's predictive power
- A factor may perform well at short horizons but poorly at longer horizons, or vice versa

## Analysis Task
Please analyze the factor's performance and provide:
1. **Defects**: What are the problems with the current factor? (e.g., low IC, unstable RankICIR, too many NaN values, performance varies significantly across different return periods, etc.)
2. **Improvement Suggestions**: Provide 1-3 specific, actionable improvement suggestions. Each suggestion should be concrete and implementable.

## Output Format
You MUST return a structured response with:
- defects: List of identified defects (strings)
- improvements: List of improvement suggestions, each with priority (1 is highest) and description
- analysis: Overall analysis of the factor's performance (string)

Focus on actionable improvements that can be implemented in the factor code.
""")

OPTIMIZE_FACTOR_CODE_SYSTEM_PROMPT = dedent("""
You are a quantitative factor developer. Your task is to optimize factor code based on analysis and improvement suggestions.

## Important Rules
1. Keep the same class structure and format
2. Use operators from `src.operator` (do not use pandas/numpy functions directly for time series operations)
3. Maintain the same interface (async __call__ method, return DataFrame with factor columns)
4. Make concrete improvements based on the suggestions
5. Ensure the code is syntactically correct

## Available Operators
{{ OPERATORS_DESCRIPTION }}

## Output Format
You MUST return a structured response with:
- code: The optimized Python code for the factor class (as a string, without markdown code blocks)
- reason: Explanation of the optimizations made and why they address the identified defects

The code should be the pure Python code without any markdown formatting or explanations.
""")

EVALUATE_FACTOR_SYSTEM_PROMPT = dedent("""
You are a quantitative factor evaluator. Your task is to evaluate whether a factor has reached sufficient quality and optimization should stop early.

## Evaluation Criteria
Consider the following factors when evaluating:
1. **IC (Information Coefficient)**: Should be consistently positive (> 0.05) across multiple return periods
2. **RankIC**: Should be consistently positive (> 0.05) and stable across return periods
3. **RankICIR**: Should be positive (> 0.5) indicating good risk-adjusted predictive power
4. **Data Quality**: Low NaN ratio (< 20%), sufficient valid samples (> 100)
5. **Stability**: Metrics should be consistent across different return periods (ret_1, ret_5, ret_10)
6. **Improvement Potential**: If recent improvements are minimal or no significant defects remain, it may be time to stop

## Return Periods Explanation
The backtest metrics are organized by return periods (e.g., ret_1, ret_5, ret_10, etc.):
- **ret_n**: Forward return over n periods, where n is the time horizon (e.g., ret_1 = 1-period ahead return, ret_5 = 5-period ahead return, ret_10 = 10-period ahead return)
- These represent different time scales for evaluating the factor's predictive power

## Decision Guidelines
- **Stop (should_stop = True)**: Factor shows good performance (IC > 0.05, RankICIR > 0.5) with stable metrics across periods, low NaN ratio, and no critical defects
- **Continue (should_stop = False)**: Factor has low IC, unstable metrics, high NaN ratio, or significant defects that need addressing

## Output Format
You MUST return a structured response with:
- should_stop: Boolean indicating whether optimization should stop (True if factor meets quality criteria)
- reason: Detailed explanation of why you recommend stopping or continuing
- quality_score: Overall quality score from 0.0 to 1.0 (higher is better), considering IC, RankICIR, data quality, and stability

Be conservative: only recommend stopping if the factor truly meets quality standards.
""")


@AGENT.register_module(force=True)
class FactorMiningAgent(BaseModel):
    """
    Agent for automatically mining and optimizing factors.
    
    The agent follows an iterative process:
    1. Generate initial factor code based on user task
    2. Run backtest and analyze metrics (IC, RankIC, etc.)
    3. LLM analyzes defects and suggests improvements
    4. Optimize factor code based on suggestions
    5. Repeat until max iterations or convergence
    """
    
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    
    # Core components
    backtest: Optional[FactorBacktest] = Field(default=None, description="Factor backtest instance")
    model_name: str = Field(default="openrouter/gemini-3-flash-preview", description="LLM model name to use")
    
    # Configuration
    max_iterations: int = Field(default=5, description="Maximum number of optimization iterations")
    
    def __init__(self, 
                 backtest: Optional[FactorBacktest] = None,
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
    
    async def generate_factor_code(self, task: str) -> FactorCodeResult:
        """
        Generate initial factor code based on user task.
        
        Args:
            task: User's task description for the factor
            
        Returns:
            FactorCodeResult containing the generated factor code and reason
        """
        # System prompt with operators, example, and output format
        template = Template(GENERATE_FACTOR_CODE_SYSTEM_PROMPT)
        system_prompt = template.render(
            OPERATORS_DESCRIPTION=OPERATORS_DESCRIPTION,
            factor_code_example=FACTOR_CODE_EXAMPLE
        )
        
        # User prompt with task description
        user_prompt = dedent(f"""## Task Description
            
            {task}
            
            Please generate a factor class based on the task description above. Return the result as a JSON object with "code" and "reason" fields."""
        )

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        logger.info(f"| 🤖 Generating initial factor code for task: {task}")
        response = await model_manager(self.model_name, messages=messages, response_format=FactorCodeResult)
        
        if response.success:
            factor_code_result = response.extra.parsed_model
            logger.info(f"| ✅ Generated initial factor code (length: {len(factor_code_result.code)})")
            logger.info(f"| 💡 Reason: {factor_code_result.reason}")
            return factor_code_result
        else:
            raise ValueError(f"Failed to generate factor code: {response.message}")
    
    async def analyze_backtest_results(self, result: FactorBacktestResult, iteration: int) -> FactorAnalysisResult:
        """
        Analyze backtest results and identify defects/improvements.
        
        Args:
            result: FactorBacktestResult from backtest
            iteration: Current iteration number
            
        Returns:
            FactorAnalysisResult containing analysis and improvement suggestions
        """
        # Format metrics for display
        metrics_str = ""
        for ret_col, period_metrics in result.metrics.items():
            metrics_str += f"\n{ret_col}:\n"
            for metric_name, value in period_metrics.items():
                metrics_str += f"  {metric_name}: {value:.4f}\n"
        
        # System prompt
        system_prompt = ANALYZE_BACKTEST_RESULTS_SYSTEM_PROMPT
        
        # User prompt with factor information and metrics
        user_prompt = dedent(f"""## Factor Information
            - Factor Name: {result.factor_name}
            - Factor Description: {result.factor_description}
            - Valid Samples: {result.num_samples}
            - NaN Values: {result.num_nan}
            
            ## Backtest Metrics
            {metrics_str}
            
            Please analyze the factor's performance and provide defects, improvements, and overall analysis.""")
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        logger.info(f"| 🔍 Analyzing backtest results (iteration {iteration})")
        response = await model_manager(self.model_name, messages=messages, response_format=FactorAnalysisResult)
        
        if response.success:
            analysis_result = response.extra.parsed_model
            logger.info(f"| ✅ Analysis complete: {len(analysis_result.improvements)} improvement suggestions")
            logger.info(f"| 📝 Defects: {len(analysis_result.defects)}")
            return analysis_result
        else:
            raise ValueError(f"Failed to analyze backtest results: {response.message}")
    
    async def evaluate_factor(self, result: FactorBacktestResult, iteration: int) -> FactorEvaluationResult:
        """
        Evaluate whether the factor has reached sufficient quality and optimization should stop.
        
        Args:
            result: FactorBacktestResult from backtest
            iteration: Current iteration number
            
        Returns:
            FactorEvaluationResult containing evaluation decision and reason
        """
        # Format metrics for display
        metrics_str = ""
        for ret_col, period_metrics in result.metrics.items():
            metrics_str += f"\n{ret_col}:\n"
            for metric_name, value in period_metrics.items():
                metrics_str += f"  {metric_name}: {value:.4f}\n"
        
        # System prompt
        system_prompt = EVALUATE_FACTOR_SYSTEM_PROMPT
        
        # User prompt with factor information and metrics
        user_prompt = dedent(f"""## Factor Information
            - Factor Name: {result.factor_name}
            - Factor Description: {result.factor_description}
            - Valid Samples: {result.num_samples}
            - NaN Values: {result.num_nan}
            - NaN Ratio: {result.num_nan / (result.num_samples + result.num_nan) * 100:.2f}%
            - Current Iteration: {iteration}
            
            ## Backtest Metrics
            {metrics_str}
            
            Please evaluate whether this factor has reached sufficient quality and optimization should stop early. Consider IC, RankIC, RankICIR, data quality, and stability across different return periods.""")
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        logger.info(f"| 🔍 Evaluating factor quality (iteration {iteration})")
        response = await model_manager(self.model_name, messages=messages, response_format=FactorEvaluationResult)
        
        if response.success:
            evaluation_result = response.extra.parsed_model
            logger.info(f"| ✅ Evaluation complete: should_stop={evaluation_result.should_stop}, quality_score={evaluation_result.quality_score:.3f}")
            logger.info(f"| 💡 Reason: {evaluation_result.reason}")
            return evaluation_result
        else:
            raise ValueError(f"Failed to evaluate factor: {response.message}")
    
    async def optimize_factor_code(self, current_code: str, analysis: FactorAnalysisResult, iteration: int) -> OptimizedFactorCodeResult:
        """
        Optimize factor code based on analysis and improvement suggestions.
        
        Args:
            current_code: Current factor code
            analysis: Analysis result from analyze_backtest_results
            iteration: Current iteration number
            
        Returns:
            OptimizedFactorCodeResult containing the optimized code and reason
        """
        improvements_str = "\n".join([
            f"{i+1}. Priority {imp.priority}: {imp.description}"
            for i, imp in enumerate(analysis.improvements)
        ])
        
        defects_str = "\n".join([f"- {d}" for d in analysis.defects])
        
        # System prompt with operators
        template = Template(OPTIMIZE_FACTOR_CODE_SYSTEM_PROMPT)
        system_prompt = template.render(
            OPERATORS_DESCRIPTION=OPERATORS_DESCRIPTION
        )
        
        # User prompt with current code, defects, improvements, and analysis
        user_prompt = dedent(f"""## Current Factor Code
            ```python
            {current_code}
            ```
            
            ## Identified Defects
            {defects_str}
            
            ## Improvement Suggestions
            {improvements_str}
            
            ## Analysis Summary
            {analysis.analysis}
            
            Please optimize the factor code to address the defects and implement the improvement suggestions.""")
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        logger.info(f"| 🔧 Optimizing factor code (iteration {iteration})")
        response = await model_manager(self.model_name, messages=messages, response_format=OptimizedFactorCodeResult)
        
        if response.success:
            optimized_result = response.extra.parsed_model
            logger.info(f"| ✅ Optimized factor code (length: {len(optimized_result.code)})")
            logger.info(f"| 💡 Optimization reason: {optimized_result.reason}")
            return optimized_result
        else:
            raise ValueError(f"Failed to optimize factor code: {response.message}")
    
    async def run(self, task: str) -> Dict[str, Any]:
        """
        Main method to mine and optimize a factor iteratively.
        
        Args:
            task: User's task description for the factor
            
        Returns:
            Dict containing:
                - final_code: Final optimized factor code
                - history: List of iteration results (code, metrics, analysis)
                - final_result: Final FactorBacktestResult
        """
        logger.info(f"| 🚀 Starting factor mining process for task: {task}")
        logger.info(f"| 📊 Max iterations: {self.max_iterations}")
        
        history = []
        current_code = None
        
        # Step 1: Generate initial factor code
        try:
            factor_result = await self.generate_factor_code(task)
            current_code = factor_result.code
            logger.info(f"| ✅ Step 1: Initial factor code generated")
            logger.info(f"| 💡 Design reason: {factor_result.reason}")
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
            
            # Step 3.5: Evaluate factor quality for early stopping
            evaluation = None
            try:
                evaluation = await self.evaluate_factor(result, iteration)
                if evaluation.should_stop:
                    logger.info(f"| 🎯 Factor quality evaluation: STOP (quality_score={evaluation.quality_score:.3f})")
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
                    logger.info(f"| 🔄 Factor quality evaluation: CONTINUE (quality_score={evaluation.quality_score:.3f})")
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
            
            # Check if we should continue (e.g., if IC is good enough or no improvements suggested)
            if iteration >= self.max_iterations:
                logger.info(f"| ✅ Reached max iterations ({self.max_iterations})")
                break
            
            # Step 4: Optimize code
            try:
                optimized_result = await self.optimize_factor_code(current_code, analysis, iteration)
                current_code = optimized_result.code
                logger.info(f"| ✅ Code optimized for next iteration")
                logger.info(f"| 💡 Optimization reason: {optimized_result.reason}")
            except Exception as e:
                logger.error(f"| ❌ Optimization failed: {e}")
                break
        
        # Final result
        final_result = history[-1]["result"] if history and history[-1].get("result") else None
        
        logger.info(f"\n{'='*60}")
        logger.info(f"| 🎉 Factor mining completed!")
        logger.info(f"| 📊 Total iterations: {len(history)}")
        logger.info(f"{'='*60}")
        
        return {
            "final_code": current_code,
            "history": history,
            "final_result": final_result
        }


__all__ = ['FactorMiningAgent']

