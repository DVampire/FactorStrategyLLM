from typing import List, Dict, Any, Union
from pydantic import Field
import pandas as pd

from src.strategy.types import Strategy
from src.model import model_manager
from src.message.types import HumanMessage, SystemMessage
from src.utils import extract_boxed_content
from src.logger import logger

class AgentTradingStrategy(Strategy):
    """Agent-based trading strategy.
    
    This strategy uses an LLM agent to decide the trading action based on 
    a prompt provided in the state.
    """
    
    name: str = Field(default="agent_trading_strategy", description="The name of the strategy")
    description: str = Field(default="Trading strategy that uses an LLM agent to make decisions", description="The description of the strategy")
    factor_names: List[str] = Field(default=[], description="The names of the factors")
    
    model_name: str = Field(default="openrouter/gemini-3-flash-preview", description="LLM model name to use")
    system_prompt: str = Field(default="You are an expert quantitative trader. Analyze the data and decide the next action. You MUST provide your final decision in double square brackets, like [[BUY]], [[SELL]], or [[HOLD]].", description="System prompt for the agent")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    async def __call__(self, state: Union[Dict[str, Any], pd.DataFrame]) -> Dict[str, Any]:
        """Generate trading signal using an LLM agent.
        
        Args:
            state (Union[Dict[str, Any], pd.DataFrame]): The state dictionary from AgentTradingEnvironment (via data key),
                containing:
                - prompt: The formatted markdown prompt for the agent
                - symbol: The asset symbol
                - asset_info: Asset metadata
                Or a DataFrame if used with a standard environment (not supported).
        
        Returns:
            Dict[str, Any]: The dictionary containing the strategy outputs:
                - signal: Side of the order (buy or sell), -1 for sell, 1 for buy, 0 for hold
                - position: Quantity of the order (default 1.0)
                - reason: The agent's reasoning for the action
        """
        if isinstance(state, pd.DataFrame):
            logger.warning("| ⚠️ AgentTradingStrategy: Received DataFrame but expected state dict. Defaulting to HOLD.")
            return {"signal": 0, "position": 0.0, "reason": "Expected state dict, got DataFrame"}

        prompt = state.get("prompt", "")
        if not prompt:
            logger.warning("| ⚠️ AgentTradingStrategy: No prompt found in state.")
            return {"signal": 0, "position": 0.0, "reason": "No prompt in state"}

        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=prompt)
        ]

        logger.info(f"| 🤖 AgentTradingStrategy calling LLM ({self.model_name})...")
        response = await model_manager(self.model_name, messages=messages)

        if not response.success:
            logger.error(f"| ❌ AgentTradingStrategy: LLM call failed: {response.message}")
            return {"signal": 0, "position": 0.0, "reason": f"LLM call failed: {response.message}"}

        content = response.message
        # Extract action from boxed content e.g. [[BUY]], [[SELL]], [[HOLD]]
        action_str = extract_boxed_content(content)
        
        signal = 0
        if action_str == "BUY":
            signal = 1
        elif action_str == "SELL":
            signal = -1
        elif action_str == "HOLD":
            signal = 0
        else:
            # Fallback if no boxed content found or unknown
            upper_content = content.upper()
            if "[[BUY]]" in upper_content or "BUY" in upper_content:
                signal = 1
                action_str = "BUY (Fallback)"
            elif "[[SELL]]" in upper_content or "SELL" in upper_content:
                signal = -1
                action_str = "SELL (Fallback)"
            elif "[[HOLD]]" in upper_content or "HOLD" in upper_content:
                signal = 0
                action_str = "HOLD (Fallback)"
            else:
                signal = 0
                logger.warning(f"| ⚠️ AgentTradingStrategy: Could not clearly identify action in LLM response. Defaulting to HOLD.")

        order = {
            "signal": signal,
            "position": 1.0,
            "reason": content
        }
        
        logger.info(f"| ✅ AgentTradingStrategy decided: {action_str or 'UNKNOWN'} (signal: {signal})")
        return order

