import pandas as pd
import numpy as np
from pydantic import Field
from typing import List

from src.operator import abs, delay, max, ts_mean
from src.factor.types import Factor

class ATR(Factor):
    """Average True Range (ATR) factor."""
    
    type: str = Field(default="atr", description="The type of the factor")
    expression: str = Field(default="atr = ts_mean(max(high - low, abs(high - delay(close, 1)), abs(low - delay(close, 1))), period)", description="The expression of the factor")
    description: str = Field(default="Average True Range (ATR) indicator", description="The description of the factor")
    names: List[str] = Field(default=["atr"], description="The returned names of the factors")
    
    def __init__(self, periods: List[int] = [14], **kwargs):
        super().__init__(**kwargs)
        self.periods = periods
        self.names = [f"atr_{period}" for period in periods]

    async def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate the Average True Range (ATR) indicator.
        
        Args:
            df (pd.DataFrame): The input DataFrame containing the price data
        
        Returns:
            pd.DataFrame: The DataFrame containing the ATR indicator
        """
        
        for period in self.periods:
            df[f"atr_{period}"] = ts_mean(max(df["high"] - df["low"], abs(df["high"] - delay(df["close"], 1)), abs(df["low"] - delay(df["close"], 1))), period)
        
        return df[self.names]
        