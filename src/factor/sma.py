import pandas as pd
import numpy as np
from pydantic import Field
from typing import List

from src.operator import ts_mean
from src.factor.types import Factor

class SMA(Factor):
    """Simple Moving Average (SMA) factor."""
    
    type: str = Field(default="sma", description="The type of the factor")
    expression: str = Field(default="sma = ts_mean(close, period)", description="The expression of the factor")
    description: str = Field(default="Simple Moving Average (SMA) indicator", description="The description of the factor")
    names: List[str] = Field(default=["sma_20", "sma_50"], description="The returned names of the factors")
    
    def __init__(self, periods: List[int] = [20, 50], **kwargs):
        super().__init__(**kwargs)
        self.periods = periods
        self.names = [f"sma_{period}" for period in periods]

    async def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate the Simple Moving Average (SMA) indicator.
        
        Args:
            df (pd.DataFrame): The input DataFrame containing the price data
        
        Returns:
            pd.DataFrame: The DataFrame containing the SMA indicator
        """
        
        for period in self.periods:
            df[f"sma_{period}"] = ts_mean(df["close"], period)
        
        return df[self.names]
