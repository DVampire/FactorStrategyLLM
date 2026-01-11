import pandas as pd
import numpy as np
from pydantic import Field
from typing import List

from src.operator import divide, ts_delay, multiply
from src.factor.types import Factor

EPS = 1e-12

class BETA(Factor):
    """BETA factor from Alpha158."""
    
    type: str = Field(default="beta", description="The type of the factor")
    expression: str = Field(default="beta_w = (close.shift(w) - close) / (w * close)", description="The expression of the factor")
    description: str = Field(default="BETA indicator from Alpha158", description="The description of the factor")
    names: List[str] = Field(default=["beta_5", "beta_10", "beta_20", "beta_30", "beta_60"], description="The returned names of the factors")
    
    def __init__(self, windows: List[int] = [5, 10, 20, 30, 60], **kwargs):
        super().__init__(**kwargs)
        self.windows = windows
        self.names = [f"beta_{window}" for window in windows]

    async def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate the BETA factor.
        
        Args:
            df (pd.DataFrame): The input DataFrame containing the price data
            
        Returns:
            pd.DataFrame: The DataFrame containing the BETA indicators
        """
        for window in self.windows:
            numerator = ts_delay(df["close"], window) - df["close"]
            denominator = multiply(df["close"], window)
            df[f"beta_{window}"] = divide(numerator, denominator + EPS)
            
        return df[self.names]
