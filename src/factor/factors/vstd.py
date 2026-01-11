import pandas as pd
import numpy as np
from pydantic import Field
from typing import List

from src.operator import divide, ts_std_dev
from src.factor.types import Factor

EPS = 1e-12

class VSTD(Factor):
    """Volume Standard Deviation (VSTD) factor from Alpha158 (normalized)."""
    
    type: str = Field(default="vstd", description="The type of the factor")
    expression: str = Field(default="vstd_w = ts_std_dev(volume, w) / volume", description="The expression of the factor")
    description: str = Field(default="Normalized Volume Standard Deviation (VSTD) indicator from Alpha158", description="The description of the factor")
    names: List[str] = Field(default=["vstd_5", "vstd_10", "vstd_20", "vstd_30", "vstd_60"], description="The returned names of the factors")
    
    def __init__(self, windows: List[int] = [5, 10, 20, 30, 60], **kwargs):
        super().__init__(**kwargs)
        self.windows = windows
        self.names = [f"vstd_{window}" for window in windows]

    async def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate the VSTD factor.
        
        Args:
            df (pd.DataFrame): The input DataFrame containing the price data
            
        Returns:
            pd.DataFrame: The DataFrame containing the VSTD indicators
        """
        for window in self.windows:
            df[f"vstd_{window}"] = divide(ts_std_dev(df["volume"], window), df["volume"] + EPS)
            
        return df[self.names]
