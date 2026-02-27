import numpy as np
import pandas as pd
from pydantic import Field
from typing import List, Optional

from src.factor.types import Factor
from src.operator import abs as abs_op, log, divide, ts_sum, ts_max, ts_min, max as max_op


class ChoppinessIndex(Factor):
    """Choppiness Index (CHOP).

    A non-directional regime indicator: higher values mean more sideways/choppy,
    lower values mean trending. Often used to decide when mean-reversion vs
    trend strategies should be active.

    Formula:
      TR   = max(high−low, |high−prev_close|, |low−prev_close|)
      CHOP = 100 × log(ts_sum(TR,n) / (ts_max(H,n) − ts_min(L,n))) / log(n)

    Note: log10(x)/log10(n) == log(x)/log(n), so natural log is used throughout.

    Range: [0, 100]
    Outputs: chop_{period}
    """

    type: str = Field(default="chop", description="The type of the factor")
    expression: str = Field(
        default="chop = 100*log(ts_sum(TR,n)/(ts_max(high,n)-ts_min(low,n)))/log(n)",
        description="The expression of the factor",
    )
    description: str = Field(
        default="Choppiness Index — regime filter (range vs trend)",
        description="The description of the factor",
    )
    names: List[str] = Field(
        default=["chop_14"],
        description="The returned names of the factors",
    )

    def __init__(self, periods: List[int] = [14], **kwargs):
        super().__init__(**kwargs)
        self.periods = periods
        self.names = [f"chop_{p}" for p in periods]

    async def __call__(self, df: pd.DataFrame, periods: Optional[List[int]] = None) -> pd.DataFrame:
        _periods = periods if periods is not None else self.periods
        _names = [f"chop_{p}" for p in _periods]

        close     = df["close"].astype(float)
        high      = df["high"].astype(float) if "high" in df.columns else close
        low       = df["low"].astype(float)  if "low"  in df.columns else close
        prev_close = close.shift(1)

        tr = max_op(high - low, abs_op(high - prev_close), abs_op(low - prev_close))

        for p in _periods:
            sum_tr = ts_sum(tr, p)
            rng    = ts_max(high, p) - ts_min(low, p)
            ratio  = divide(sum_tr, rng)
            chop   = (100.0 / np.log(float(p))) * log(ratio)
            df[f"chop_{p}"] = chop.clip(lower=0.0, upper=100.0)

        self.periods = _periods
        self.names = _names
        return df[_names]

