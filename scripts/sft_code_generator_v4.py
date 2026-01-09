"""
SFT Code Generator V4 - 支持三种策略类型
基于V3扩展，支持 single/multi_trading/portfolio 三种策略类型

V4 变更：
1. 读取 factor_normalized_with_strategy_type.json（包含 strategy_type 字段）
2. 根据 strategy_type 选择不同的Prompt模板和示例代码
3. 输出按类型分目录存储
"""
import httpx
import json
import asyncio
import os
import re
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Type, TypeVar, Optional, Literal
from pydantic import BaseModel, Field
from json_repair import repair_json
import pandas as pd

from dotenv import load_dotenv
load_dotenv(verbose=True)


class Config:
    # OpenRouter API
    OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
    OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "anthropic/claude-opus-4.5")

    USE_API = "openrouter"
    OPENROUTER_THINKING_EFFORT = os.getenv("OPENROUTER_THINKING_EFFORT", "low")

    # 解析成功后再做一次"项目约束"校验：发现违规则自动降级为不可实现
    POST_VALIDATE = os.getenv("SFT_POST_VALIDATE", "1").lower() in (
        "1",
        "true",
        "yes",
        "y",
        "on",
    )

    CONCURRENCY = 3
    MAX_RETRIES = 3
    TIMEOUT = 300
    REQUEST_DELAY = 2

    LIMIT = None  # 全量运行

    # 输入文件：使用带strategy_type的JSON
    INPUT_FILE = Path(__file__).parent.parent / "data/SFT/processed/factor_normalized_with_strategy_type.json"

    # 输出目录：按类型分开
    OUTPUT_DIR = Path(__file__).parent.parent / "data/SFT/processed/output/v4"

    @classmethod
    def get_output_paths(cls, strategy_type: str):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        type_dir = cls.OUTPUT_DIR / strategy_type
        type_dir.mkdir(parents=True, exist_ok=True)
        return {
            "jsonl": type_dir / f"sft_code_{strategy_type}.jsonl",
            "excel": type_dir / f"sft_code_{strategy_type}.xlsx",
            "checkpoint": type_dir / f"checkpoint_{strategy_type}.json",
        }


# ============ 项目引用（真实代码注入） ============

def _read_text(p: Path, limit: int = 50_000) -> str:
    """读取文件文本，限制大小"""
    try:
        txt = p.read_text(encoding="utf-8")
        return txt[:limit]
    except Exception:
        return ""


def _extract_top_level_def(text: str, fn_name: str) -> str:
    """提取顶层函数定义"""
    pattern = rf"^(def\s+{fn_name}\s*\(.*?)(?=\ndef\s|\nclass\s|\Z)"
    m = re.search(pattern, text, re.MULTILINE | re.DOTALL)
    if m:
        return m.group(1).rstrip()
    return ""


def _extract_class_block(text: str, class_name: str, stop_class_name: str = None) -> str:
    """提取类定义块"""
    start = text.find(f"class {class_name}")
    if start == -1:
        return ""

    end = text.find(f"class {stop_class_name}", start + 1) if stop_class_name else -1
    if end == -1:
        end = len(text)

    return text[start:end].rstrip()


def build_project_references() -> str:
    """Inject minimal, high-signal project code into the prompt (avoid huge files)."""
    repo_root = Path(__file__).parent.parent
    parts = []

    ops_path = repo_root / "src" / "operator" / "ops.py"
    if ops_path.exists():
        ops_text = _read_text(ops_path)
        if_else_impl = _extract_top_level_def(ops_text, "if_else")
        if if_else_impl:
            parts.append(
                "## 项目真实实现参考（禁止臆测）\n"
                "### src/operator/ops.py（if_else 的真实实现）\n"
                "```python\n"
                f"{if_else_impl}\n"
                "```"
            )

    factor_types_path = repo_root / "src" / "factor" / "types.py"
    if factor_types_path.exists():
        factor_text = _read_text(factor_types_path)
        factor_base = _extract_class_block(factor_text, "Factor", "FactorConfig")
        if factor_base:
            parts.append(
                "### src/factor/types.py（Factor 基类接口）\n"
                "```python\n"
                f"{factor_base}\n"
                "```"
            )

    strategy_types_path = repo_root / "src" / "strategy" / "types.py"
    if strategy_types_path.exists():
        strategy_text = _read_text(strategy_types_path)
        strategy_base = _extract_class_block(strategy_text, "Strategy", "StrategyConfig")
        if strategy_base:
            parts.append(
                "### src/strategy/types.py（Strategy 基类接口）\n"
                "```python\n"
                f"{strategy_base}\n"
                "```"
            )

    return "\n\n".join(parts)


PROJECT_REFS = build_project_references()


# ============ 可用算子（通用） ============
OPERATORS_DESC = """
## 可用算子 (from src.operator import ...)

**重要：只允许使用以下列出的算子名（exact match），禁止使用任何未列出的函数名！**

### 算术运算
- abs(x) -> pd.Series: 绝对值
- add(x, y, filter=False) -> pd.Series: 加法
- divide(x, y) -> pd.Series: 除法 x/y
- log(x) -> pd.Series: 自然对数
- max(x, y, *args) -> pd.Series: 逐元素最大值
- min(x, y, *args) -> pd.Series: 逐元素最小值
- multiply(x, y, filter=False) -> pd.Series: 乘法
- power(x, y) -> pd.Series: 幂运算 x^y
- reverse(x) -> pd.Series: 取负 -x（用于实现减法：add(x, reverse(y)) = x - y）
- sign(x) -> pd.Series: 符号函数
- signed_power(x, y) -> pd.Series: 保留符号的幂运算
- sqrt(x) -> pd.Series: 平方根

**注意：没有 subtract/exp/expm1/log1p 等算子！**
- 减法用 `add(x, reverse(y))` 或直接 `x - y`
- 指数用 `np.exp(x)`（需要 import numpy as np）

### 逻辑运算
- and_op(x, y) -> pd.Series: 逻辑与
- if_else(cond, y, z) -> numpy.ndarray: 条件选择（注意返回ndarray，需包装为pd.Series）
- lt, le, eq, gt, ge, ne: 比较运算符
- is_nan(x) -> pd.Series: 判断NaN

### 时间序列运算（禁止直接用pandas的shift/rolling/ewm/corr/cov）
- delay(x, period) / ts_delay(x, period) -> pd.Series: 滞后period期
- delta(x, period) / ts_delta(x, period) -> pd.Series: 当前值与period期前的差值
- ts_sum(x, period) -> pd.Series: 滚动求和
- ts_mean(x, period) -> pd.Series: 滚动均值
- ts_max(x, period) -> pd.Series: 滚动最大值
- ts_min(x, period) -> pd.Series: 滚动最小值
- ts_stddev(x, period) / ts_std_dev(x, period) -> pd.Series: 滚动标准差
- ts_corr(x, y, period) -> pd.Series: 滚动相关系数
- ts_covariance(x, y, period) -> pd.Series: 滚动协方差
- ts_rank(x, period) -> pd.Series: 滚动窗口内百分位排名
- ts_zscore(x, period) -> pd.Series: 滚动Z-score
- ts_argmax(x, period) -> pd.Series: 滚动窗口内最大值位置
- ts_arg_min(x, period) -> pd.Series: 滚动窗口内最小值位置
- ts_product(x, period) -> pd.Series: 滚动乘积

### 向量运算（横截面）
- rank(x) -> pd.Series: 百分位排名
- zscore(x) -> pd.Series: Z-score标准化
- normalize(x) -> pd.Series: 归一化到[0,1]
- quantile(x, q) -> pd.Series: 分位数
"""


# ============ 示例代码模板 ============

SINGLE_EXAMPLE = '''
## 完整示例：EMA交叉策略（单股）

### 因子代码
```python
import pandas as pd
from pydantic import Field
from typing import List
from src.factor.types import Factor
from src.operator import ts_mean

class EMA(Factor):
    type: str = Field(default="ema", description="The type of the factor")
    expression: str = Field(default="ema = ema(close, period)", description="EMA calculation")
    description: str = Field(default="Exponential Moving Average indicator", description="Factor description")
    names: List[str] = Field(default=["ema_20", "ema_50"])

    def __init__(self, periods: List[int] = [20, 50], **kwargs):
        super().__init__(**kwargs)
        self.periods = periods
        self.names = [f"ema_{p}" for p in periods]

    async def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        for p in self.periods:
            multiplier = 2.0 / (p + 1)
            ema = pd.Series(index=df.index, dtype=float)
            ema.iloc[0] = df["close"].iloc[0]
            for i in range(1, len(df)):
                ema.iloc[i] = (df["close"].iloc[i] - ema.iloc[i-1]) * multiplier + ema.iloc[i-1]
            df[f"ema_{p}"] = ema
        return df[self.names]
```

### 策略代码
```python
from typing import List, Dict, Any
from pydantic import Field
import pandas as pd
from src.strategy.types import Strategy

class EMACrossoverStrategy(Strategy):
    name: str = Field(default="ema_crossover")
    description: str = Field(default="EMA crossover strategy")
    factor_names: List[str] = Field(default=["ema_20", "ema_50"])

    async def __call__(self, df: pd.DataFrame) -> Dict[str, Any]:
        """单股策略：输入单个DataFrame，输出信号和仓位"""
        short_val = df.iloc[-1]["ema_20"]
        long_val = df.iloc[-1]["ema_50"]

        if pd.isna(short_val) or pd.isna(long_val):
            signal = 0
        elif short_val > long_val:
            signal = 1  # 买入
        elif short_val < long_val:
            signal = -1  # 卖出
        else:
            signal = 0

        return {"signal": signal, "position": 1.0}
```
'''


MULTI_TRADING_EXAMPLE = '''
## 完整示例：多股EMA策略（multi_trading）

### 因子代码
```python
import pandas as pd
from pydantic import Field
from typing import List
from src.factor.types import Factor
from src.operator import delay

class EMA(Factor):
    type: str = Field(default="ema")
    expression: str = Field(default="ema = ema(close, period)", description="EMA calculation")
    description: str = Field(default="Exponential Moving Average for crossover", description="Factor description")
    names: List[str] = Field(default=["ema_short", "ema_long"])

    def __init__(self, short_period: int = 10, long_period: int = 30, **kwargs):
        super().__init__(**kwargs)
        self.short_period = short_period
        self.long_period = long_period
        self.names = ["ema_short", "ema_long"]

    async def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        # EMA计算（使用递推方式）
        for name, period in [("ema_short", self.short_period), ("ema_long", self.long_period)]:
            multiplier = 2.0 / (period + 1)
            ema = pd.Series(index=df.index, dtype=float)
            ema.iloc[0] = df["close"].iloc[0]
            for i in range(1, len(df)):
                ema.iloc[i] = (df["close"].iloc[i] - ema.iloc[i-1]) * multiplier + ema.iloc[i-1]
            df[name] = ema
        return df[self.names]
```

### 策略代码
```python
from typing import Dict, Any
from pandas import DataFrame
from pydantic import Field
import pandas as pd
from src.strategy.types import Strategy

class MultiEMAStrategy(Strategy):
    """多股交易策略：每只股票独立产生信号，不做跨资产权重分配"""

    name: str = Field(default="multi_ema")
    description: str = Field(default="Multi-asset EMA crossover - each symbol trades independently")
    factor_names: list = Field(default=["ema_short", "ema_long"])
    position_size: float = Field(default=0.2, description="Position size per symbol")

    async def __call__(self, data: Dict[str, DataFrame]) -> Dict[str, Dict[str, float]]:
        """
        多股策略接口：
        - 输入: Dict[symbol, DataFrame] 每只股票的数据（已包含因子列）
        - 输出: Dict[symbol, {"signal": int, "position": float}]
          - signal: 1(买入), 0(持有), -1(卖出)
          - position: 仓位比例 (0.0 到 1.0)

        注意：每只股票独立决策，不做跨资产归一化
        """
        signals = {}

        for symbol, df in data.items():
            try:
                if len(df) < 2:
                    signals[symbol] = {"signal": 0, "position": 0.0}
                    continue

                # 获取当前和前一期的EMA值
                curr = df.iloc[-1]
                prev = df.iloc[-2]

                short_curr = curr["ema_short"]
                long_curr = curr["ema_long"]
                short_prev = prev["ema_short"]
                long_prev = prev["ema_long"]

                if pd.isna(short_curr) or pd.isna(long_curr):
                    signals[symbol] = {"signal": 0, "position": 0.0}
                elif short_prev <= long_prev and short_curr > long_curr:
                    # 金叉：买入
                    signals[symbol] = {"signal": 1, "position": self.position_size}
                elif short_prev >= long_prev and short_curr < long_curr:
                    # 死叉：卖出（position=1.0表示卖出全部持仓）
                    signals[symbol] = {"signal": -1, "position": 1.0}
                else:
                    signals[symbol] = {"signal": 0, "position": 0.0}

            except Exception:
                signals[symbol] = {"signal": 0, "position": 0.0}

        return signals
```

**关键点：**
1. 输入是 `Dict[str, DataFrame]`，每个symbol一个DataFrame
2. 输出是 `Dict[str, {"signal": int, "position": float}]`
3. 每只股票独立决策，不做跨资产权重归一化
4. position语义：买入时是建仓比例，卖出时是平仓比例（1.0=全部卖出）
'''


PORTFOLIO_EXAMPLE = '''
## 完整示例：动量等权组合策略（portfolio）

### 因子代码
```python
import pandas as pd
from pydantic import Field
from typing import List
from src.factor.types import Factor
from src.operator import delay, divide

class MomentumFactor(Factor):
    type: str = Field(default="momentum")
    expression: str = Field(default="momentum = (close - delay(close, lookback)) / delay(close, lookback)", description="Momentum calculation")
    description: str = Field(default="Price momentum over lookback period", description="Factor description")
    names: List[str] = Field(default=["momentum"])

    def __init__(self, lookback: int = 20, **kwargs):
        super().__init__(**kwargs)
        self.lookback = lookback
        self.names = ["momentum"]

    async def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        past_close = delay(df["close"], self.lookback)
        df["momentum"] = divide(df["close"] - past_close, past_close)
        return df[self.names]
```

### 策略代码
```python
from typing import Dict, Optional
from pandas import DataFrame
from pydantic import Field
import pandas as pd
from src.strategy.types import Strategy

class MomentumEqualWeightPortfolio(Strategy):
    """组合策略：跨资产权重分配，选Top-N等权配置"""

    name: str = Field(default="momentum_equal_weight")
    description: str = Field(default="Top-N momentum equal weight portfolio")
    factor_names: list = Field(default=["momentum"])

    top_n: int = Field(default=5, description="Number of top assets to select")

    async def __call__(
        self,
        data: Dict[str, DataFrame],
        current_weights: Optional[Dict[str, float]] = None
    ) -> Dict[str, float]:
        """
        组合策略接口：
        - 输入:
          - data: Dict[symbol, DataFrame] 每只股票的数据（已包含因子列）
          - current_weights: 当前持仓权重（可选，用于计算换仓）
        - 输出: Dict[symbol, float] 目标权重
          - 权重 >= 0 (long-only, 不允许做空)
          - sum(权重) <= 1.0
          - 未选中的资产权重为0
        """
        if current_weights is None:
            current_weights = {s: 0.0 for s in data.keys()}

        # 处理空数据情况
        if not data:
            return {}

        # 计算每个资产的动量因子值
        factor_values = {}
        for symbol, df in data.items():
            try:
                if len(df) > 0 and "momentum" in df.columns:
                    val = df.iloc[-1]["momentum"]
                    factor_values[symbol] = val if not pd.isna(val) else 0.0
                else:
                    factor_values[symbol] = 0.0
            except Exception:
                factor_values[symbol] = 0.0

        # 按因子值排序，选Top-N
        ranked = sorted(factor_values.keys(), key=lambda s: factor_values[s], reverse=True)
        selected = ranked[:min(self.top_n, len(ranked))]

        # 等权分配
        if len(selected) > 0:
            weight = 1.0 / len(selected)
        else:
            weight = 0.0

        # 构建目标权重（必须包含所有symbol）
        target_weights = {}
        for symbol in data.keys():
            if symbol in selected:
                target_weights[symbol] = weight
            else:
                target_weights[symbol] = 0.0

        return target_weights
```

**关键点：**
1. 输入是 `Dict[str, DataFrame]` + 可选的 `current_weights`
2. 输出是 `Dict[str, float]`，每个symbol对应目标权重
3. 权重 >= 0 (long-only)，sum(权重) <= 1.0
4. 必须返回所有symbol的权重（未选中的为0）
5. 涉及跨资产比较、排序、权重分配
'''


# ============ Prompt模板 ============

def get_example_for_type(strategy_type: str) -> str:
    """根据策略类型返回对应的示例代码"""
    if strategy_type == "single":
        return SINGLE_EXAMPLE
    elif strategy_type == "multi_trading":
        return MULTI_TRADING_EXAMPLE
    elif strategy_type == "portfolio":
        return PORTFOLIO_EXAMPLE
    else:
        return SINGLE_EXAMPLE


def get_output_contract(strategy_type: str) -> str:
    """根据策略类型返回输出契约说明"""
    if strategy_type == "single":
        return """
### 策略输出契约（单股策略）
- 函数签名: `async def __call__(self, df: pd.DataFrame) -> Dict[str, Any]`
- 输入: 单个DataFrame，包含OHLCV和因子列
- 输出: `{"signal": int, "position": float}`
  - signal: 1(买入), 0(持有), -1(卖出)
  - position: 仓位比例
"""
    elif strategy_type == "multi_trading":
        return """
### 策略输出契约（多股交易策略）
- 函数签名: `async def __call__(self, data: Dict[str, DataFrame]) -> Dict[str, Dict[str, float]]`
- 输入: Dict[symbol, DataFrame]，每只股票的数据
- 输出: Dict[symbol, {"signal": int, "position": float}]
  - signal: 1(买入), 0(持有), -1(卖出)
  - position: 该股票的仓位比例

**重要约束：**
- 每只股票独立决策，不做跨资产权重归一化
- 不要使用横截面排序/Top-N选股（那是portfolio的逻辑）
- 输出必须覆盖所有输入的symbol
"""
    elif strategy_type == "portfolio":
        return """
### 策略输出契约（组合策略）
- 函数签名: `async def __call__(self, data: Dict[str, DataFrame], current_weights: Optional[Dict[str, float]] = None) -> Dict[str, float]`
- 输入:
  - data: Dict[symbol, DataFrame]，每只股票的数据
  - current_weights: 当前持仓权重（可选）
- 输出: Dict[symbol, float] 目标权重

**重要约束：**
- 权重 >= 0 (long-only，不允许做空)
- sum(权重) <= 1.0
- 输出必须包含所有symbol（未选中的为0）
- 涉及跨资产比较、排序、权重分配是正常的
"""
    else:
        return ""


UNIFIED_PROMPT = """你是量化因子和策略开发专家。根据策略信息，同时生成因子代码和策略代码。

{ops}

{example}

{project_refs}

---

## 策略信息
策略名称: {strategy_name}
策略类型: {strategy_type}
策略逻辑: {logic}

### 因子列表:
{factors_info}

{output_contract}

## 可用数据（V4 扩展）

### 1. 单股票 OHLCV（基础数据，始终可用）
- `df["open"]`, `df["high"]`, `df["low"]`, `df["close"]`, `df["volume"]`
- 时间索引: `df.index`

### 2. 市场指数（index_daily）- 需检查列是否存在
- 沪深300: `df["index_000300_close"]`, `df["index_000300_open"]`, `df["index_000300_high"]`, `df["index_000300_low"]`, `df["index_000300_volume"]`
- 中证500: `df["index_000905_close"]`, ...
- 上证综指: `df["index_000001_close"]`, ...
- 用途: 计算 Beta、市场收益、相对强弱等

### 3. 宏观数据（macro）- 需检查列是否存在
- SHIBOR利率: `df["macro_shibor_on"]`(隔夜), `df["macro_shibor_1w"]`, `df["macro_shibor_1m"]`, `df["macro_shibor_3m"]`, `df["macro_shibor_6m"]`, `df["macro_shibor_1y"]`
- LPR利率: `df["macro_lpr_1y"]`, `df["macro_lpr_5y"]`
- GDP同比: `df["macro_gdp_yoy"]` (季频，已ffill对齐到日频)
- CPI同比: `df["macro_cpi_yoy"]` (月频，已ffill对齐)
- PPI同比: `df["macro_ppi_yoy"]` (月频，已ffill对齐)
- M2同比: `df["macro_m2_yoy"]` (月频，已ffill对齐)
- 用途: 利率敏感性因子、宏观因子、PC-ALL因子等

### 4. 北向资金（moneyflow_hsgt）- 需检查列是否存在
- 北向净流入: `df["hsgt_north_money"]`
- 沪股通: `df["hsgt_hgt"]`
- 深股通: `df["hsgt_sgt"]`
- 南向净流入: `df["hsgt_south_money"]`
- 用途: 外资流向因子、市场情绪因子

### 5. 期货数据（fut_daily）- 仅当原始定义明确涉及期货时使用，需检查列是否存在
- 主力合约收盘: `df["fut_main_close"]`, `df["fut_main_settle"]`
- 持仓量: `df["fut_main_oi"]`
- 现货期货价格: `df["spot_price"]`, `df["futures_price"]`（部分策略可用）
- 到期天数: `df["days_to_expiry"]`
- 用途: 基差因子、期现套利、展期收益

### 6. 期权数据（opt_daily）- 仅当原始定义明确涉及期权/波动率时使用，需检查列是否存在
- 50ETF期权: `df["opt_50etf_close"]`, `df["opt_50etf_oi"]`
- 用途: 隐含波动率（需自行用BS模型计算）、期权偏度

## 关键要求（硬约束，必须遵守）

### 0. 近似与可实现性规则（核心规则）
- **允许近似实现**: 当原始定义需要深度学习或部分数据不可得时，可用现有数据的传统方法近似
- **近似必须在 reason 中说明**: 格式为 `APPROX: 近似方法; 原始需求; 替代依据`
- **仅当完全无法近似时**: 才标记 `can_implement=false`
- **近似不等于随意编造**: 必须有合理金融解释（风险溢价、行为偏差、流动性等）
- 即使 `can_implement=false`，也必须填写 `class_name/factor_type/reason/naming_pattern`（不允许空字符串）

### 1. 算子与函数名约束（最重要）
- **只允许调用上面"可用算子"列表中出现的函数名（必须 exact match）**
- **禁止调用任何未定义/未列出的算子**（如 subtract、sub、exp、expm1、log1p 等）
- 若需要"减法"：用 `add(x, reverse(y))` 或直接写 Python `x - y`
- 若需要"指数 exp"：用 `np.exp(x)`（需 import numpy as np），返回时包装为 pd.Series
- 若某个因子逻辑确实无法用已有算子实现：设置 `can_implement=false` 并在 reason 解释

### 2. 因子代码要求
- 类名用PascalCase, factor_type用snake_case
- 必须包含 Factor 基类字段：type / expression / description / names
- 使用参数化设计，在`__init__`中动态生成`self.names`
- **时间序列相关操作必须通过 `src.operator` 完成**，禁止直接调用 pandas 的 shift/rolling/ewm/corr/cov/pct_change
- 如使用 if_else：注意其返回 numpy.ndarray，需要包装为 pd.Series(..., index=df.index)

### 3. 策略代码要求
- **必须使用正确的输出契约**（见上方说明）
- **参数同步**: 策略参数必须与因子参数一致
- 策略里**不得**重新计算因子
- **术语规范**: signal=-1 表示"卖出"（不是"做空/short"），代码注释中请使用"卖出/sell"
- **禁止额外依赖**: 只能使用 pandas/numpy/pydantic，禁止 scipy/statsmodels/sklearn 等第三方库

### 4. 输出格式约束
- **can_implement 与 code 必须一致**：can_implement=true 时 code 必须非空；can_implement=false 时 code 必须为空
- **strategy.can_implement 依赖因子**：如果任何依赖的因子 can_implement=false，则策略也必须 can_implement=false

### 5. 输出前自检
生成代码前请自检：
- [ ] 所有 `from src.operator import ...` 中的函数名是否都在可用算子列表中？
- [ ] 是否使用了 subtract/exp/expm1 等不存在的算子？
- [ ] 是否直接使用了 pandas 的 shift/rolling/ewm/pct_change？
- [ ] can_implement 与 code 是否一致？

### 6. 输出格式
请严格按以下JSON格式输出：
```json
{{
    "factors": [
        {{
            "factor_name": "原始因子名称",
            "class_name": "因子类名PascalCase",
            "factor_type": "类型snake_case",
            "code": "完整因子Python代码",
            "can_implement": true或false,
            "reason": "说明",
            "naming_pattern": "命名规则如factor_{{period}}",
            "params": {{"参数名": "默认值"}}
        }}
    ],
    "strategy": {{
        "class_name": "策略类名PascalCase",
        "strategy_name": "策略名称snake_case",
        "factor_names": ["使用的因子列名"],
        "code": "完整策略Python代码",
        "can_implement": true或false,
        "reason": "说明"
    }}
}}
```"""


# ============ 数据结构 ============

class FactorResult(BaseModel):
    factor_name: str = Field(default="")
    class_name: str = Field(default="")
    factor_type: str = Field(default="")
    code: str = Field(default="")
    can_implement: bool = Field(default=False)
    reason: str = Field(default="")
    naming_pattern: str = Field(default="")
    params: dict = Field(default={})


class StrategyResult(BaseModel):
    class_name: str = Field(default="")
    strategy_name: str = Field(default="")
    factor_names: list = Field(default=[])
    code: str = Field(default="")
    can_implement: bool = Field(default=False)
    reason: str = Field(default="")


class UnifiedResult(BaseModel):
    factors: list = Field(default=[])
    strategy: dict = Field(default={})


# ============ 结果校验（强约束） ============

def _strip_comments_and_strings(code: str) -> str:
    """
    去除代码中的注释和字符串，避免误匹配
    保留代码结构（包括点号等），只去除注释和字符串内容
    """
    import tokenize
    import io

    try:
        result = []
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))

        for tok in tokens:
            # 跳过注释和字符串，用空格替代
            if tok.type in (tokenize.COMMENT, tokenize.STRING):
                result.append(" ")
            else:
                result.append(tok.string)

        return ''.join(result)
    except tokenize.TokenizeError:
        # 如果解析失败，返回原始代码（保守处理）
        return code


def _check_operator_imports(code: str) -> list[str]:
    """
    检查是否正确使用 src.operator 算子
    返回违规列表
    """
    violations = []

    # 检查是否使用了 src.operator 的算子
    operator_funcs = ['delay', 'delta', 'ts_sum', 'ts_mean', 'ts_max', 'ts_min',
                      'ts_stddev', 'ts_std_dev', 'ts_corr', 'ts_rank', 'ts_zscore', 'if_else',
                      'abs', 'add', 'divide', 'log', 'max', 'min', 'multiply',
                      'power', 'sign', 'sqrt', 'rank', 'zscore', 'normalize', 'reverse',
                      'lt', 'le', 'eq', 'gt', 'ge', 'ne', 'ts_delay', 'ts_delta',
                      'ts_covariance', 'ts_argmax', 'ts_arg_min', 'ts_product',
                      'and_op', 'is_nan', 'signed_power', 'quantile']

    # 检查使用了哪些算子
    used_operators = []
    for op in operator_funcs:
        # 匹配函数调用: op( 或 op (
        if re.search(rf'\b{op}\s*\(', code):
            used_operators.append(op)

    # 检查是否有正确的 import
    if used_operators:
        has_import = 'from src.operator import' in code or 'from src.operator.ops import' in code
        if not has_import:
            violations.append(f"使用了算子 {used_operators[:3]} 但未从 src.operator import")

    # 检查 if_else 是否包装为 pd.Series
    if 'if_else(' in code:
        # 检查是否有 pd.Series(if_else 的模式
        if not re.search(r'pd\.Series\s*\(\s*if_else', code):
            # 也检查是否赋值后再包装
            if not re.search(r'=\s*pd\.Series\s*\(.*if_else', code):
                violations.append("if_else 结果应包装为 pd.Series")

    return violations


_FORBIDDEN_CODE_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\.pct_change\s*\(", re.I), ".pct_change()"),
    (re.compile(r"\.shift\s*\(", re.I), ".shift()"),
    (re.compile(r"\.rolling\s*\(", re.I), ".rolling()"),
    (re.compile(r"\.ewm\s*\(", re.I), ".ewm()"),
    (re.compile(r"\.expanding\s*\(", re.I), ".expanding()"),
    (re.compile(r"\.corr\s*\(", re.I), ".corr()"),
    (re.compile(r"\.cov\s*\(", re.I), ".cov()"),
]

# 禁止的第三方库导入
_FORBIDDEN_IMPORTS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"from\s+scipy\b", re.I), "scipy"),
    (re.compile(r"import\s+scipy\b", re.I), "scipy"),
    (re.compile(r"from\s+statsmodels\b", re.I), "statsmodels"),
    (re.compile(r"import\s+statsmodels\b", re.I), "statsmodels"),
    (re.compile(r"from\s+sklearn\b", re.I), "sklearn"),
    (re.compile(r"import\s+sklearn\b", re.I), "sklearn"),
    (re.compile(r"from\s+torch\b", re.I), "torch"),
    (re.compile(r"import\s+torch\b", re.I), "torch"),
    (re.compile(r"from\s+tensorflow\b", re.I), "tensorflow"),
    (re.compile(r"import\s+tensorflow\b", re.I), "tensorflow"),
]


def _validate_unified_against_input(result: "UnifiedResult", factor_names: list[str], strategy_type: str) -> None:
    """验证结果与输入的一致性"""
    if not isinstance(result.factors, list):
        raise ValueError("字段 `factors` 必须是 array")

    # 展开用 | 分隔的因子名
    expected_factor_names = []
    for name in factor_names:
        parts = [p.strip() for p in name.split('|') if p.strip()]
        expected_factor_names.extend(parts)

    # 严格验证因子数量必须匹配
    if len(result.factors) != len(expected_factor_names):
        raise ValueError(f"`factors` 数量不匹配：期望 {len(expected_factor_names)}，实际 {len(result.factors)}")

    required_factor_keys = {
        "factor_name",
        "class_name",
        "factor_type",
        "code",
        "can_implement",
        "reason",
        "naming_pattern",
        "params",
    }
    for idx, f in enumerate(result.factors):
        if not isinstance(f, dict):
            raise ValueError(f"factors[{idx}] 必须是 object")
        missing = required_factor_keys.difference(f.keys())
        if missing:
            raise ValueError(f"factors[{idx}] 缺少字段: {sorted(missing)}")

        # 验证因子名精确匹配（使用展开后的列表）
        actual_name = f.get("factor_name", "")
        expected_name = expected_factor_names[idx]
        if actual_name != expected_name:
            raise ValueError(f"factors[{idx}].factor_name 必须等于原始因子名: {expected_name}，实际: {actual_name}")

        for k in ["class_name", "factor_type", "reason", "naming_pattern"]:
            v = f.get(k)
            if not isinstance(v, str) or not v.strip():
                raise ValueError(f"factors[{idx}].{k} 不能为空字符串")
        if not isinstance(f.get("code"), str):
            raise ValueError(f"factors[{idx}].code 必须是 string")
        if not isinstance(f.get("can_implement"), bool):
            raise ValueError(f"factors[{idx}].can_implement 必须是 boolean")
        if not isinstance(f.get("params"), dict):
            raise ValueError(f"factors[{idx}].params 必须是 object")

        code = (f.get("code") or "").strip()
        if f.get("can_implement") and not code:
            raise ValueError(f"factors[{idx}] can_implement=true 但 code 为空")
        if (not f.get("can_implement")) and code:
            raise ValueError(f"factors[{idx}] can_implement=false 但 code 非空")

    if not isinstance(result.strategy, dict):
        raise ValueError("字段 `strategy` 必须是 object")

    required_strategy_keys = {"class_name", "strategy_name", "factor_names", "code", "can_implement", "reason"}
    missing_s = required_strategy_keys.difference(result.strategy.keys())
    if missing_s:
        raise ValueError(f"strategy 缺少字段: {sorted(missing_s)}")

    for k in ["class_name", "strategy_name", "reason"]:
        v = result.strategy.get(k)
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"strategy.{k} 不能为空字符串")

    if not isinstance(result.strategy.get("code"), str):
        raise ValueError("strategy.code 必须是 string")
    if not isinstance(result.strategy.get("can_implement"), bool):
        raise ValueError("strategy.can_implement 必须是 boolean")

    factor_names_out = result.strategy.get("factor_names")
    if not isinstance(factor_names_out, list) or any(not isinstance(x, str) for x in factor_names_out):
        raise ValueError("strategy.factor_names 必须是 string 数组")

    # 如果策略可实现，factor_names 不能为空
    if result.strategy.get("can_implement") and not factor_names_out:
        raise ValueError("strategy can_implement=true 但 factor_names 为空")

    s_code = (result.strategy.get("code") or "").strip()
    if result.strategy.get("can_implement") and not s_code:
        raise ValueError("strategy can_implement=true 但 code 为空")
    if (not result.strategy.get("can_implement")) and s_code:
        raise ValueError("strategy can_implement=false 但 code 非空")


def _enforce_project_constraints(result: "UnifiedResult", strategy_type: str) -> "UnifiedResult":
    """
    强制项目约束，自动降级不合规代码
    使用去注释/字符串后的代码检查，增加算子检查，基于实际依赖判断策略降级
    """
    if not Config.POST_VALIDATE:
        return result

    factors = result.factors if isinstance(result.factors, list) else []

    # 记录每个因子的可实现状态（用于策略依赖判断）
    factor_impl_status = {}  # factor_name -> can_implement

    for f in factors:
        if not isinstance(f, dict):
            continue

        factor_name = f.get("factor_name", "")
        can = bool(f.get("can_implement", False))
        code = f.get("code") or ""
        reason = f.get("reason") or ""

        if can:
            violations: list[str] = []

            # 去除注释和字符串后再检查
            code_stripped = _strip_comments_and_strings(code)

            if "```" in code:
                violations.append("code包含markdown代码块标记```")

            for pat, label in _FORBIDDEN_CODE_PATTERNS:
                if pat.search(code_stripped):
                    violations.append(f"使用了禁止的pandas方法 {label}")

            # 检查禁止的第三方库导入
            for pat, label in _FORBIDDEN_IMPORTS:
                if pat.search(code):
                    violations.append(f"使用了禁止的第三方库 {label}")

            # 检查算子使用
            operator_violations = _check_operator_imports(code)
            violations.extend(operator_violations)

            if violations:
                f["can_implement"] = False
                f["code"] = ""
                suffix = "AUTO_DOWNGRADE: " + "; ".join(violations)
                f["reason"] = (reason.strip() + " " if reason.strip() else "") + suffix
                factor_impl_status[factor_name] = False
            else:
                factor_impl_status[factor_name] = True
        else:
            factor_impl_status[factor_name] = False
            if str(code).strip():
                f["code"] = ""
                suffix = "AUTO_FIX: can_implement=false 但 code 非空，已清空"
                f["reason"] = (reason.strip() + " " if reason.strip() else "") + suffix

    s = result.strategy if isinstance(result.strategy, dict) else {}
    can_s = bool(s.get("can_implement", False))
    s_code = s.get("code") or ""
    s_reason = s.get("reason") or ""

    if can_s:
        s_violations: list[str] = []

        # 去除注释和字符串后再检查
        s_code_stripped = _strip_comments_and_strings(s_code)

        if "```" in s_code:
            s_violations.append("code包含markdown代码块标记```")

        for pat, label in _FORBIDDEN_CODE_PATTERNS:
            if pat.search(s_code_stripped):
                s_violations.append(f"使用了禁止的pandas方法 {label}")

        # 检查禁止的第三方库导入
        for pat, label in _FORBIDDEN_IMPORTS:
            if pat.search(s_code):
                s_violations.append(f"使用了禁止的第三方库 {label}")

        fnames = s.get("factor_names", [])
        if not isinstance(fnames, list) or any(not isinstance(x, str) for x in fnames):
            s_violations.append("factor_names不是string数组")

        # 检查策略依赖的因子是否都可实现
        if isinstance(fnames, list):
            for fn in fnames:
                base_name = fn.split('_')[0] if '_' in fn else fn
                for factor_name, impl in factor_impl_status.items():
                    if not impl:
                        if base_name.lower() in factor_name.lower() or factor_name.lower() in fn.lower():
                            s_violations.append(f"依赖的因子 {factor_name} 不可实现")
                            break

        if s_violations:
            s["can_implement"] = False
            s["code"] = ""
            suffix = "AUTO_DOWNGRADE: " + "; ".join(s_violations)
            s["reason"] = (s_reason.strip() + " " if s_reason.strip() else "") + suffix

    if not s.get("can_implement", False) and str(s_code).strip():
        s["code"] = ""
        suffix = "AUTO_FIX: can_implement=false 但 code 非空，已清空"
        s["reason"] = (s_reason.strip() + " " if s_reason.strip() else "") + suffix

    result.strategy = s
    return result


# ============ 核心函数 ============

def _extract_json_candidates(raw: str) -> list:
    """从原始响应中提取可能的JSON候选"""
    candidates = []
    # 1) fenced blocks
    for m in re.finditer(r"```(?:json)?\s*(.*?)```", raw, flags=re.I | re.S):
        inner = m.group(1).strip()
        if inner:
            candidates.append(inner)
    # 2) outermost object
    obj_start, obj_end = raw.find("{"), raw.rfind("}") + 1
    if obj_start != -1 and obj_end > obj_start:
        candidates.append(raw[obj_start:obj_end].strip())
    # 3) outermost array
    arr_start, arr_end = raw.find("["), raw.rfind("]") + 1
    if arr_start != -1 and arr_end > arr_start:
        candidates.append(raw[arr_start:arr_end].strip())
    candidates.append(raw.strip())
    # 去重
    out, seen = [], set()
    for c in candidates:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def parse_response(content: str) -> UnifiedResult:
    """解析LLM响应"""
    raw = content.strip()
    last_err = None

    for c in _extract_json_candidates(raw):
        try:
            try:
                data = json.loads(c)
            except json.JSONDecodeError:
                data = json.loads(repair_json(c))
            return UnifiedResult.model_validate(data)
        except Exception as e:
            last_err = e
            continue

    raise ValueError(f"JSON解析失败: {last_err}\n原始内容: {raw[:500]}")


async def generate_code(
    strategy: dict,
    strategy_type: str,
    model: str = None,
    max_retries: int = None,
    timeout: int = None
) -> tuple[UnifiedResult, dict]:
    """为单个策略生成代码，支持错误反馈重试"""
    if model is None:
        model = Config.OPENROUTER_MODEL
    if max_retries is None:
        max_retries = Config.MAX_RETRIES
    if timeout is None:
        timeout = Config.TIMEOUT

    # 构建因子信息
    factors_info = ""
    if "factors" in strategy:
        for i, f in enumerate(strategy["factors"], 1):
            factors_info += f"\n{i}. {f.get('factor_name', '')}: {f.get('factor_definition', '')}"

    base_prompt = UNIFIED_PROMPT.format(
        ops=OPERATORS_DESC,
        example=get_example_for_type(strategy_type),
        project_refs=PROJECT_REFS,
        strategy_name=strategy.get("strategy_name", ""),
        strategy_type=strategy_type,
        logic=strategy.get("strategy_logic", "")[:1500],
        factors_info=factors_info,
        output_contract=get_output_contract(strategy_type)
    )

    usage_info = {"cost": 0.0, "prompt_tokens": 0, "completion_tokens": 0}
    last_error = None  # 保存上一次的错误

    async with httpx.AsyncClient(timeout=float(timeout)) as client:
        for attempt in range(max_retries):
            try:
                # 构建重试提示（如果有上一次的错误）
                if last_error and attempt > 0:
                    retry_hints = []

                    # 根据错误类型提供具体修复建议
                    err_str = str(last_error)
                    if "factors" in err_str and "数量不匹配" in err_str:
                        retry_hints.append("- 确保 factors 数组长度与输入因子数量完全一致")
                    if "factor_name" in err_str and "必须等于" in err_str:
                        retry_hints.append("- 每个 factor 的 factor_name 必须与输入的因子名完全相同，不能修改")
                    if "can_implement=true 但 code 为空" in err_str:
                        retry_hints.append("- 如果 can_implement=true，必须提供完整的 code")
                    if "can_implement=false 但 code 非空" in err_str:
                        retry_hints.append("- 如果 can_implement=false，code 必须为空字符串")
                    if "factor_names 为空" in err_str:
                        retry_hints.append("- 策略的 factor_names 必须列出所有使用的因子列名")
                    if "禁止的pandas方法" in err_str:
                        retry_hints.append("- 禁止使用 .shift()/.rolling()/.ewm()/.pct_change()/.corr()/.cov()，请使用 src.operator 中的算子")
                    if "禁止的第三方库" in err_str:
                        retry_hints.append("- 禁止使用 scipy/statsmodels/sklearn/torch/tensorflow，只能用 pandas/numpy/pydantic")
                    if "JSON" in err_str or "解析" in err_str:
                        retry_hints.append("- 确保输出是有效的 JSON 格式，不要有多余的文字说明")
                        retry_hints.append("- 不要在 JSON 外添加 markdown 代码块标记")

                    hints_text = "\n".join(retry_hints) if retry_hints else "- 请仔细检查输出格式"

                    prompt = (
                        f"{base_prompt}\n\n"
                        f"---\n"
                        f"**RETRY ATTEMPT {attempt + 1}/{max_retries}**\n\n"
                        f"Previous attempt failed. Error details:\n"
                        f"```\n"
                        f"Type: {type(last_error).__name__}\n"
                        f"Message: {str(last_error)[:800]}\n"
                        f"```\n\n"
                        f"**How to fix:**\n"
                        f"{hints_text}\n\n"
                        f"Please fix the issue and output valid JSON.\n"
                    )
                else:
                    prompt = base_prompt

                messages = [{"role": "user", "content": prompt}]

                request_body = {
                    "model": model,
                    "messages": messages,
                    "max_tokens": 8000,
                }

                # 添加 Extended Thinking (如果配置了)
                if (
                    Config.OPENROUTER_THINKING_EFFORT
                    and Config.OPENROUTER_THINKING_EFFORT != "off"
                ):
                    request_body["reasoning"] = {
                        "effort": Config.OPENROUTER_THINKING_EFFORT
                    }

                response = await client.post(
                    f"{Config.OPENROUTER_API_BASE}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {Config.OPENROUTER_API_KEY}",
                        "Content-Type": "application/json"
                    },
                    json=request_body
                )
                response.raise_for_status()
                result = response.json()

                if "usage" in result:
                    usage = result["usage"]
                    usage_info["cost"] += usage.get("cost", 0.0)
                    usage_info["prompt_tokens"] += usage.get("prompt_tokens", 0)
                    usage_info["completion_tokens"] += usage.get("completion_tokens", 0)

                if "error" in result:
                    raise ValueError(f"API错误: {result['error']}")

                if "choices" in result and result["choices"]:
                    content = result["choices"][0]["message"]["content"]
                else:
                    raise ValueError(f"无法解析响应")

                # 解析响应
                parsed_result = parse_response(content)

                # 应用后验证：检查是否有违规，如果有则抛出异常触发重试
                validated_result = _enforce_project_constraints(parsed_result, strategy_type)

                # 检查是否有 AUTO_DOWNGRADE（说明有违规被降级）
                has_downgrade = False
                downgrade_reasons = []

                for f in validated_result.factors:
                    if isinstance(f, dict) and "AUTO_DOWNGRADE" in (f.get("reason") or ""):
                        has_downgrade = True
                        downgrade_reasons.append(f"Factor {f.get('factor_name')}: {f.get('reason')}")

                if isinstance(validated_result.strategy, dict) and "AUTO_DOWNGRADE" in (validated_result.strategy.get("reason") or ""):
                    has_downgrade = True
                    downgrade_reasons.append(f"Strategy: {validated_result.strategy.get('reason')}")

                # 如果有降级且不是最后一次尝试，触发重试
                if has_downgrade and attempt < max_retries - 1:
                    last_error = ValueError("代码违规被降级: " + "; ".join(downgrade_reasons))
                    print(f"  [重试 {attempt + 1}/{max_retries}] 代码违规，触发重试...")
                    await asyncio.sleep(1)
                    continue

                return validated_result, usage_info

            except httpx.HTTPStatusError as e:
                last_error = e
                print(f"  [HTTP错误 {attempt + 1}/{max_retries}] {e.response.status_code}")
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(2 ** attempt)
            except httpx.TransportError as e:
                last_error = e
                err_msg = str(e)[:200]
                print(f"  [网络错误 {attempt + 1}/{max_retries}] {type(e).__name__}: {err_msg}")
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(2 ** attempt)
            except Exception as e:
                last_error = e
                err_msg = str(e)[:200]
                print(f"  [重试 {attempt + 1}/{max_retries}] {type(e).__name__}: {err_msg}")
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(1)

    raise RuntimeError("代码生成失败")


async def process_batch(
    strategies: list,
    strategy_type: str,
    concurrency: int = None
) -> tuple[list, dict]:
    """批量处理策略"""
    if concurrency is None:
        concurrency = Config.CONCURRENCY

    paths = Config.get_output_paths(strategy_type)
    checkpoint_path = paths["checkpoint"]

    # 加载断点
    checkpoint = {}
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                checkpoint = json.load(f)
            print(f"[OK] 加载断点，已处理: {len(checkpoint)} 条")
        except Exception as e:
            print(f"[WARN] 加载断点失败: {e}")

    total = len(strategies)
    semaphore = asyncio.Semaphore(concurrency)
    completed = [0]
    results_lock = asyncio.Lock()

    total_usage = {"total_cost": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0}
    stats = {"success": 0, "fail": 0, "can_implement": 0}

    async def save_checkpoint():
        async with results_lock:
            try:
                # 原子写入：先写临时文件，再替换
                tmp_path = checkpoint_path.with_suffix(".json.tmp")
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(checkpoint, f, ensure_ascii=False, indent=2)
                os.replace(tmp_path, checkpoint_path)
            except Exception as e:
                print(f"[WARN] 保存断点失败: {e}")

    def make_checkpoint_key(strategy: dict, idx: int) -> str:
        """生成稳定的断点key，避免策略名碰撞"""
        payload = {
            "strategy_name": strategy.get("strategy_name", ""),
            "strategy_logic": strategy.get("strategy_logic", "")[:500],
            "idx": idx
        }
        s = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]

    async def process_one(idx: int, strategy: dict) -> dict:
        async with semaphore:
            completed[0] += 1
            progress = completed[0]

            strategy_name = strategy.get("strategy_name", "")[:40]
            key = make_checkpoint_key(strategy, idx)

            # 检查断点
            if key in checkpoint:
                cached = checkpoint[key]
                if cached.get("success"):
                    async with results_lock:
                        stats["success"] += 1
                        if cached.get("can_implement"):
                            stats["can_implement"] += 1
                    return cached
                # 失败的重试

            print(f"[{progress}/{total}] 生成: {strategy_name}...")

            if progress > 1 and Config.REQUEST_DELAY > 0:
                await asyncio.sleep(Config.REQUEST_DELAY)

            try:
                result, usage_info = await generate_code(strategy, strategy_type)

                can_impl = result.strategy.get("can_implement", False) if isinstance(result.strategy, dict) else False

                result_dict = {
                    "success": True,
                    "strategy_name": strategy.get("strategy_name", ""),
                    "strategy_type": strategy_type,
                    "factors": [f.model_dump() if hasattr(f, 'model_dump') else f for f in result.factors],
                    "strategy": result.strategy.model_dump() if hasattr(result.strategy, 'model_dump') else result.strategy,
                    "can_implement": can_impl,
                    "usage": usage_info
                }

                async with results_lock:
                    total_usage["total_cost"] += usage_info.get("cost", 0.0)
                    total_usage["total_prompt_tokens"] += usage_info.get("prompt_tokens", 0)
                    total_usage["total_completion_tokens"] += usage_info.get("completion_tokens", 0)
                    stats["success"] += 1
                    if can_impl:
                        stats["can_implement"] += 1

                status = "✓" if can_impl else "✗"
                print(f"[{progress}/{total}] {status} {strategy_name}")

            except Exception as e:
                result_dict = {
                    "success": False,
                    "strategy_name": strategy.get("strategy_name", ""),
                    "strategy_type": strategy_type,
                    "error": str(e),
                    "can_implement": False
                }
                async with results_lock:
                    stats["fail"] += 1
                print(f"[{progress}/{total}] FAIL: {strategy_name} - {e}")

            # 保存断点
            async with results_lock:
                checkpoint[key] = result_dict
            await save_checkpoint()

            return result_dict

    print(f"开始处理 {strategy_type} 策略，共 {total} 条，并发数: {concurrency}")
    print("-" * 50)

    try:
        tasks = [process_one(idx, s) for idx, s in enumerate(strategies)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        await save_checkpoint()

    # 过滤异常
    valid_results = []
    for r in results:
        if isinstance(r, Exception):
            stats["fail"] += 1
        elif isinstance(r, dict):
            valid_results.append(r)

    print("\n" + "=" * 50)
    print(f"{strategy_type} 处理完成")
    print("=" * 50)
    print(f"成功: {stats['success']}")
    print(f"失败: {stats['fail']}")
    print(f"可实现: {stats['can_implement']}")
    print(f"费用: ${total_usage['total_cost']:.4f}")

    return valid_results, total_usage


async def main(strategy_type: str = None):
    """主函数"""
    print("=" * 60)
    print("SFT Code Generator V4 - 多策略类型支持")
    print("=" * 60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"模型: {Config.OPENROUTER_MODEL}")
    print()

    if not Config.OPENROUTER_API_KEY:
        print("[ERROR] 未设置 OPENROUTER_API_KEY")
        return

    # 读取输入
    print(f"读取输入: {Config.INPUT_FILE}")
    with open(Config.INPUT_FILE, "r", encoding="utf-8") as f:
        all_strategies = json.load(f)
    print(f"总策略数: {len(all_strategies)}")

    # 按类型分组
    allowed_types = ("single", "multi_trading", "portfolio")
    by_type = {"single": [], "multi_trading": [], "portfolio": []}
    unknown_type = []
    for s in all_strategies:
        st = s.get("strategy_type")
        if st not in allowed_types:
            unknown_type.append(s)
            continue
        by_type[st].append(s)

    print(f"  single: {len(by_type['single'])}")
    print(f"  multi_trading: {len(by_type['multi_trading'])}")
    print(f"  portfolio: {len(by_type['portfolio'])}")
    if unknown_type:
        print(f"  [WARN] 未知类型: {len(unknown_type)} 条（已跳过）")
    print()

    # 校验命令行参数
    if strategy_type and strategy_type not in allowed_types:
        print(f"[ERROR] 无效的 strategy_type={strategy_type}，必须是 {allowed_types} 之一")
        return

    # 处理指定类型或全部
    types_to_process = [strategy_type] if strategy_type else list(allowed_types)

    for st in types_to_process:
        if st not in by_type or not by_type[st]:
            print(f"[SKIP] {st}: 无策略")
            continue

        strategies = by_type[st]
        if Config.LIMIT:
            strategies = strategies[:Config.LIMIT]

        results, usage = await process_batch(strategies, st)

        # 保存结果
        paths = Config.get_output_paths(st)

        # JSONL
        with open(paths["jsonl"], "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"输出: {paths['jsonl']}")

    print()
    print("=" * 60)
    print("全部完成")
    print("=" * 60)


if __name__ == "__main__":
    import sys
    strategy_type = sys.argv[1] if len(sys.argv) > 1 else None
    asyncio.run(main(strategy_type))
