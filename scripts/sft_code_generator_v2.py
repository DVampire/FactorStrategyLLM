"""
SFT Code Generator V2 - 一次API调用同时生成因子代码和策略代码
"""
import httpx
import json
import asyncio
import os
import re
from pathlib import Path
from datetime import datetime
from typing import Type, TypeVar
from pydantic import BaseModel, Field
from json_repair import repair_json
import pandas as pd

from dotenv import load_dotenv
load_dotenv(verbose=True)


class Config:
    # Claude API Provider切换: "aws" 或 "droid"
    CLAUDE_PROVIDER = os.getenv("CLAUDE_PROVIDER", "droid")

    # AWS Claude
    CLAUDE_AWS_URL = os.getenv("CLAUDE_AWS_URL", "")
    CLAUDE_AWS_KEY = os.getenv("CLAUDE_AWS_KEY", "")
    CLAUDE_AWS_MODEL = os.getenv("CLAUDE_AWS_MODEL", "claude-opus-4-5")

    # Droid Claude (思考模型)
    CLAUDE_DROID_URL = os.getenv("CLAUDE_DROID_URL", "")
    CLAUDE_DROID_KEY = os.getenv("CLAUDE_DROID_KEY", "")
    CLAUDE_DROID_MODEL = os.getenv("CLAUDE_DROID_MODEL", "claude-opus-4-5-thinking")

    @classmethod
    def get_claude_config(cls):
        if cls.CLAUDE_PROVIDER == "aws":
            return cls.CLAUDE_AWS_URL, cls.CLAUDE_AWS_KEY, cls.CLAUDE_AWS_MODEL
        else:
            return cls.CLAUDE_DROID_URL, cls.CLAUDE_DROID_KEY, cls.CLAUDE_DROID_MODEL

    # OpenRouter API (备用)
    OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
    OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemini-3-flash-preview")  # 使用preview版本，支持结构化输出

    USE_API = "claude"

    # 如果你的 Claude 网关/转发不支持 structured outputs，请保持为 0
    CLAUDE_USE_STRUCTURED_OUTPUT = os.getenv("CLAUDE_USE_STRUCTURED_OUTPUT", "0").lower() in (
        "1",
        "true",
        "yes",
        "y",
        "on",
    )

    # 保存解析失败的原始输出，便于排查
    SAVE_RAW_FAILURES = os.getenv("SFT_SAVE_RAW_FAILURES", "1").lower() in (
        "1",
        "true",
        "yes",
        "y",
        "on",
    )

    # 解析成功后再做一次“项目约束”校验：发现违规则自动降级为不可实现
    POST_VALIDATE = os.getenv("SFT_POST_VALIDATE", "1").lower() in (
        "1",
        "true",
        "yes",
        "y",
        "on",
    )

    CONCURRENCY = 3  # 降低并发避免429
    MAX_RETRIES = 3
    TIMEOUT = 300  # 增加超时时间，因为一次生成更多内容
    REQUEST_DELAY = 2  # 增加请求间隔

    LIMIT = None

    # 输入文件：优先使用JSON格式
    INPUT_FILE_JSON = Path(__file__).parent.parent / "data/SFT/processed/factor_classified_normalized.json"
    INPUT_FILE_MERGED = Path(__file__).parent.parent / "data/SFT/processed/factor_classified_merged.xlsx"
    INPUT_FILE_NORMALIZED = Path(__file__).parent.parent / "data/SFT/processed/factor_classified_normalized.xlsx"
    INPUT_FILE_ORIGINAL = Path(__file__).parent.parent / "data/SFT/processed/factor_classified.xlsx"

    @classmethod
    def get_input_file(cls):
        """按优先级选择输入文件"""
        # 优先级：JSON > 合并后 > 规范化 > 原始
        if cls.INPUT_FILE_JSON.exists():
            return cls.INPUT_FILE_JSON
        if cls.INPUT_FILE_MERGED.exists():
            return cls.INPUT_FILE_MERGED
        if cls.INPUT_FILE_NORMALIZED.exists():
            return cls.INPUT_FILE_NORMALIZED
        return cls.INPUT_FILE_ORIGINAL

    OUTPUT_DIR = Path(__file__).parent.parent / "data/SFT/processed/output"
    CHECKPOINT_FILE = OUTPUT_DIR / "sft_v2_checkpoint.json"
    RAW_FAILURE_DIR = OUTPUT_DIR / "sft_v2_raw_failures"

    @classmethod
    def get_output_paths(cls):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return {
            "json": cls.OUTPUT_DIR / f"sft_data_v2_{timestamp}.json",
            "excel": cls.OUTPUT_DIR / f"sft_data_v2_{timestamp}.xlsx"
        }


# ============ Prompt模板 ============

OPERATORS_DESC = """
## 可用算子 (from src.operator import ...)

### 算术运算
- abs(x) -> pd.Series: 绝对值
- add(x, y) -> pd.Series: 加法
- divide(x, y) -> pd.Series: 除法
- log(x) -> pd.Series: 自然对数
- max(x, y, *args) -> pd.Series: 逐元素最大值
- min(x, y, *args) -> pd.Series: 逐元素最小值
- multiply(x, y) -> pd.Series: 乘法
- power(x, y) -> pd.Series: 幂运算
- sign(x) -> pd.Series: 符号函数
- sqrt(x) -> pd.Series: 平方根

### 时间序列运算
- delay(x, period) -> pd.Series: 滞后period期
- delta(x, period) -> pd.Series: 当前值与period期前的差值
- ts_sum(x, period) -> pd.Series: 滚动求和
- ts_mean(x, period) -> pd.Series: 滚动均值
- ts_max(x, period) -> pd.Series: 滚动最大值
- ts_min(x, period) -> pd.Series: 滚动最小值
- ts_stddev(x, period) -> pd.Series: 滚动标准差
- ts_corr(x, y, period) -> pd.Series: 滚动相关系数
- ts_rank(x, period) -> pd.Series: 滚动窗口内百分位排名
- ts_zscore(x, period) -> pd.Series: 滚动Z-score

### 逻辑运算
- if_else(cond, y, z) -> numpy.ndarray: 条件选择（注意：`src.operator.ops.if_else` 实现基于 `np.where(...)`，返回 ndarray；如需 `pd.Series` 请用 `pd.Series(if_else(...), index=df.index)` 包装）
- lt, le, eq, gt, ge, ne: 比较运算符

### 向量运算
- rank(x) -> pd.Series: 百分位排名
- zscore(x) -> pd.Series: Z-score标准化
- normalize(x) -> pd.Series: 归一化到[0,1]
"""

UNIFIED_EXAMPLE = '''
## 完整示例：EMA交叉策略

### 因子代码
```python
import pandas as pd
from pydantic import Field
from typing import List
from src.factor.types import Factor

class EMA(Factor):
    type: str = Field(default="ema", description="The type of the factor")
    expression: str = Field(default="ema = ema(close, period)", description="The expression of the factor")
    description: str = Field(default="Exponential Moving Average indicator", description="The description of the factor")
    names: List[str] = Field(default=["ema_20", "ema_50"], description="The returned names of the factors")

    def __init__(self, periods: List[int] = [20, 50], **kwargs):
        super().__init__(**kwargs)
        self.periods = periods
        self.names = [f"ema_{p}" for p in periods]  # 命名规则: ema_{period}

    async def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        for p in self.periods:
            multiplier = 2.0 / (p + 1)
            ema = pd.Series(index=df.index, dtype=float)
            ema.iloc[0] = df["close"].iloc[0]
            for i in range(1, len(df)):
                ema.iloc[i] = (df["close"].iloc[i] - ema.iloc[i-1]) * multiplier + ema.iloc[i-1]
            df[f"ema_{p}"] = ema  # 使用相同命名规则
        return df[self.names]
```

### 策略代码
```python
from typing import List, Dict, Any
from pydantic import Field
import pandas as pd
from src.strategy.types import Strategy

class EMACrossoverStrategy(Strategy):
    name: str = Field(default="ema_crossover", description="The name of the strategy")
    description: str = Field(default="EMA crossover strategy", description="The description of the strategy")
    factor_names: List[str] = Field(default=["ema_20", "ema_50"], description="The names of the factors")

    periods: List[int] = Field(default=[20, 50], description="EMA periods")

    def __init__(self, periods: List[int] = [20, 50], **kwargs):
        super().__init__(**kwargs)
        self.periods = periods
        # 动态生成factor_names，与因子命名规则一致
        self.factor_names = [f"ema_{p}" for p in periods]

    async def __call__(self, df: pd.DataFrame) -> Dict[str, Any]:
        short_col = f"ema_{self.periods[0]}"  # 动态构造列名
        long_col = f"ema_{self.periods[1]}"

        current = df.iloc[-1]
        short_val = current[short_col]
        long_val = current[long_col]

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

**关键点：因子和策略使用相同的参数和命名规则 `ema_{period}`**

## 完整示例：if_else 返回值处理（适配 src.operator.ops.py）

### 因子代码（OBV MA）
```python
import pandas as pd
from pydantic import Field
from typing import List
from src.factor.types import Factor
from src.operator import delay, ge, if_else, ts_mean

class OBVIndicator(Factor):
    type: str = Field(default="obv", description="The type of the factor")
    expression: str = Field(default="obv_ma = ts_mean(obv, period)", description="The expression of the factor")
    description: str = Field(default="OBV moving averages", description="The description of the factor")
    names: List[str] = Field(default=["obv_ma_1_9_short", "obv_ma_1_9_long"], description="The returned names of the factors")

    def __init__(self, short_periods: List[int] = [1, 2, 3], long_periods: List[int] = [9, 12], **kwargs):
        super().__init__(**kwargs)
        self.short_periods = short_periods
        self.long_periods = long_periods
        self.names = []
        for s in short_periods:
            for l in long_periods:
                self.names.append(f"obv_ma_{s}_{l}_short")
                self.names.append(f"obv_ma_{s}_{l}_long")

    async def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]
        volume = df["volume"]
        prev_close = delay(close, 1)

        # 关键：if_else 实现返回 ndarray，不能直接 .iloc；需要包成 pd.Series 并保留 index
        direction = pd.Series(if_else(ge(close, prev_close), 1.0, -1.0), index=df.index)
        direction.iloc[0] = 1.0

        obv = (volume * direction).cumsum()
        out = pd.DataFrame(index=df.index)
        for s in self.short_periods:
            for l in self.long_periods:
                out[f"obv_ma_{s}_{l}_short"] = ts_mean(obv, s)
                out[f"obv_ma_{s}_{l}_long"] = ts_mean(obv, l)
        return out[self.names]
```

### 策略代码（OBV MA 交叉）
```python
from typing import List, Dict, Any
from pydantic import Field
import pandas as pd
from src.strategy.types import Strategy

class OBVTrendStrategy(Strategy):
    name: str = Field(default="obv_trend", description="The name of the strategy")
    description: str = Field(default="OBV trend strategy based on MA crossover", description="The description of the strategy")
    factor_names: List[str] = Field(default=["obv_ma_1_9_short", "obv_ma_1_9_long"], description="The names of the factors")

    short_periods: List[int] = Field(default=[1, 2, 3], description="Short MA periods for OBV")
    long_periods: List[int] = Field(default=[9, 12], description="Long MA periods for OBV")
    selected_short: int = Field(default=1, description="Selected short period")
    selected_long: int = Field(default=9, description="Selected long period")

    def __init__(self, short_periods: List[int] = [1, 2, 3], long_periods: List[int] = [9, 12], selected_short: int = 1, selected_long: int = 9, **kwargs):
        super().__init__(**kwargs)
        self.short_periods = short_periods
        self.long_periods = long_periods
        self.selected_short = selected_short
        self.selected_long = selected_long
        self.factor_names = []
        for s in short_periods:
            for l in long_periods:
                self.factor_names.append(f"obv_ma_{s}_{l}_short")
                self.factor_names.append(f"obv_ma_{s}_{l}_long")

    async def __call__(self, df: pd.DataFrame) -> Dict[str, Any]:
        short_col = f"obv_ma_{self.selected_short}_{self.selected_long}_short"
        long_col = f"obv_ma_{self.selected_short}_{self.selected_long}_long"
        current = df.iloc[-1]

        if pd.isna(current[short_col]) or pd.isna(current[long_col]):
            return {"signal": 0, "position": 0.0}
        signal = 1 if current[short_col] >= current[long_col] else -1
        return {"signal": signal, "position": 1.0}
```
'''

def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8", errors="ignore")


def _extract_top_level_def(text: str, func_name: str) -> str:
    start = text.find(f"def {func_name}(")
    if start == -1:
        return ""

    m = re.search(r"^def \w+\(", text[start + 1:], flags=re.M)
    if not m:
        return text[start:].rstrip()

    end = start + 1 + m.start()
    return text[start:end].rstrip()


def _extract_class_block(text: str, class_name: str, stop_class_name: str) -> str:
    start = text.find(f"class {class_name}(")
    if start == -1:
        start = text.find(f"class {class_name}:")
    if start == -1:
        return ""

    end = text.find(f"class {stop_class_name}", start + 1)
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

UNIFIED_PROMPT = """你是量化因子和策略开发专家。根据策略信息，同时生成因子代码和策略代码。

{ops}

{example}

{project_refs}

---

## 策略信息
策略名称: {strategy_name}
策略逻辑: {logic}

### 因子列表:
{factors_info}

## 关键要求（务必严格遵守）

### 0. 数据与“可实现性”底线（最重要）
- 你**只能**使用**单资产**OHLCV数据（open/high/low/close/volume）以及时间索引。
- 如果原始定义需要任何外部数据（如：期货/现货两条价格曲线、不同到期日合约、利率/宏观指标、市场收益R_mt、行业/多股票横截面、基本面等），必须 `can_implement=false` 且 `code=""`。
- **严禁代理变量/偷换概念/近似替代**：不允许用 open 近似现货、用 close 近似期货、用单资产收益近似市场收益、用分位数/经验规则替代 MLE/回归估计等。
- **严禁“自作主张补全/简化”**：如果原文需要关键可执行细节但未给出（例如：7,846条规则的具体定义/清单、训练目标/损失、回归方程系数、完整算法步骤等），你不能自行发明规则库或用 MA 交叉等“合理简化”来替代；必须 `can_implement=false` 且 `code=""`。
- 如果你在解释中出现 “proxy / approximate / simplified / 近似 / 替代 / 用…代替 / 经验规则” 等字样，说明无法严格实现：必须 `can_implement=false` 且 `code=""`。
- 即使 `can_implement=false`，也必须把 `class_name / factor_type(or strategy_name) / reason / naming_pattern` 填写为非空字符串（不可实现时 `naming_pattern` 可以写 `"N/A"`；`params` 可以是 `{{}}`）。**不允许空字符串**。

### 1. 因子代码要求
- 只需OHLCV数据(open/high/low/close/volume)可计算则can_implement=True
- 需要外部数据(如期货价格、现货价格、利率、宏观指标、多股票数据等)则can_implement=False，code=""
- **诚实评估**: 只要原始定义依赖的数据/步骤不在OHLCV里，就必须标记为不可实现
- 类名用PascalCase, factor_type用snake_case
- 使用参数化设计，在`__init__`中动态生成`self.names`
- 命名规则要清晰，如 `factor_type_{{param1}}_{{param2}}`
- **时间序列运算必须使用 `src.operator` 算子**（例如：delay/delta/ts_mean/ts_sum/ts_stddev/ts_corr/ts_rank/ts_zscore/if_else/lt/le/eq/gt/ge/ne 等）。
- **禁止**使用 pandas 的时间序列便捷方法：`.pct_change()`, `.shift()`, `.rolling()`, `.ewm()`, `.expanding()`, `.corr()`, `.cov()` 等；如果需要收益率，请用 `divide(close, delay(close,1)) - 1` 这种形式。
- 例如：SMA/MA/rolling mean 一律用 `ts_mean(close, period)`，不要写 `close.rolling(window=period).mean()`。
- 如果代码里调用了某个算子（例如 `delay(`），必须在 `from src.operator import ...` 中显式导入它；导入列表必须与实际使用一致。
- `params` 字段必须输出为**标准JSON类型**（数字/数组/对象），不要把数值写成字符串，例如：
  - ✅ `"params": {{"periods":[21,63,252], "vol_window":63, "target_vol":0.10}}`
  - ❌ `"params": {{"periods":"[21,63,252]", "vol_window":"63"}}`
- 如果存在浮点参数参与列名，请统一把 `.` 替换为 `_`（例如 1.0 -> "1_0"），并保证策略侧列名完全一致。

### 2. 策略代码要求
- **参数同步**: 策略参数必须与因子参数一致
- **动态列名**: 在`__init__`中用相同命名规则生成`self.factor_names`
- 在`__call__`中用相同规则动态构造列名访问数据
- 返回signal(-1/0/1)和position
- 策略里**不得**重新计算因子（只能读取 `df` 里已存在的因子列）
- **策略可实现性**：只有当本策略依赖的**所有因子**都 `can_implement=True` 时，策略才允许 `can_implement=True`；否则策略必须 `can_implement=false` 且 `code=""`。

### 3. 一致性要求
- 因子生成的列名必须与策略使用的列名完全匹配
- 使用相同的参数默认值

### 4. 输出前自检（必须完成）
在输出最终JSON前，请检查并确保：
1) 输出是可解析的JSON（不要输出markdown解释/代码块外文字）。
2) 所有 `can_implement=true` 的条目：`code` 非空、且不包含 ```。
3) 所有因子/策略代码：不包含上述禁止的 pandas 方法；不包含 proxy/approx/simplified 等表述。
4) 代码中用到的 `src.operator` 算子都已正确 import。
5) 如使用 `if_else(...)`，不要对其返回值直接做 `.iloc/.index` 等 pandas 操作；如需 `pd.Series` 请用 `pd.Series(if_else(...), index=df.index)` 包装。
6) 策略 `factor_names` 与因子在默认参数下生成的 `self.names` 完全一致（含浮点格式化规则）。
若任意一条不满足：将对应因子/策略标为 `can_implement=false` 并清空 `code`。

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
            "naming_pattern": "命
            名规则如factor_{{period}}",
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


# 结构化输出 JSON Schema
UNIFIED_RESULT_SCHEMA = {
    "name": "unified_result",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "factors": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "factor_name": {"type": "string"},
                        "class_name": {"type": "string"},
                        "factor_type": {"type": "string"},
                        "code": {"type": "string"},
                        "can_implement": {"type": "boolean"},
                        "reason": {"type": "string"},
                        "naming_pattern": {"type": "string"},
                        "params": {"type": "object"}
                    },
                    "required": ["factor_name", "class_name", "factor_type", "code", "can_implement", "reason", "naming_pattern", "params"],
                    "additionalProperties": False
                }
            },
            "strategy": {
                "type": "object",
                "properties": {
                    "class_name": {"type": "string"},
                    "strategy_name": {"type": "string"},
                    "factor_names": {"type": "array", "items": {"type": "string"}},
                    "code": {"type": "string"},
                    "can_implement": {"type": "boolean"},
                    "reason": {"type": "string"}
                },
                "required": ["class_name", "strategy_name", "factor_names", "code", "can_implement", "reason"],
                "additionalProperties": False
            }
        },
        "required": ["factors", "strategy"],
        "additionalProperties": False
    }
}


T = TypeVar('T', bound=BaseModel)


def _strip_code_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        first_nl = t.find("\n")
        if first_nl != -1:
            t = t[first_nl + 1:]
    if t.endswith("```"):
        t = t[:-3].rstrip()
    return t.strip()


def _normalize_json_root(data: object) -> dict:
    if isinstance(data, dict):
        return data
    if isinstance(data, list):
        # common: model wraps the object in a single-item array
        if len(data) == 1 and isinstance(data[0], dict):
            return data[0]
        # common: list of pairs [["factors", ...], ["strategy", ...]]
        if all(isinstance(x, (list, tuple)) and len(x) == 2 and isinstance(x[0], str) for x in data):
            as_dict = dict(data)
            if isinstance(as_dict, dict):
                return as_dict
    raise ValueError(f"JSON根节点必须是object，实际是: {type(data).__name__}")


def parse_response(content: str, schema_class: Type[T]) -> T:
    """解析LLM响应"""
    raw = content.strip()

    # 多候选解析：尽量从文本中提取出真正的 JSON，而不是依赖模型“只输出JSON”的服从度
    candidates: list[str] = []

    # 1) 优先：```json ... ``` 或 ``` ... ``` 代码块内的内容（可能包含有效JSON）
    fenced = list(re.finditer(r"```(?:json)?\s*(.*?)```", raw, flags=re.I | re.S))
    for m in fenced:
        inner = m.group(1).strip()
        if inner:
            candidates.append(inner)

    # 2) 其次：如果整个内容是一个代码块，去掉 fence 后再试
    stripped = _strip_code_fences(raw)
    if stripped and stripped != raw:
        candidates.append(stripped)

    # 3) 再次：提取最外层 {...} / [...]（常见于“解释 + JSON”输出）
    obj_start = raw.find("{")
    obj_end = raw.rfind("}") + 1
    if obj_start != -1 and obj_end > obj_start:
        candidates.append(raw[obj_start:obj_end].strip())

    arr_start = raw.find("[")
    arr_end = raw.rfind("]") + 1
    if arr_start != -1 and arr_end > arr_start:
        candidates.append(raw[arr_start:arr_end].strip())

    # 4) 最后：原始文本
    candidates.append(raw)

    # 去重并保持顺序
    seen = set()
    uniq_candidates: list[str] = []
    for c in candidates:
        if c in seen:
            continue
        seen.add(c)
        uniq_candidates.append(c)

    last_err: Exception | None = None
    for c in uniq_candidates:
        try:
            try:
                data = json.loads(c)
            except Exception:
                data = json.loads(repair_json(c))

            data = _normalize_json_root(data)
            return schema_class.model_validate(data)
        except Exception as e:
            last_err = e
            continue

    snippet = raw[:200].replace("\n", "\\n")
    raise ValueError(f"无法解析为目标JSON对象，最后错误={type(last_err).__name__}: {last_err}; raw[:200]={snippet}")


# ============ 结果校验（强约束） ============

_FORBIDDEN_CODE_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\.pct_change\s*\(", re.I), ".pct_change()"),
    (re.compile(r"\.shift\s*\(", re.I), ".shift()"),
    (re.compile(r"\.rolling\s*\(", re.I), ".rolling()"),
    (re.compile(r"\.ewm\s*\(", re.I), ".ewm()"),
    (re.compile(r"\.expanding\s*\(", re.I), ".expanding()"),
    (re.compile(r"\.corr\s*\(", re.I), ".corr()"),
    (re.compile(r"\.cov\s*\(", re.I), ".cov()"),
]

_FORBIDDEN_REASON_PATTERN = re.compile(
    r"\bproxy\b|\bapprox(?:imate)?\b|\bsimplif(?:y|ied)?\b|近似|替代|代替|简化|经验规则",
    re.I,
)


def _validate_unified_against_input(result: "UnifiedResult", factor_names: list[str]) -> None:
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

    s_code = (result.strategy.get("code") or "").strip()
    if result.strategy.get("can_implement") and not s_code:
        raise ValueError("strategy can_implement=true 但 code 为空")
    if (not result.strategy.get("can_implement")) and s_code:
        raise ValueError("strategy can_implement=false 但 code 非空")


def _enforce_project_constraints(result: "UnifiedResult") -> "UnifiedResult":
    if not Config.POST_VALIDATE:
        return result

    factors = result.factors if isinstance(result.factors, list) else []
    any_factor_unimpl = False

    for f in factors:
        if not isinstance(f, dict):
            any_factor_unimpl = True
            continue

        can = bool(f.get("can_implement", False))
        code = f.get("code") or ""
        reason = f.get("reason") or ""

        if can:
            violations: list[str] = []
            if "```" in code:
                violations.append("code包含markdown代码块标记```")
            for pat, label in _FORBIDDEN_CODE_PATTERNS:
                if pat.search(code):
                    violations.append(f"使用了禁止的pandas方法 {label}")
            if _FORBIDDEN_REASON_PATTERN.search(reason):
                violations.append("reason中出现proxy/近似/替代/简化等表述")

            if violations:
                f["can_implement"] = False
                f["code"] = ""
                suffix = "AUTO_DOWNGRADE: " + "; ".join(violations)
                f["reason"] = (reason.strip() + " " if reason.strip() else "") + suffix
                any_factor_unimpl = True
        else:
            any_factor_unimpl = True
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
        if "```" in s_code:
            s_violations.append("code包含markdown代码块标记```")
        for pat, label in _FORBIDDEN_CODE_PATTERNS:
            if pat.search(s_code):
                s_violations.append(f"使用了禁止的pandas方法 {label}")
        if _FORBIDDEN_REASON_PATTERN.search(s_reason):
            s_violations.append("reason中出现proxy/近似/替代/简化等表述")

        fnames = s.get("factor_names", [])
        if not isinstance(fnames, list) or any(not isinstance(x, str) for x in fnames):
            s_violations.append("factor_names不是string数组")

        if any_factor_unimpl:
            s_violations.append("依赖的因子不可实现")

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


# ============ API调用 ============

async def call_llm(prompt: str, use_structured_output: bool = False, provider: str = None) -> str:
    """调用LLM API

    Args:
        prompt: 提示词
        use_structured_output: 是否使用结构化输出
        provider: 指定provider ("claude" 或 "openrouter")，默认使用Config.USE_API
    """
    actual_provider = provider or Config.USE_API

    async with httpx.AsyncClient(timeout=Config.TIMEOUT) as client:
        if actual_provider == "claude":
            url, key, model = Config.get_claude_config()
            headers = {
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json"
            }
            payload = {
                "model": model,
                "max_tokens": 32768,
                "messages": [{"role": "user", "content": prompt}]
            }

            # 使用结构化输出 (Claude Structured Outputs)
            if use_structured_output and Config.CLAUDE_USE_STRUCTURED_OUTPUT:
                headers["anthropic-beta"] = "structured-outputs-2025-11-13"
                payload["output_format"] = {
                    "type": "json_schema",
                    "json_schema": UNIFIED_RESULT_SCHEMA
                }

            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            result = resp.json()
            return result["content"][0]["text"]
        else:  # openrouter
            resp = await client.post(
                f"{Config.OPENROUTER_API_BASE}/chat/completions",
                headers={
                    "Authorization": f"Bearer {Config.OPENROUTER_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": Config.OPENROUTER_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    **({"response_format": {
                        "type": "json_schema",
                        "json_schema": UNIFIED_RESULT_SCHEMA
                    }} if use_structured_output else {})
                }
            )
            resp.raise_for_status()
            result = resp.json()
            return result["choices"][0]["message"]["content"]


def build_factors_info(factors: list) -> str:
    """构建因子信息字符串"""
    parts = []
    for i, f in enumerate(factors, 1):
        # 兼容两种格式
        if isinstance(f, dict):
            factor_name = f.get('factor_name', '')
            definition = f.get('factor_definition', f.get('definition', ''))[:400]
            reason = f.get('reason', '')[:300] if f.get('reason') else ""
        else:
            factor_name = ""
            definition = ""
            reason = ""

        parts.append(
            f"**因子{i}: {factor_name}**\n"
            f"- 定义: {definition}\n"
            + (f"- 设计理由: {reason}" if reason else "")
        )
    return "\n\n".join(parts)


def _safe_filename(text: str, max_len: int = 80) -> str:
    s = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "_", text).strip("_")
    return (s[:max_len] or "unnamed")


def _save_raw_failure(strategy_name: str, attempt: int, stage: str, content: str, err: Exception) -> None:
    if not Config.SAVE_RAW_FAILURES:
        return
    try:
        Config.RAW_FAILURE_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = _safe_filename(strategy_name)
        path = Config.RAW_FAILURE_DIR / f"{ts}_{safe_name}_attempt{attempt+1}_{stage}.txt"
        path.write_text(
            f"strategy_name: {strategy_name}\n"
            f"attempt: {attempt+1}\n"
            f"stage: {stage}\n"
            f"error: {type(err).__name__}: {err}\n"
            "\n"
            "----- raw content -----\n"
            f"{content}\n",
            encoding="utf-8",
            errors="ignore",
        )
    except Exception:
        # 不影响主流程
        return


async def generate_unified(strategy_data: dict) -> UnifiedResult:
    """一次API调用生成因子和策略代码"""
    factors_info = build_factors_info(strategy_data["factors"])
    expected_factor_names = [f.get("factor_name", "") for f in (strategy_data.get("factors") or [])]

    base_prompt = UNIFIED_PROMPT.format(
        ops=OPERATORS_DESC,
        example=UNIFIED_EXAMPLE,
        project_refs=PROJECT_REFS,
        strategy_name=strategy_data["strategy_name"],
        logic=str(strategy_data["logic"]),
        factors_info=factors_info
    )

    last_error = None  # 保存上一次的错误

    for attempt in range(Config.MAX_RETRIES):
        try:
            # 构建prompt：如果有上一次错误，附加到prompt末尾
            if last_error and attempt > 0:
                prompt = (
                    f"{base_prompt}\n\n"
                    f"---\n"
                    f"**RETRY ATTEMPT {attempt + 1}**: Previous attempt failed with error:\n"
                    f"Error type: {type(last_error).__name__}\n"
                    f"Error message: {str(last_error)[:500]}\n"
                    f"Please fix the issue and try again.\n"
                )
            else:
                prompt = base_prompt

            content = await call_llm(prompt, use_structured_output=False, provider="claude")
            try:
                parsed = parse_response(content, UnifiedResult)
                _validate_unified_against_input(parsed, expected_factor_names)
                return _enforce_project_constraints(parsed)
            except Exception as parse_err:
                # 保存失败记录
                _save_raw_failure(strategy_data["strategy_name"], attempt, "parse", content, parse_err)

                # 直接抛出异常，让外层重试逻辑处理（会把错误传给Claude）
                last_error = parse_err
                raise
        except httpx.HTTPStatusError as e:
            last_error = e
            print(f"  [HTTP错误 {attempt+1}/{Config.MAX_RETRIES}] {e.response.status_code}: {e}")
            if attempt == Config.MAX_RETRIES - 1:
                raise
            await asyncio.sleep(2 ** attempt)  # 指数退避
        except Exception as e:
            last_error = e
            err_msg = str(e)[:200]
            print(f"  [重试 {attempt+1}/{Config.MAX_RETRIES}] {type(e).__name__}: {err_msg}")
            if attempt == Config.MAX_RETRIES - 1:
                raise
            await asyncio.sleep(1)

    raise RuntimeError(f"generate_unified failed after {Config.MAX_RETRIES} retries")


# ============ 主处理逻辑 ============

def group_strategies(df: pd.DataFrame) -> list:
    """按策略名称分组"""
    strategies = []
    for name, group in df.groupby("策略名称", sort=False):
        factors = []
        for _, row in group.iterrows():
            factors.append({
                "factor_name": row.get("因子", ""),
                "definition": str(row.get("因子或因子策略定义", "")),
                "reason": str(row.get("策略设计理由", ""))
            })
        logic = group.iloc[0].get("策略逻辑", "") if len(group) > 0 else ""
        strategies.append({
            "strategy_name": name,
            "logic": str(logic),
            "factors": factors
        })
    return strategies


async def process_strategy(strategy_data: dict, idx: int, total: int) -> dict:
    """处理单个策略"""
    name = strategy_data["strategy_name"]
    print(f"[{idx+1}/{total}] {name[:40]}...")

    result = await generate_unified(strategy_data)

    # 整合结果
    output = {
        "strategy_name": strategy_data["strategy_name"],
        "strategy_logic": strategy_data["logic"],
        "factors": [],
        "strategy": {}
    }

    # 处理因子结果
    for i, f_orig in enumerate(strategy_data["factors"]):
        f_gen = result.factors[i] if i < len(result.factors) else {}
        if isinstance(f_gen, dict):
            output["factors"].append({
                "factor_name": f_orig["factor_name"],
                "definition": f_orig["definition"],
                "reason": f_orig["reason"],
                "generated": {
                    "class_name": f_gen.get("class_name", ""),
                    "factor_type": f_gen.get("factor_type", ""),
                    "code": f_gen.get("code", ""),
                    "can_implement": f_gen.get("can_implement", False),
                    "gen_reason": f_gen.get("reason", ""),
                    "naming_pattern": f_gen.get("naming_pattern", ""),
                    "params": f_gen.get("params", {})
                }
            })

    # 处理策略结果
    s = result.strategy if isinstance(result.strategy, dict) else {}
    output["strategy"] = {
        "class_name": s.get("class_name", ""),
        "strategy_name_gen": s.get("strategy_name", ""),
        "factor_names": s.get("factor_names", []),
        "code": s.get("code", ""),
        "can_implement": s.get("can_implement", False),
        "reason": s.get("reason", "")
    }

    status = "OK" if output["strategy"].get("can_implement") else "N/A"
    print(f"[{idx+1}/{total}] {status}: {output['strategy'].get('class_name', 'Unknown')}")

    return output


async def process_batch(strategies: list) -> list:
    """批量处理"""
    checkpoint_path = Config.CHECKPOINT_FILE
    checkpoint = {}

    if checkpoint_path.exists():
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            checkpoint = json.load(f)
        print(f"[OK] 断点: {len(checkpoint)} 条")

    total = len(strategies)
    sem = asyncio.Semaphore(Config.CONCURRENCY)
    lock = asyncio.Lock()

    async def save():
        async with lock:
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(checkpoint, f, ensure_ascii=False, indent=2)

    async def process_one(idx: int, strategy_data: dict):
        async with sem:
            key = str(idx)
            # 跳过已成功处理的（没有API错误标记的）
            if key in checkpoint and not checkpoint[key].get("_api_error", False):
                return checkpoint[key]

            await asyncio.sleep(Config.REQUEST_DELAY)
            try:
                result = await process_strategy(strategy_data, idx, total)
            except Exception as e:
                print(f"  [错误] {idx+1}: {e}")
                # 返回带有错误标记的结果，便于后续识别和重试
                result = {
                    "strategy_name": strategy_data["strategy_name"],
                    "strategy_logic": strategy_data.get("logic", ""),
                    "factors": [],
                    "strategy": {"can_implement": False, "reason": str(e)},
                    "_api_error": True,  # 标记为API/网络错误
                    "_error_type": type(e).__name__
                }

            async with lock:
                checkpoint[key] = result
            await save()
            return result

    print(f"处理 {total} 个策略, 并发 {Config.CONCURRENCY}")
    print("-" * 50)

    tasks = [process_one(i, s) for i, s in enumerate(strategies)]
    results_raw = await asyncio.gather(*tasks, return_exceptions=True)

    # 处理可能的异常
    for i, r in enumerate(results_raw):
        if isinstance(r, Exception):
            print(f"  [异常] 策略{i+1}: {r}")

    await save()

    results = []
    for i in range(total):
        if str(i) in checkpoint:
            results.append(checkpoint[str(i)])

    return results


def export_json(results: list, path: Path):
    """导出JSON"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[OK] JSON保存: {path}")


def export_excel(results: list, path: Path):
    """导出Excel"""
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, PatternFill
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

    wb = Workbook()
    ws = wb.active
    ws.title = "SFT数据V2"

    headers = [
        "策略名称", "策略逻辑",
        "因子名称", "因子定义", "因子设计理由",
        "因子类名", "因子类型", "命名规则", "因子代码", "因子可实现", "因子备注",
        "策略类名", "策略名称_生成", "依赖因子", "策略代码", "策略可实现", "策略备注"
    ]

    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    for col, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=h)
        cell.fill = header_fill
        cell.font = Font(bold=True, color="FFFFFF")

    row_num = 2
    for r in results:
        strategy_name = r["strategy_name"]
        strategy_logic = r.get("strategy_logic", "")
        strategy_info = r.get("strategy", {})

        for f in r.get("factors", []):
            gen = f.get("generated", {})

            def clean(text):
                if not text:
                    return ""
                text = ILLEGAL_CHARACTERS_RE.sub('', str(text))
                if text and text[0] in '=+-@':
                    text = "'" + text
                return text

            ws.cell(row=row_num, column=1, value=clean(strategy_name))
            ws.cell(row=row_num, column=2, value=clean(strategy_logic)[:500])
            ws.cell(row=row_num, column=3, value=clean(f.get("factor_name", "")))
            ws.cell(row=row_num, column=4, value=clean(f.get("definition", ""))[:1000])
            ws.cell(row=row_num, column=5, value=clean(f.get("reason", ""))[:500])
            ws.cell(row=row_num, column=6, value=clean(gen.get("class_name", "")))
            ws.cell(row=row_num, column=7, value=clean(gen.get("factor_type", "")))
            ws.cell(row=row_num, column=8, value=clean(gen.get("naming_pattern", "")))
            ws.cell(row=row_num, column=9, value=clean(gen.get("code", "")))
            ws.cell(row=row_num, column=10, value="是" if gen.get("can_implement") else "否")
            ws.cell(row=row_num, column=11, value=clean(gen.get("gen_reason", "")))
            ws.cell(row=row_num, column=12, value=clean(strategy_info.get("class_name", "")))
            ws.cell(row=row_num, column=13, value=clean(strategy_info.get("strategy_name_gen", "")))
            ws.cell(row=row_num, column=14, value=json.dumps(strategy_info.get("factor_names", []), ensure_ascii=False))
            ws.cell(row=row_num, column=15, value=clean(strategy_info.get("code", "")))
            ws.cell(row=row_num, column=16, value="是" if strategy_info.get("can_implement") else "否")
            ws.cell(row=row_num, column=17, value=clean(strategy_info.get("reason", "")))

            for col in range(1, 18):
                ws.cell(row=row_num, column=col).alignment = Alignment(wrap_text=True, vertical="top")

            row_num += 1

    wb.save(path)
    print(f"[OK] Excel保存: {path}")


async def main():
    print("=" * 50)
    print("SFT代码生成器 V2 (一次API调用)")
    print("=" * 50)

    Config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    input_file = Config.get_input_file()
    print(f"读取: {input_file}")

    # 根据文件类型加载数据
    if input_file.suffix == ".json":
        print("[使用JSON格式]")
        with open(input_file, "r", encoding="utf-8") as f:
            raw_strategies = json.load(f)

        # 转换字段名，统一为与Excel格式相同的结构
        strategies = []
        for s in raw_strategies:
            # 转换factors字段名：factor_definition -> definition
            factors = []
            for f in s.get("factors", []):
                factors.append({
                    "factor_name": f.get("factor_name", ""),
                    "definition": f.get("factor_definition", ""),  # 重命名
                    "reason": ""  # JSON格式中没有reason字段，设为空
                })

            strategies.append({
                "strategy_name": s.get("strategy_name", ""),
                "logic": s.get("strategy_logic", ""),  # 重命名
                "factors": factors
            })
        print(f"策略数量: {len(strategies)}")
    else:
        # Excel格式
        if input_file == Config.INPUT_FILE_MERGED:
            print("[使用合并后的数据]")
        elif input_file == Config.INPUT_FILE_NORMALIZED:
            print("[使用规范化后的数据]")

        df = pd.read_excel(input_file)
        print(f"原始: {len(df)} 行")

        # 筛选传统+单股（仅对原始文件需要）
        if input_file == Config.INPUT_FILE_ORIGINAL:
            if "是否深度学习" in df.columns and "是否多股策略" in df.columns:
                df = df[(df["是否深度学习"] == "否") & (df["是否多股策略"] == "否")].copy()
                print(f"筛选后 (传统+单股): {len(df)} 行")

        # 去重
        cols = ["策略名称", "因子", "因子或因子策略定义"]
        cols = [c for c in cols if c in df.columns]
        df = df.drop_duplicates(subset=cols).reset_index(drop=True)
        print(f"去重后: {len(df)} 行")

        # 分组
        strategies = group_strategies(df)

    single = sum(1 for s in strategies if len(s["factors"]) == 1)
    multi = sum(1 for s in strategies if len(s["factors"]) > 1)
    print(f"策略数量: {len(strategies)} (单因子: {single}, 多因子: {multi})")

    # 限制数量
    if Config.LIMIT is not None:
        strategies = strategies[:Config.LIMIT]
        print(f"[限制] 只处理前 {Config.LIMIT} 个策略")
    print("-" * 50)

    # 处理
    results = await process_batch(strategies)

    # 统计
    print("\n" + "=" * 50)
    print("统计")
    print("=" * 50)
    factor_ok = sum(1 for r in results for f in r.get("factors", []) if f.get("generated", {}).get("can_implement"))
    factor_total = sum(len(r.get("factors", [])) for r in results)
    strategy_ok = sum(1 for r in results if r.get("strategy", {}).get("can_implement"))

    # 统计API错误数量
    api_errors = sum(1 for r in results if r.get("_api_error", False))

    print(f"因子: {factor_ok}/{factor_total} 可实现")
    print(f"策略: {strategy_ok}/{len(results)} 可实现")

    if api_errors > 0:
        print(f"API/网络错误: {api_errors} 个策略失败")
        # 列出失败的策略名称
        failed_names = [r["strategy_name"][:50] for r in results if r.get("_api_error", False)]
        for name in failed_names[:10]:  # 最多显示10个
            print(f"  - {name}")
        if len(failed_names) > 10:
            print(f"  ... 还有 {len(failed_names) - 10} 个")

    # 导出前清理内部标记字段
    for r in results:
        r.pop("_api_error", None)
        r.pop("_error_type", None)

    # 导出（带时间戳）
    output_paths = Config.get_output_paths()
    export_json(results, output_paths["json"])
    export_excel(results, output_paths["excel"])

    # 只有没有API错误时才清理断点
    if Config.CHECKPOINT_FILE.exists():
        if api_errors == 0:
            Config.CHECKPOINT_FILE.unlink()
            print("[OK] 已清理断点")
        else:
            print(f"[提示] 保留断点文件，有 {api_errors} 个API错误，重新运行可继续处理失败的任务")
            print(f"       断点文件: {Config.CHECKPOINT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())
