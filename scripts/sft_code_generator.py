"""
SFT Code Generator - 生成因子代码和策略代码，整合输出JSON
流程：
1. 读取分类后的Excel
2. 筛选传统+单股策略
3. 按策略名称分组
4. 对每个策略：
   - 生成每个因子的代码
   - 生成策略代码
5. Python整合原始数据+生成代码，输出JSON和Excel
"""
import httpx
import json
import asyncio
import os
from pathlib import Path
from typing import Type, TypeVar
from pydantic import BaseModel, Field
from json_repair import repair_json
import pandas as pd

from dotenv import load_dotenv
load_dotenv(verbose=True)


class Config:
    # Claude API
    CLAUDE_URL = os.getenv("CLAUDE_SCREEN_URL", "")
    CLAUDE_KEY = os.getenv("CLAUDE_SCREEN_KEY", "")
    CLAUDE_MODEL = os.getenv("CLAUDE_SCREEN_MODEL", "claude-opus-4-5")

    # OpenRouter API (备用)
    OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
    OPENROUTER_MODEL = "google/gemini-3-flash"

    # 选择API: "claude" 或 "openrouter"
    USE_API = "claude"

    CONCURRENCY = 3  # 降低并发避免429
    MAX_RETRIES = 5  # 增加重试次数
    TIMEOUT = 180
    REQUEST_DELAY = 3  # 增加请求间隔

    # 限制处理数量 (None = 不限制, 设置数字如 5 表示只处理前5个策略)
    LIMIT = 10

    INPUT_FILE = Path(__file__).parent.parent / "data" / "SFT" / "processed" / "factor_classified.xlsx"
    OUTPUT_DIR = Path(__file__).parent.parent / "data" / "SFT" / "processed"
    CHECKPOINT_FILE = OUTPUT_DIR / "sft_checkpoint.json"

    @classmethod
    def get_output_paths(cls):
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return {
            "json": cls.OUTPUT_DIR / f"sft_data_v1_{timestamp}.json",
            "excel": cls.OUTPUT_DIR / f"sft_data_v1_{timestamp}.xlsx"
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
- reverse(x) -> pd.Series: 取反 -x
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
- if_else(cond, y, z) -> pd.Series: 条件选择
- lt, le, eq, gt, ge, ne: 比较运算符

### 向量运算
- rank(x) -> pd.Series: 百分位排名
- zscore(x) -> pd.Series: Z-score标准化
- normalize(x) -> pd.Series: 归一化到[0,1]
"""

FACTOR_EXAMPLE = '''
## 因子代码示例
```python
import pandas as pd
from pydantic import Field
from typing import List
from src.operator import abs, delay, max, ts_mean
from src.factor.types import Factor

class ATR(Factor):
    type: str = Field(default="atr", description="The type of the factor")
    expression: str = Field(default="atr = ts_mean(max(high-low, abs(high-delay(close,1)), abs(low-delay(close,1))), period)", description="The expression of the factor")
    description: str = Field(default="Average True Range indicator", description="The description of the factor")
    names: List[str] = Field(default=["atr"], description="The returned names of the factors")

    def __init__(self, periods: List[int] = [14], **kwargs):
        super().__init__(**kwargs)
        self.periods = periods
        self.names = [f"atr_{p}" for p in periods]

    async def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        for p in self.periods:
            df[f"atr_{p}"] = ts_mean(max(df["high"]-df["low"], abs(df["high"]-delay(df["close"],1)), abs(df["low"]-delay(df["close"],1))), p)
        return df[self.names]
```
'''

STRATEGY_EXAMPLE = '''
## 策略代码示例

### 示例1: 单参数因子策略
因子命名规则: `rsi_{period}` -> 策略参数: `period`
```python
from typing import List, Dict, Any
from pydantic import Field
import pandas as pd
from src.strategy.types import Strategy

class RSIStrategy(Strategy):
    name: str = Field(default="rsi_strategy", description="The name of the strategy")
    description: str = Field(default="RSI overbought/oversold strategy", description="The description of the strategy")
    factor_names: List[str] = Field(default=["rsi_14"], description="The names of the factors")

    period: int = Field(default=14, description="RSI period")

    def __init__(self, period: int = 14, **kwargs):
        super().__init__(**kwargs)
        self.period = period
        self.factor_names = [f"rsi_{period}"]  # 动态生成，与因子命名规则一致

    async def __call__(self, df: pd.DataFrame) -> Dict[str, Any]:
        col_name = f"rsi_{self.period}"  # 使用相同命名规则访问列
        rsi = df.iloc[-1][col_name]
        if pd.isna(rsi):
            signal = 0
        elif rsi < 30:
            signal = 1
        elif rsi > 70:
            signal = -1
        else:
            signal = 0
        return {"signal": signal, "position": 1.0}
```

### 示例2: 多参数因子策略
因子命名规则: `tsmom_{lookback}_{vol_period}` -> 策略参数: `lookback_periods`, `vol_periods`
```python
from typing import List, Dict, Any
from pydantic import Field
import pandas as pd
from src.strategy.types import Strategy

class MultiHorizonMomentumStrategy(Strategy):
    name: str = Field(default="multi_horizon_momentum", description="The name of the strategy")
    description: str = Field(default="Multi-horizon momentum strategy", description="The description of the strategy")
    factor_names: List[str] = Field(default=["tsmom_21_21", "tsmom_63_63", "tsmom_252_252"], description="The names of the factors")

    lookback_periods: List[int] = Field(default=[21, 63, 252], description="Lookback periods")
    vol_periods: List[int] = Field(default=[21, 63, 252], description="Volatility periods")

    def __init__(self, lookback_periods: List[int] = [21, 63, 252], vol_periods: List[int] = [21, 63, 252], **kwargs):
        super().__init__(**kwargs)
        self.lookback_periods = lookback_periods
        self.vol_periods = vol_periods
        # 动态生成factor_names，与因子命名规则一致
        self.factor_names = [f"tsmom_{k}_{v}" for k, v in zip(lookback_periods, vol_periods)]

    async def __call__(self, df: pd.DataFrame) -> Dict[str, Any]:
        signals = []
        for k, v in zip(self.lookback_periods, self.vol_periods):
            col_name = f"tsmom_{k}_{v}"  # 动态构造列名
            val = df.iloc[-1].get(col_name, None)
            if pd.notna(val):
                signals.append(1 if val > 0 else -1 if val < 0 else 0)

        if not signals:
            return {"signal": 0, "position": 0.0}

        avg_signal = sum(signals) / len(signals)
        signal = 1 if avg_signal > 0.33 else -1 if avg_signal < -0.33 else 0
        return {"signal": signal, "position": 1.0}
```
'''

FACTOR_PROMPT = """你是量化因子开发专家。根据因子信息生成Python代码。

{ops}

{example}

---

## 因子信息
因子名称: {factor_name}
因子定义: {definition}
设计理由: {reason}

## 要求
1. 只需OHLCV数据可计算则can_implement=True; 需要外部数据则can_implement=False
2. 类名用PascalCase, factor_type用snake_case, 只导入用到的算子
3. 如果无法实现: can_implement=False, code=""

请严格按以下JSON格式输出：
```json
{{
    "class_name": "类名",
    "factor_type": "类型",
    "code": "完整Python代码",
    "can_implement": true或false,
    "reason": "说明"
}}
```"""

STRATEGY_PROMPT = """你是量化策略开发专家。根据策略信息生成Python代码。

{example}

---

## 策略信息
策略名称: {strategy_name}
策略逻辑: {logic}

### 可用因子:
{factors_info}

## 关键要求
1. **参数同步**: 策略的参数必须与因子的参数保持一致，使用相同的命名规则动态生成factor_names
2. **动态列名**: 在`__init__`中根据参数动态生成`self.factor_names`，在`__call__`中用相同规则构造列名访问数据
3. 类名用PascalCase, 实现async def __call__方法，返回signal(-1/0/1)和position
4. 如果所有因子都不可实现，则can_implement=False

请严格按以下JSON格式输出：
```json
{{
    "class_name": "策略类名",
    "strategy_name": "策略名称snake_case",
    "factor_names": ["使用因子的命名规则生成的实际列名"],
    "code": "完整Python策略代码",
    "can_implement": true或false,
    "reason": "说明"
}}
```"""


# ============ 数据结构 ============

class FactorCode(BaseModel):
    class_name: str = Field(default="")
    factor_type: str = Field(default="")
    code: str = Field(default="")
    can_implement: bool = Field(default=False)
    reason: str = Field(default="")


class StrategyCode(BaseModel):
    class_name: str = Field(default="")
    strategy_name: str = Field(default="")
    factor_names: list = Field(default=[])
    code: str = Field(default="")
    can_implement: bool = Field(default=False)
    reason: str = Field(default="")


T = TypeVar('T', bound=BaseModel)


def extract_factor_info(code: str) -> dict:
    """从因子代码中提取命名规则、参数和示例列名"""
    import re

    info = {
        "naming_pattern": "",      # 命名模式如 "tsmom_{k}_{v}"
        "params": [],              # 参数列表如 ["lookback_periods", "vol_periods"]
        "default_values": {},      # 默认值如 {"lookback_periods": [20], "vol_periods": [20]}
        "example_names": [],       # 示例列名如 ["tsmom_20_20"]
    }

    # 1. 从 df[f"..."] = 提取命名模式
    fstring_pattern = r'df\[f["\']([^"\']+)["\']\]\s*='
    fstring_matches = re.findall(fstring_pattern, code)
    if fstring_matches:
        info["naming_pattern"] = fstring_matches[0]

    # 2. 从 __init__ 提取参数和默认值
    init_pattern = r'def __init__\s*\(self,?\s*([^)]*)\)'
    init_match = re.search(init_pattern, code)
    if init_match:
        params_str = init_match.group(1)
        param_pattern = r'(\w+)\s*:\s*[^=]+=\s*(\[[^\]]*\]|\d+|[\d.]+|"[^"]*"|\'[^\']*\')'
        for match in re.finditer(param_pattern, params_str):
            param_name = match.group(1)
            default_val = match.group(2)
            if param_name not in ['kwargs']:
                info["params"].append(param_name)
                try:
                    info["default_values"][param_name] = eval(default_val)
                except:
                    info["default_values"][param_name] = default_val

    # 3. 从 self.names = [...] 提取示例列名
    names_pattern = r'self\.names\s*=\s*\[([^\]]+)\]'
    names_match = re.search(names_pattern, code)
    if names_match:
        content = names_match.group(1)
        str_matches = re.findall(r'["\']([^"\']+)["\']', content)
        info["example_names"].extend(str_matches)
        if 'f"' in content or "f'" in content:
            fstr_in_list = re.findall(r'f["\']([^"\']+)["\']', content)
            if fstr_in_list and not info["naming_pattern"]:
                info["naming_pattern"] = fstr_in_list[0]

    # 4. 如果没有从self.names获取，从df赋值中推断
    if not info["example_names"]:
        static_pattern = r'df\["([^"]+)"\]\s*='
        static_matches = re.findall(static_pattern, code)
        for m in static_matches:
            if m not in ['open', 'high', 'low', 'close', 'volume'] and '{' not in m:
                info["example_names"].append(m)

    # 5. 根据命名模式和默认值生成示例列名
    if info["naming_pattern"] and info["default_values"] and not info["example_names"]:
        pattern = info["naming_pattern"]
        for default in info["default_values"].values():
            if isinstance(default, list) and len(default) > 0:
                pattern = re.sub(r'\{' + r'\w*' + r'\}', str(default[0]), pattern, count=1)
        if '{' not in pattern:
            info["example_names"].append(pattern)

    return info


def extract_factor_names(code: str) -> list:
    """从因子代码中提取生成的列名（兼容旧接口）"""
    info = extract_factor_info(code)
    return info["example_names"][:5] if info["example_names"] else []


def parse_response(content: str, schema_class: Type[T]) -> T:
    """解析LLM响应"""
    content = content.strip()
    # 去除markdown代码块
    if content.startswith("```"):
        first_nl = content.find('\n')
        if first_nl != -1:
            content = content[first_nl + 1:]
    if content.endswith("```"):
        content = content[:-3].rstrip()

    try:
        data = json.loads(content)
    except:
        try:
            data = json.loads(repair_json(content))
        except:
            # 尝试提取JSON部分
            start = content.find('{')
            end = content.rfind('}') + 1
            if start != -1 and end > start:
                data = json.loads(content[start:end])
            else:
                raise ValueError(f"无法解析JSON: {content[:200]}")

    return schema_class.model_validate(data)


# ============ API调用 ============

async def call_llm(prompt: str) -> str:
    """调用LLM API"""
    async with httpx.AsyncClient(timeout=Config.TIMEOUT) as client:
        if Config.USE_API == "claude":
            resp = await client.post(
                Config.CLAUDE_URL,
                headers={
                    "x-api-key": Config.CLAUDE_KEY,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json"
                },
                json={
                    "model": Config.CLAUDE_MODEL,
                    "max_tokens": 4096,
                    "messages": [{"role": "user", "content": prompt}]
                }
            )
            resp.raise_for_status()
            result = resp.json()
            return result["content"][0]["text"]
        else:
            resp = await client.post(
                f"{Config.OPENROUTER_API_BASE}/chat/completions",
                headers={
                    "Authorization": f"Bearer {Config.OPENROUTER_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": Config.OPENROUTER_MODEL,
                    "messages": [{"role": "user", "content": prompt}]
                }
            )
            resp.raise_for_status()
            result = resp.json()
            return result["choices"][0]["message"]["content"]


async def generate_factor_code(factor_name: str, definition: str, reason: str) -> FactorCode:
    """生成单个因子代码"""
    prompt = FACTOR_PROMPT.format(
        ops=OPERATORS_DESC,
        example=FACTOR_EXAMPLE,
        factor_name=factor_name,
        definition=definition[:800],
        reason=reason[:400]
    )

    for attempt in range(Config.MAX_RETRIES):
        try:
            content = await call_llm(prompt)
            return parse_response(content, FactorCode)
        except Exception as e:
            print(f"  [因子重试 {attempt+1}/{Config.MAX_RETRIES}] {e}")
            if attempt == Config.MAX_RETRIES - 1:
                return FactorCode(reason=str(e))
            await asyncio.sleep(2 ** attempt)  # 指数退避: 1s, 2s, 4s, 8s...
    return FactorCode(reason="Failed")


async def generate_strategy_code(strategy_name: str, logic: str, factors_info: str) -> StrategyCode:
    """生成策略代码"""
    prompt = STRATEGY_PROMPT.format(
        example=STRATEGY_EXAMPLE,
        strategy_name=strategy_name,
        logic=logic[:800],
        factors_info=factors_info
    )

    for attempt in range(Config.MAX_RETRIES):
        try:
            content = await call_llm(prompt)
            return parse_response(content, StrategyCode)
        except Exception as e:
            print(f"  [策略重试 {attempt+1}/{Config.MAX_RETRIES}] {e}")
            if attempt == Config.MAX_RETRIES - 1:
                return StrategyCode(reason=str(e))
            await asyncio.sleep(2 ** attempt)  # 指数退避: 1s, 2s, 4s, 8s...
    return StrategyCode(reason="Failed")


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
    """处理单个策略：生成因子代码+策略代码"""
    name = strategy_data["strategy_name"]
    print(f"[{idx+1}/{total}] {name[:30]}...")

    # 1. 生成每个因子的代码
    factor_results = []
    for i, f in enumerate(strategy_data["factors"]):
        print(f"  因子 {i+1}/{len(strategy_data['factors'])}: {f['factor_name'][:20]}")
        await asyncio.sleep(Config.REQUEST_DELAY)

        factor_code = await generate_factor_code(
            f["factor_name"],
            f["definition"],
            f["reason"]
        )

        factor_results.append({
            "factor_name": f["factor_name"],
            "definition": f["definition"],
            "reason": f["reason"],
            "generated": {
                "class_name": factor_code.class_name,
                "factor_type": factor_code.factor_type,
                "code": factor_code.code,
                "can_implement": factor_code.can_implement,
                "gen_reason": factor_code.reason
            }
        })

    # 2. 构建因子信息供策略使用（包含命名规则和参数）
    factors_info_parts = []
    for i, fr in enumerate(factor_results, 1):
        status = "可实现" if fr["generated"]["can_implement"] else "不可实现"
        # 从生成的代码中提取完整的因子信息
        factor_info = extract_factor_info(fr["generated"]["code"]) if fr["generated"]["can_implement"] else {}

        naming_pattern = factor_info.get("naming_pattern", "")
        params = factor_info.get("params", [])
        default_values = factor_info.get("default_values", {})
        example_names = factor_info.get("example_names", [])

        # 构建信息字符串
        info_str = f"**因子{i}: {fr['factor_name']}** ({status})\n"
        info_str += f"- 定义: {fr['definition'][:200]}\n"
        info_str += f"- 类名: {fr['generated']['class_name']}\n"

        if naming_pattern:
            info_str += f"- 命名规则: `{naming_pattern}`\n"
        if params and default_values:
            params_str = ", ".join([f"{p}={default_values.get(p, '?')}" for p in params])
            info_str += f"- 参数(默认值): {params_str}\n"
        if example_names:
            info_str += f"- 示例列名: {', '.join(example_names)}"
        else:
            info_str += "- 示例列名: 无"

        factors_info_parts.append(info_str)
    factors_info = "\n\n".join(factors_info_parts)

    # 3. 生成策略代码
    await asyncio.sleep(Config.REQUEST_DELAY)
    strategy_code = await generate_strategy_code(
        strategy_data["strategy_name"],
        strategy_data["logic"],
        factors_info
    )

    # 4. 整合结果
    result = {
        "strategy_name": strategy_data["strategy_name"],
        "strategy_logic": strategy_data["logic"],
        "factors": factor_results,
        "strategy": {
            "class_name": strategy_code.class_name,
            "strategy_name_gen": strategy_code.strategy_name,
            "factor_names": strategy_code.factor_names,
            "code": strategy_code.code,
            "can_implement": strategy_code.can_implement,
            "reason": strategy_code.reason
        }
    }

    status = "OK" if strategy_code.can_implement else "N/A"
    print(f"[{idx+1}/{total}] {status}: {strategy_code.class_name}")

    return result


async def process_batch(strategies: list) -> list:
    """批量处理（带断点续传）"""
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
            if key in checkpoint:
                return checkpoint[key]

            result = await process_strategy(strategy_data, idx, total)

            async with lock:
                checkpoint[key] = result
            await save()
            return result

    print(f"处理 {total} 个策略, 并发 {Config.CONCURRENCY}")
    print("-" * 50)

    tasks = [process_one(i, s) for i, s in enumerate(strategies)]
    await asyncio.gather(*tasks, return_exceptions=True)
    await save()

    # 收集结果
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
    """导出Excel（扁平化）"""
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, PatternFill
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

    wb = Workbook()
    ws = wb.active
    ws.title = "SFT数据"

    headers = [
        "策略名称", "策略逻辑",
        "因子名称", "因子定义", "因子设计理由",
        "因子类名", "因子类型", "因子代码", "因子可实现", "因子备注",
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
            ws.cell(row=row_num, column=8, value=clean(gen.get("code", "")))
            ws.cell(row=row_num, column=9, value="是" if gen.get("can_implement") else "否")
            ws.cell(row=row_num, column=10, value=clean(gen.get("gen_reason", "")))
            ws.cell(row=row_num, column=11, value=clean(strategy_info.get("class_name", "")))
            ws.cell(row=row_num, column=12, value=clean(strategy_info.get("strategy_name_gen", "")))
            ws.cell(row=row_num, column=13, value=json.dumps(strategy_info.get("factor_names", []), ensure_ascii=False))
            ws.cell(row=row_num, column=14, value=clean(strategy_info.get("code", "")))
            ws.cell(row=row_num, column=15, value="是" if strategy_info.get("can_implement") else "否")
            ws.cell(row=row_num, column=16, value=clean(strategy_info.get("reason", "")))

            for col in range(1, 17):
                ws.cell(row=row_num, column=col).alignment = Alignment(wrap_text=True, vertical="top")

            row_num += 1

    wb.save(path)
    print(f"[OK] Excel保存: {path}")


async def main():
    print("=" * 50)
    print("SFT代码生成器")
    print("=" * 50)

    Config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"读取: {Config.INPUT_FILE}")
    df = pd.read_excel(Config.INPUT_FILE)
    print(f"原始: {len(df)} 行")

    # 筛选传统+单股 (值为"是"/"否"字符串)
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
    print(f"因子: {factor_ok}/{factor_total} 可实现")
    print(f"策略: {strategy_ok}/{len(results)} 可实现")

    # 导出（带时间戳）
    output_paths = Config.get_output_paths()
    export_json(results, output_paths["json"])
    export_excel(results, output_paths["excel"])

    # 清理断点
    if Config.CHECKPOINT_FILE.exists():
        Config.CHECKPOINT_FILE.unlink()
        print("[OK] 已清理断点")


if __name__ == "__main__":
    asyncio.run(main())
