"""
SFT Code Generator V2 - 一次API调用同时生成因子代码和策略代码
"""
import httpx
import json
import asyncio
import os
from pathlib import Path
from datetime import datetime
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

    USE_API = "claude"

    CONCURRENCY = 3  # 降低并发避免429
    MAX_RETRIES = 3
    TIMEOUT = 300  # 增加超时时间，因为一次生成更多内容
    REQUEST_DELAY = 2  # 增加请求间隔

    LIMIT = 10

    INPUT_FILE = Path(__file__).parent.parent / "data" / "SFT" / "processed" / "factor_classified.xlsx"
    OUTPUT_DIR = Path(__file__).parent.parent / "data" / "SFT" / "processed"
    CHECKPOINT_FILE = OUTPUT_DIR / "sft_v2_checkpoint.json"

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
- if_else(cond, y, z) -> pd.Series: 条件选择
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
'''

UNIFIED_PROMPT = """你是量化因子和策略开发专家。根据策略信息，同时生成因子代码和策略代码。

{ops}

{example}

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
- 如果你在解释中出现 “proxy / approximate / simplified / 近似 / 替代 / 用…代替 / 经验规则” 等字样，说明无法严格实现：必须 `can_implement=false` 且 `code=""`。

### 1. 因子代码要求
- 只需OHLCV数据(open/high/low/close/volume)可计算则can_implement=True
- 需要外部数据(如期货价格、现货价格、利率、宏观指标、多股票数据等)则can_implement=False，code=""
- **诚实评估**: 只要原始定义依赖的数据/步骤不在OHLCV里，就必须标记为不可实现
- 类名用PascalCase, factor_type用snake_case
- 使用参数化设计，在`__init__`中动态生成`self.names`
- 命名规则要清晰，如 `factor_type_{{param1}}_{{param2}}`
- **时间序列运算必须使用 `src.operator` 算子**（例如：delay/delta/ts_mean/ts_sum/ts_stddev/ts_corr/ts_rank/ts_zscore/if_else/lt/le/eq/gt/ge/ne 等）。
- **禁止**使用 pandas 的时间序列便捷方法：`.pct_change()`, `.shift()`, `.rolling()`, `.ewm()`, `.expanding()`, `.corr()`, `.cov()` 等；如果需要收益率，请用 `divide(close, delay(close,1)) - 1` 这种形式。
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
5) 策略 `factor_names` 与因子在默认参数下生成的 `self.names` 完全一致（含浮点格式化规则）。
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


T = TypeVar('T', bound=BaseModel)


def parse_response(content: str, schema_class: Type[T]) -> T:
    """解析LLM响应"""
    content = content.strip()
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
                    "max_tokens": 8192,  # 增加token限制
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


def build_factors_info(factors: list) -> str:
    """构建因子信息字符串"""
    parts = []
    for i, f in enumerate(factors, 1):
        parts.append(
            f"**因子{i}: {f['factor_name']}**\n"
            f"- 定义: {f['definition'][:400]}\n"
            f"- 设计理由: {f['reason'][:300]}"
        )
    return "\n\n".join(parts)


async def generate_unified(strategy_data: dict) -> UnifiedResult:
    """一次API调用生成因子和策略代码"""
    factors_info = build_factors_info(strategy_data["factors"])

    prompt = UNIFIED_PROMPT.format(
        ops=OPERATORS_DESC,
        example=UNIFIED_EXAMPLE,
        strategy_name=strategy_data["strategy_name"],
        logic=str(strategy_data["logic"])[:800],
        factors_info=factors_info
    )

    for attempt in range(Config.MAX_RETRIES):
        try:
            content = await call_llm(prompt)
            result = parse_response(content, UnifiedResult)
            return result
        except httpx.HTTPStatusError as e:
            print(f"  [HTTP错误 {attempt+1}/{Config.MAX_RETRIES}] {e.response.status_code}: {e}")
            if attempt == Config.MAX_RETRIES - 1:
                return UnifiedResult()
            await asyncio.sleep(2 ** attempt)  # 指数退避
        except Exception as e:
            print(f"  [重试 {attempt+1}/{Config.MAX_RETRIES}] {type(e).__name__}: {e}")
            if attempt == Config.MAX_RETRIES - 1:
                return UnifiedResult()
            await asyncio.sleep(1)
    return UnifiedResult()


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
            if key in checkpoint:
                return checkpoint[key]

            await asyncio.sleep(Config.REQUEST_DELAY)
            try:
                result = await process_strategy(strategy_data, idx, total)
            except Exception as e:
                print(f"  [错误] {idx+1}: {e}")
                # 返回空结果而不是抛出异常
                result = {
                    "strategy_name": strategy_data["strategy_name"],
                    "strategy_logic": strategy_data.get("logic", ""),
                    "factors": [],
                    "strategy": {"can_implement": False, "reason": str(e)}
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

    print(f"读取: {Config.INPUT_FILE}")
    df = pd.read_excel(Config.INPUT_FILE)
    print(f"原始: {len(df)} 行")

    # 筛选传统+单股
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
