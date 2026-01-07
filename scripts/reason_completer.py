"""
Reason Completer - 补全因子策略的设计理由

对于策略设计理由为空的记录，使用 LLM 根据策略名称、因子、定义、逻辑等信息生成合理的策略设计理由。

支持两种输入格式：
1. Excel 格式（旧）
2. JSON 格式（新，由 preprocess_full_pipeline.py 生成）
"""
import httpx
import json
import asyncio
import os
import hashlib
import argparse
from pathlib import Path
from typing import Type, TypeVar
from pydantic import BaseModel, Field
from json_repair import repair_json
import pandas as pd

from dotenv import load_dotenv
load_dotenv(verbose=True)


# ============ 配置 ============
class Config:
    # API配置 - OpenRouter (默认)
    OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "<your openrouter api key>")

    # API配置 - 本地反代 (备用)
    LOCAL_API_BASE = "http://localhost:3000/v1"
    LOCAL_API_KEY = "sk-kQKMTKyEQA7X6eZ_K3oV1NyiQdjeppL9XZbNz5r3xBJnOju9j49dchfpTFk"

    # 选择使用的API: "openrouter" 或 "local"
    USE_API = "openrouter"

    @classmethod
    def get_api_base(cls):
        return cls.LOCAL_API_BASE if cls.USE_API == "local" else cls.OPENROUTER_API_BASE

    @classmethod
    def get_api_key(cls):
        return cls.LOCAL_API_KEY if cls.USE_API == "local" else cls.OPENROUTER_API_KEY

    DEFAULT_MODEL = "google/gemini-3-flash-preview"

    # 处理参数
    CONCURRENCY = 5
    MAX_RETRIES = 3
    TIMEOUT = 60
    REQUEST_DELAY = 1.0

    # 输入输出路径
    INPUT_FILE = Path(__file__).parent.parent / "data" / "SFT" / "20251224-SFT-因子策略.xlsx"
    INPUT_JSON = Path(__file__).parent.parent / "data" / "SFT" / "processed" / "factor_normalized.json"
    OUTPUT_DIR = Path(__file__).parent.parent / "data" / "SFT" / "processed"
    OUTPUT_FILE = OUTPUT_DIR / "20251224-SFT-因子策略_reason_filled.xlsx"
    OUTPUT_JSON = OUTPUT_DIR / "factor_normalized_with_reason.json"
    CHECKPOINT_FILE = OUTPUT_DIR / "reason_completer_checkpoint.json"


# ============ 数据结构定义 ============
class ReasoningResult(BaseModel):
    """策略设计理由生成结果"""
    strategy_reason: str = Field(description="策略设计理由，80-150字，解释因子/逻辑与预期收益或风险补偿的关联")


T = TypeVar('T', bound=BaseModel)


def generate_stable_key(row: pd.Series) -> str:
    """生成稳定的行标识键，基于策略名称和因子的哈希"""
    strategy_name = str(row.get("策略名称", ""))
    factor_name = str(row.get("因子", ""))
    definition = str(row.get("因子或因子策略定义", ""))[:200]  # 截取前200字符
    content = f"{strategy_name}|{factor_name}|{definition}"
    return hashlib.md5(content.encode('utf-8')).hexdigest()[:16]


# ============ 核心函数 ============
def build_response_format(schema_class: Type[BaseModel]) -> dict:
    """将Pydantic模型转换为JSON Schema格式"""
    schema = schema_class.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve_refs(obj):
        if isinstance(obj, dict):
            if "$ref" in obj:
                ref_name = obj["$ref"].split("/")[-1]
                if ref_name in defs:
                    return resolve_refs(defs[ref_name])
            return {k: resolve_refs(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [resolve_refs(item) for item in obj]
        return obj

    schema = resolve_refs(schema)

    def add_additional_properties(obj):
        if isinstance(obj, dict):
            if obj.get("type") == "object":
                obj["additionalProperties"] = False
            for v in obj.values():
                add_additional_properties(v)
        elif isinstance(obj, list):
            for item in obj:
                add_additional_properties(item)

    add_additional_properties(schema)

    return {
        "type": "json_schema",
        "json_schema": {
            "name": "response",
            "strict": True,
            "schema": schema
        }
    }


def parse_response(content: str, schema_class: Type[T]) -> T:
    """解析API响应"""
    data = None
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        pass

    if data is None:
        try:
            repaired = repair_json(content)
            data = json.loads(repaired)
        except Exception as e:
            raise ValueError(f"JSON解析失败: {e}\n原始内容: {content[:500]}")

    return schema_class.model_validate(data)


REASON_PROMPT = """你是量化策略研究员。请根据给定信息，生成"策略设计理由"。

## 要求
- 80-150字中文
- 解释因子/逻辑与预期收益或风险补偿的关联
- 不写回测结果、不夸大、不虚构数据
- 如果信息不足，用"基于常见市场行为/风险溢价机制推断"做保守表述
- 语言专业、简洁、可读

## 输入信息

策略名称: {strategy_name}
因子: {factor_name}
因子或因子策略定义: {definition}
策略逻辑: {logic}

请生成策略设计理由。"""


# 策略级别的 prompt（汇总所有因子）
STRATEGY_REASON_PROMPT = """你是量化策略研究员。请根据给定信息，生成"策略设计理由"。

## 要求
- 80-150字中文
- 解释该策略使用的因子组合与预期收益或风险补偿的关联
- 不写回测结果、不夸大、不虚构数据
- 如果信息不足，用"基于常见市场行为/风险溢价机制推断"做保守表述
- 语言专业、简洁、可读

## 输入信息

策略名称: {strategy_name}
策略逻辑: {logic}
使用的因子列表:
{factors_summary}

请生成策略设计理由。"""


async def complete_reason(
    row_data: dict,
    model: str = None,
    max_retries: int = None,
    timeout: int = None
) -> tuple[ReasoningResult, dict]:
    """
    为单个因子/策略生成设计理由
    """
    if model is None:
        model = Config.DEFAULT_MODEL
    if max_retries is None:
        max_retries = Config.MAX_RETRIES
    if timeout is None:
        timeout = Config.TIMEOUT

    prompt = REASON_PROMPT.format(
        strategy_name=row_data.get("策略名称", ""),
        factor_name=row_data.get("因子", ""),
        definition=str(row_data.get("因子或因子策略定义", ""))[:1000],
        logic=str(row_data.get("策略逻辑", ""))[:1000]
    )

    messages = [{"role": "user", "content": prompt}]
    usage_info = {"cost": 0.0, "prompt_tokens": 0, "completion_tokens": 0}

    async with httpx.AsyncClient(timeout=float(timeout)) as client:
        for attempt in range(max_retries):
            try:
                response = await client.post(
                    f"{Config.get_api_base()}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {Config.get_api_key()}",
                        "Content-Type": "application/json"
                    },
                    json={
                        "model": model,
                        "messages": messages,
                        "response_format": build_response_format(ReasoningResult)
                    }
                )
                response.raise_for_status()
                result = response.json()

                if "usage" in result:
                    usage = result["usage"]
                    usage_info["cost"] = usage.get("cost", 0.0)
                    usage_info["prompt_tokens"] = usage.get("prompt_tokens", 0)
                    usage_info["completion_tokens"] = usage.get("completion_tokens", 0)

                if "error" in result:
                    error_msg = result.get("error", {})
                    if isinstance(error_msg, dict):
                        error_msg = error_msg.get("message", str(error_msg))
                    raise ValueError(f"API返回错误: {error_msg}")

                if "choices" in result and result["choices"]:
                    content = result["choices"][0]["message"]["content"]
                else:
                    raise ValueError(f"无法解析响应: {list(result.keys())}")

                return parse_response(content, ReasoningResult), usage_info

            except httpx.HTTPStatusError as e:
                print(f"[尝试 {attempt + 1}/{max_retries}] HTTP错误: {e.response.status_code}")
                if attempt == max_retries - 1:
                    raise
            except Exception as e:
                print(f"[尝试 {attempt + 1}/{max_retries}] 错误: {e}")
                if attempt == max_retries - 1:
                    raise

    raise RuntimeError("生成理由失败")


async def complete_batch(
    df: pd.DataFrame,
    empty_mask: pd.Series,
    concurrency: int = None
) -> tuple[pd.DataFrame, dict]:
    """
    批量补全策略设计理由（支持断点续传）
    """
    if concurrency is None:
        concurrency = Config.CONCURRENCY

    checkpoint_path = Config.CHECKPOINT_FILE

    # 加载断点
    checkpoint = {}
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                checkpoint = json.load(f)
            print(f"[OK] 加载断点，已处理: {len(checkpoint)} 条")
        except Exception as e:
            print(f"[WARN] 加载断点失败: {e}")

    # 筛选需要处理的行
    empty_indices = df[empty_mask].index.tolist()
    total = len(empty_indices)

    semaphore = asyncio.Semaphore(concurrency)
    completed = [0]
    results_lock = asyncio.Lock()

    # 费用统计
    total_usage = {"total_cost": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0}

    async def save_checkpoint():
        async with results_lock:
            try:
                with open(checkpoint_path, "w", encoding="utf-8") as f:
                    json.dump(checkpoint, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[WARN] 保存断点失败: {e}")

    async def process_one(idx: int) -> dict:
        async with semaphore:
            completed[0] += 1
            progress = completed[0]

            row = df.loc[idx]
            # 使用稳定键而非行索引
            key = generate_stable_key(row)

            # 检查是否已处理
            if key in checkpoint:
                return checkpoint[key]

            strategy_name = str(row.get("策略名称", ""))[:30]
            print(f"[{progress}/{total}] 处理: {strategy_name}...")

            if progress > 1 and Config.REQUEST_DELAY > 0:
                await asyncio.sleep(Config.REQUEST_DELAY)

            try:
                row_dict = row.to_dict()
                result, usage_info = await complete_reason(row_dict)
                result_dict = {
                    "idx": idx,
                    "success": True,
                    "strategy_reason": result.strategy_reason,
                    "usage": usage_info
                }
                total_usage["total_cost"] += usage_info.get("cost", 0.0)
                total_usage["total_prompt_tokens"] += usage_info.get("prompt_tokens", 0)
                total_usage["total_completion_tokens"] += usage_info.get("completion_tokens", 0)

                print(f"[{progress}/{total}] OK: {strategy_name}")
            except Exception as e:
                result_dict = {
                    "idx": idx,
                    "success": False,
                    "strategy_reason": "",
                    "error": str(e),
                    "usage": {}
                }
                print(f"[{progress}/{total}] FAIL: {strategy_name} - {e}")

            async with results_lock:
                checkpoint[key] = result_dict
            await save_checkpoint()

            return result_dict

    print(f"需要补全 {total} 条记录，并发数: {concurrency}")
    print("-" * 50)

    try:
        tasks = [process_one(idx) for idx in empty_indices]
        await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        await save_checkpoint()

    # 合并结果到DataFrame - 需要重新计算稳定键来匹配
    df_result = df.copy()

    for idx in empty_indices:
        row = df.loc[idx]
        key = generate_stable_key(row)
        if key in checkpoint and checkpoint[key].get("success"):
            df_result.at[idx, "策略设计理由"] = checkpoint[key]["strategy_reason"]

    return df_result, total_usage


def sanitize_for_excel(text) -> str:
    """清理文本使其可以安全写入Excel"""
    if pd.isna(text):
        return ""
    text = str(text)

    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    text = ILLEGAL_CHARACTERS_RE.sub('', text)

    if text and text[0] in ('=', '+', '-', '@'):
        text = "'" + text
    return text


def export_to_excel(df: pd.DataFrame, output_path: str = None) -> bool:
    """导出为Excel，返回是否成功"""
    if output_path is None:
        output_path = Config.OUTPUT_FILE

    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, Alignment, PatternFill
    except ImportError:
        print("[WARN] 需要安装openpyxl: pip install openpyxl")
        return False

    wb = Workbook()
    ws = wb.active
    ws.title = "因子策略"

    # 表头
    headers = list(df.columns)
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")

    for col, header in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    # 数据行
    for row_idx, row in df.iterrows():
        for col_idx, col_name in enumerate(headers, 1):
            value = row[col_name]
            if isinstance(value, bool):
                value = "是" if value else "否"
            elif pd.isna(value):
                value = ""
            else:
                value = sanitize_for_excel(value)

            cell = ws.cell(row=row_idx + 2, column=col_idx, value=value)
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    # 调整列宽
    def get_column_letter(col_idx):
        """获取Excel列字母"""
        result = ""
        while col_idx > 0:
            col_idx, remainder = divmod(col_idx - 1, 26)
            result = chr(65 + remainder) + result
        return result

    for col_idx, col_name in enumerate(headers, 1):
        col_letter = get_column_letter(col_idx)
        if col_name in ["策略代码", "策略逻辑", "策略设计理由", "因子或因子策略定义"]:
            ws.column_dimensions[col_letter].width = 50
        else:
            ws.column_dimensions[col_letter].width = 30

    wb.save(output_path)
    print(f"[OK] Excel已保存至: {output_path}")
    return True


def is_empty_value(series: pd.Series) -> pd.Series:
    """判断 Series 中的值是否为空（包括 NaN, 空字符串, 'nan', 'NaN', 'NULL', 'None' 等）"""
    str_series = series.astype(str).str.strip().str.lower()
    empty_strings = {'', 'nan', 'null', 'none', 'na', 'n/a'}
    return series.isna() | str_series.isin(empty_strings)


# ============ 主函数 ============
async def main():
    print("=" * 50)
    print("策略设计理由补全器")
    print("=" * 50)

    Config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 读取输入文件
    print(f"读取文件: {Config.INPUT_FILE}")
    df = pd.read_excel(Config.INPUT_FILE)
    print(f"共 {len(df)} 条记录")
    print(f"列: {list(df.columns)}")

    # 检查空值
    empty_mask = is_empty_value(df["策略设计理由"])
    empty_count = empty_mask.sum()
    print(f"策略设计理由为空: {empty_count} 条")
    print("-" * 50)

    if empty_count == 0:
        print("[OK] 没有需要补全的记录")
        return

    # 批量补全
    df_result, total_usage = await complete_batch(df, empty_mask)

    # 统计结果
    print("\n" + "=" * 50)
    print("补全结果统计")
    print("=" * 50)

    # 重新计算空值
    new_empty_mask = is_empty_value(df_result["策略设计理由"])
    new_empty_count = new_empty_mask.sum()
    filled_count = empty_count - new_empty_count

    print(f"成功补全: {filled_count} 条")
    print(f"仍为空: {new_empty_count} 条")

    print("\n" + "-" * 50)
    print("费用汇总")
    print("-" * 50)
    print(f"总费用: ${total_usage['total_cost']:.6f}")
    print(f"输入Token: {total_usage['total_prompt_tokens']:,}")
    print(f"输出Token: {total_usage['total_completion_tokens']:,}")

    # 导出Excel
    export_success = export_to_excel(df_result)

    # 仅在导出成功后删除断点文件
    if export_success and Config.CHECKPOINT_FILE.exists():
        Config.CHECKPOINT_FILE.unlink()
        print("[OK] 已清理断点文件")
    elif not export_success:
        print("[WARN] 导出失败，保留断点文件以便续传")


# ============ JSON 格式处理函数 ============
def generate_strategy_key(strategy_name: str, strategy_logic: str) -> str:
    """生成策略级别的稳定键"""
    content = f"{strategy_name}|{strategy_logic[:200]}"
    return hashlib.md5(content.encode('utf-8')).hexdigest()[:16]


def generate_factor_key(strategy_name: str, factor_name: str, factor_definition: str) -> str:
    """生成因子级别的稳定键"""
    content = f"{strategy_name}|{factor_name}|{factor_definition[:200]}"
    return hashlib.md5(content.encode('utf-8')).hexdigest()[:16]


async def complete_reason_for_strategy(
    strategy_name: str,
    strategy_logic: str,
    factors: list,
    model: str = None,
    max_retries: int = None,
    timeout: int = None
) -> tuple[str, dict]:
    """
    为整个策略生成设计理由（策略级别）
    """
    if model is None:
        model = Config.DEFAULT_MODEL
    if max_retries is None:
        max_retries = Config.MAX_RETRIES
    if timeout is None:
        timeout = Config.TIMEOUT

    # 构建因子摘要
    factors_summary = ""
    for i, f in enumerate(factors[:10], 1):  # 最多10个因子
        f_name = f.get("factor_name", "")
        f_def = f.get("factor_definition", "")[:200]
        factors_summary += f"  {i}. {f_name}: {f_def}\n"

    if len(factors) > 10:
        factors_summary += f"  ... (共 {len(factors)} 个因子)\n"

    prompt = STRATEGY_REASON_PROMPT.format(
        strategy_name=strategy_name,
        logic=strategy_logic[:1500] if strategy_logic else "",
        factors_summary=factors_summary
    )

    messages = [{"role": "user", "content": prompt}]
    usage_info = {"cost": 0.0, "prompt_tokens": 0, "completion_tokens": 0}

    async with httpx.AsyncClient(timeout=float(timeout)) as client:
        for attempt in range(max_retries):
            try:
                response = await client.post(
                    f"{Config.get_api_base()}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {Config.get_api_key()}",
                        "Content-Type": "application/json"
                    },
                    json={
                        "model": model,
                        "messages": messages,
                        "response_format": build_response_format(ReasoningResult)
                    }
                )
                response.raise_for_status()
                result = response.json()

                # 解析 usage
                if "usage" in result:
                    usage = result["usage"]
                    usage_info["prompt_tokens"] = usage.get("prompt_tokens", 0)
                    usage_info["completion_tokens"] = usage.get("completion_tokens", 0)
                    usage_info["cost"] = usage.get("cost", 0.0)

                # 检查错误
                if "error" in result:
                    error_msg = result["error"]
                    if isinstance(error_msg, dict):
                        error_msg = error_msg.get("message", str(error_msg))
                    raise ValueError(f"API返回错误: {error_msg}")

                if "choices" in result and result["choices"]:
                    content = result["choices"][0]["message"]["content"]
                else:
                    raise ValueError(f"无法解析响应: {list(result.keys())}")

                parsed = parse_response(content, ReasoningResult)
                return parsed.strategy_reason, usage_info

            except httpx.HTTPStatusError as e:
                print(f"[尝试 {attempt + 1}/{max_retries}] HTTP错误: {e.response.status_code}")
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(Config.REQUEST_DELAY * (attempt + 1))
            except Exception as e:
                print(f"[尝试 {attempt + 1}/{max_retries}] 错误: {e}")
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(Config.REQUEST_DELAY)

    raise RuntimeError("生成理由失败")


async def complete_reason_for_factor(
    strategy_name: str,
    strategy_logic: str,
    factor_name: str,
    factor_definition: str,
    model: str = None,
    max_retries: int = None,
    timeout: int = None
) -> tuple[str, dict]:
    """
    为单个因子生成设计理由
    """
    if model is None:
        model = Config.DEFAULT_MODEL
    if max_retries is None:
        max_retries = Config.MAX_RETRIES
    if timeout is None:
        timeout = Config.TIMEOUT

    prompt = REASON_PROMPT.format(
        strategy_name=strategy_name,
        factor_name=factor_name,
        definition=factor_definition[:1000] if factor_definition else "",
        logic=strategy_logic[:1000] if strategy_logic else ""
    )

    messages = [{"role": "user", "content": prompt}]
    usage_info = {"cost": 0.0, "prompt_tokens": 0, "completion_tokens": 0}

    async with httpx.AsyncClient(timeout=float(timeout)) as client:
        for attempt in range(max_retries):
            try:
                response = await client.post(
                    f"{Config.get_api_base()}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {Config.get_api_key()}",
                        "Content-Type": "application/json"
                    },
                    json={
                        "model": model,
                        "messages": messages,
                        "response_format": build_response_format(ReasoningResult)
                    }
                )
                response.raise_for_status()
                result = response.json()

                if "usage" in result:
                    usage = result["usage"]
                    usage_info["cost"] = usage.get("cost", 0.0)
                    usage_info["prompt_tokens"] = usage.get("prompt_tokens", 0)
                    usage_info["completion_tokens"] = usage.get("completion_tokens", 0)

                if "error" in result:
                    error_msg = result.get("error", {})
                    if isinstance(error_msg, dict):
                        error_msg = error_msg.get("message", str(error_msg))
                    raise ValueError(f"API返回错误: {error_msg}")

                if "choices" in result and result["choices"]:
                    content = result["choices"][0]["message"]["content"]
                else:
                    raise ValueError(f"无法解析响应: {list(result.keys())}")

                parsed = parse_response(content, ReasoningResult)
                return parsed.strategy_reason, usage_info

            except httpx.HTTPStatusError as e:
                print(f"[尝试 {attempt + 1}/{max_retries}] HTTP错误: {e.response.status_code}")
                if attempt == max_retries - 1:
                    raise
            except Exception as e:
                print(f"[尝试 {attempt + 1}/{max_retries}] 错误: {e}")
                if attempt == max_retries - 1:
                    raise

    raise RuntimeError("生成理由失败")


async def complete_json_batch(
    strategies: list,
    concurrency: int = None
) -> tuple[list, dict]:
    """
    批量补全JSON格式的策略设计理由（因子级别）
    """
    if concurrency is None:
        concurrency = Config.CONCURRENCY

    checkpoint_path = Config.CHECKPOINT_FILE

    # 加载断点
    checkpoint = {}
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                checkpoint = json.load(f)
            print(f"[断点恢复] 已处理: {len(checkpoint)} 条")
        except Exception as e:
            print(f"[WARN] 加载断点失败: {e}")

    # 收集所有需要处理的因子
    tasks_list = []
    for s_idx, strategy in enumerate(strategies):
        strategy_name = strategy.get("strategy_name", "")
        strategy_logic = strategy.get("strategy_logic", "")
        for f_idx, factor in enumerate(strategy.get("factors", [])):
            factor_name = factor.get("factor_name", "")
            factor_definition = factor.get("factor_definition", "")
            reason = factor.get("reason", "")

            # 只处理 reason 为空的因子
            if not reason or reason.strip() == "":
                tasks_list.append({
                    "s_idx": s_idx,
                    "f_idx": f_idx,
                    "strategy_name": strategy_name,
                    "strategy_logic": strategy_logic,
                    "factor_name": factor_name,
                    "factor_definition": factor_definition,
                    "key": generate_factor_key(strategy_name, factor_name, factor_definition)
                })

    total = len(tasks_list)
    if total == 0:
        print("[OK] 所有因子都已有设计理由")
        return strategies, {"total_cost": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0}

    semaphore = asyncio.Semaphore(concurrency)
    completed = [0]
    results_lock = asyncio.Lock()
    total_usage = {"total_cost": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0}

    async def save_checkpoint():
        async with results_lock:
            try:
                with open(checkpoint_path, "w", encoding="utf-8") as f:
                    json.dump(checkpoint, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[WARN] 保存断点失败: {e}")

    async def process_one(task: dict) -> dict:
        async with semaphore:
            completed[0] += 1
            progress = completed[0]

            key = task["key"]

            # 检查是否已处理
            if key in checkpoint and checkpoint[key].get("success"):
                return checkpoint[key]

            display_name = f"{task['strategy_name'][:20]}|{task['factor_name'][:20]}"
            print(f"[{progress}/{total}] 处理: {display_name}...")

            if progress > 1 and Config.REQUEST_DELAY > 0:
                await asyncio.sleep(Config.REQUEST_DELAY)

            try:
                reason, usage_info = await complete_reason_for_factor(
                    strategy_name=task["strategy_name"],
                    strategy_logic=task["strategy_logic"],
                    factor_name=task["factor_name"],
                    factor_definition=task["factor_definition"]
                )
                result_dict = {
                    "s_idx": task["s_idx"],
                    "f_idx": task["f_idx"],
                    "success": True,
                    "reason": reason,
                    "usage": usage_info
                }
                total_usage["total_cost"] += usage_info.get("cost", 0.0)
                total_usage["total_prompt_tokens"] += usage_info.get("prompt_tokens", 0)
                total_usage["total_completion_tokens"] += usage_info.get("completion_tokens", 0)

                print(f"[{progress}/{total}] OK: {display_name}")
            except Exception as e:
                result_dict = {
                    "s_idx": task["s_idx"],
                    "f_idx": task["f_idx"],
                    "success": False,
                    "reason": "",
                    "error": str(e),
                    "usage": {}
                }
                print(f"[{progress}/{total}] FAIL: {display_name} - {e}")

            async with results_lock:
                checkpoint[key] = result_dict
            await save_checkpoint()

            return result_dict

    print(f"需要补全 {total} 个因子，并发数: {concurrency}")
    print("-" * 50)

    try:
        results = await asyncio.gather(*[process_one(t) for t in tasks_list], return_exceptions=True)
    finally:
        await save_checkpoint()

    # 将结果写回 strategies
    for task in tasks_list:
        key = task["key"]
        if key in checkpoint and checkpoint[key].get("success"):
            s_idx = task["s_idx"]
            f_idx = task["f_idx"]
            strategies[s_idx]["factors"][f_idx]["reason"] = checkpoint[key]["reason"]

    return strategies, total_usage


async def complete_json_batch_strategy_level(
    strategies: list,
    concurrency: int = None
) -> tuple[list, dict]:
    """
    批量补全JSON格式的策略设计理由（策略级别）
    每个策略生成一个理由，然后应用到该策略的所有因子
    """
    if concurrency is None:
        concurrency = Config.CONCURRENCY

    checkpoint_path = Config.CHECKPOINT_FILE

    # 加载断点
    checkpoint = {}
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                checkpoint = json.load(f)
            print(f"[断点恢复] 已处理: {len(checkpoint)} 条")
        except Exception as e:
            print(f"[WARN] 加载断点失败: {e}")

    # 收集所有需要处理的策略
    tasks_list = []
    for s_idx, strategy in enumerate(strategies):
        strategy_name = strategy.get("strategy_name", "")
        strategy_logic = strategy.get("strategy_logic", "")
        factors = strategy.get("factors", [])

        # 检查是否有因子需要理由
        needs_reason = any(not f.get("reason", "").strip() for f in factors)

        if needs_reason:
            tasks_list.append({
                "s_idx": s_idx,
                "strategy_name": strategy_name,
                "strategy_logic": strategy_logic,
                "factors": factors,
                "key": generate_strategy_key(strategy_name, strategy_logic)
            })

    total = len(tasks_list)
    if total == 0:
        print("[OK] 所有策略都已有设计理由")
        return strategies, {"total_cost": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0}

    semaphore = asyncio.Semaphore(concurrency)
    completed = [0]
    results_lock = asyncio.Lock()
    total_usage = {"total_cost": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0}

    async def save_checkpoint():
        async with results_lock:
            try:
                with open(checkpoint_path, "w", encoding="utf-8") as f:
                    json.dump(checkpoint, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[WARN] 保存断点失败: {e}")

    async def process_one(task: dict) -> dict:
        async with semaphore:
            completed[0] += 1
            progress = completed[0]

            key = task["key"]

            # 检查是否已处理
            if key in checkpoint and checkpoint[key].get("success"):
                return checkpoint[key]

            display_name = task['strategy_name'][:40]
            print(f"[{progress}/{total}] 处理: {display_name}...")

            if progress > 1 and Config.REQUEST_DELAY > 0:
                await asyncio.sleep(Config.REQUEST_DELAY)

            try:
                reason, usage_info = await complete_reason_for_strategy(
                    strategy_name=task["strategy_name"],
                    strategy_logic=task["strategy_logic"],
                    factors=task["factors"]
                )
                result_dict = {
                    "s_idx": task["s_idx"],
                    "success": True,
                    "reason": reason,
                    "usage": usage_info
                }
                total_usage["total_cost"] += usage_info.get("cost", 0.0)
                total_usage["total_prompt_tokens"] += usage_info.get("prompt_tokens", 0)
                total_usage["total_completion_tokens"] += usage_info.get("completion_tokens", 0)

                print(f"[{progress}/{total}] OK: {display_name}")
            except Exception as e:
                result_dict = {
                    "s_idx": task["s_idx"],
                    "success": False,
                    "reason": "",
                    "error": str(e),
                    "usage": {}
                }
                print(f"[{progress}/{total}] FAIL: {display_name} - {e}")

            async with results_lock:
                checkpoint[key] = result_dict
            await save_checkpoint()

            return result_dict

    print(f"需要补全 {total} 个策略，并发数: {concurrency}")
    print("-" * 50)

    try:
        results = await asyncio.gather(*[process_one(t) for t in tasks_list], return_exceptions=True)
    finally:
        await save_checkpoint()

    # 将结果写回 strategies（策略级别的理由应用到所有因子）
    for task in tasks_list:
        key = task["key"]
        if key in checkpoint and checkpoint[key].get("success"):
            s_idx = task["s_idx"]
            reason = checkpoint[key]["reason"]
            # 将策略理由应用到该策略的所有因子
            for factor in strategies[s_idx].get("factors", []):
                if not factor.get("reason", "").strip():
                    factor["reason"] = reason

    return strategies, total_usage


async def main_json(input_path: Path = None):
    """处理 JSON 格式的输入（策略级别）"""
    print("=" * 50)
    print("策略设计理由补全器 (JSON模式 - 策略级别)")
    print("=" * 50)

    if input_path is None:
        input_path = Config.INPUT_JSON

    Config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 读取输入文件
    print(f"读取文件: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        strategies = json.load(f)
    print(f"共 {len(strategies)} 个策略")

    # 统计因子数量
    total_factors = sum(len(s.get("factors", [])) for s in strategies)

    # 统计需要理由的策略数量
    strategies_need_reason = sum(
        1 for s in strategies
        if any(not f.get("reason", "").strip() for f in s.get("factors", []))
    )
    print(f"共 {total_factors} 个因子")
    print(f"需要补全理由的策略: {strategies_need_reason} 个")
    print("-" * 50)

    if strategies_need_reason == 0:
        print("[OK] 没有需要补全的记录")
        return

    # 批量补全（策略级别）
    strategies, total_usage = await complete_json_batch_strategy_level(strategies)

    # 统计结果
    print("\n" + "=" * 50)
    print("补全结果统计")
    print("=" * 50)

    # 统计策略级别
    new_strategies_need_reason = sum(
        1 for s in strategies
        if any(not f.get("reason", "").strip() for f in s.get("factors", []))
    )
    filled_strategies = strategies_need_reason - new_strategies_need_reason

    # 统计因子级别
    new_empty_factors = sum(
        1 for s in strategies
        for f in s.get("factors", [])
        if not f.get("reason", "").strip()
    )
    filled_factors = total_factors - new_empty_factors

    print(f"成功补全策略: {filled_strategies} 个")
    print(f"因子理由已填充: {filled_factors} 个")
    print(f"仍为空: {new_empty_factors} 个因子")

    print("\n" + "-" * 50)
    print("费用汇总")
    print("-" * 50)
    print(f"总费用: ${total_usage['total_cost']:.6f}")
    print(f"输入Token: {total_usage['total_prompt_tokens']:,}")
    print(f"输出Token: {total_usage['total_completion_tokens']:,}")

    # 导出JSON
    output_path = Config.OUTPUT_JSON
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(strategies, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] JSON已保存至: {output_path}")

    # 清理断点
    if Config.CHECKPOINT_FILE.exists():
        Config.CHECKPOINT_FILE.unlink()
        print("[OK] 已清理断点文件")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="补全策略设计理由")
    parser.add_argument("--input", "-i", type=str, help="输入文件路径 (JSON或Excel)")
    parser.add_argument("--format", "-f", type=str, choices=["json", "excel", "auto"], default="auto",
                        help="输入格式: json, excel, 或 auto (自动检测)")
    args = parser.parse_args()

    if args.input:
        input_path = Path(args.input)
        if args.format == "auto":
            if input_path.suffix.lower() == ".json":
                asyncio.run(main_json(input_path))
            else:
                asyncio.run(main())
        elif args.format == "json":
            asyncio.run(main_json(input_path))
        else:
            asyncio.run(main())
    else:
        # 默认行为：优先使用 JSON 格式
        if Config.INPUT_JSON.exists():
            asyncio.run(main_json())
        else:
            asyncio.run(main())
