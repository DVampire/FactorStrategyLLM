"""
Factor Classifier - 对因子/策略进行分类
1. 判断是否需要深度学习
2. 判断是单股策略还是多股策略
"""
import httpx
import json
import asyncio
import os
from pathlib import Path
from typing import List, Type, TypeVar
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

    DEFAULT_MODEL = "google/gemini-3-pro-preview"

    # 处理参数
    CONCURRENCY = 10
    MAX_RETRIES = 3
    TIMEOUT = 60
    REQUEST_DELAY = 0.5

    # 输入输出路径
    INPUT_FILE = Path(__file__).parent.parent / "data" / "SFT" / "20251224-SFT-因子策略.xlsx"
    OUTPUT_DIR = Path(__file__).parent.parent / "data" / "SFT" / "processed"
    OUTPUT_FILE = OUTPUT_DIR / "factor_classified.xlsx"
    CHECKPOINT_FILE = OUTPUT_DIR / "factor_classified_checkpoint.json"


# ============ 数据结构定义 ============
class Classification(BaseModel):
    """分类结果"""
    is_deep_learning: bool = Field(description="是否需要深度学习/机器学习模型。True=需要神经网络、LSTM、Transformer、GNN等深度学习模型；False=传统量化因子，可用简单数学公式计算")
    is_multi_stock: bool = Field(description="是否是多股策略。True=需要多只股票的数据进行横截面比较或排序选股；False=单股策略，只需要单只股票的历史数据")
    reasoning: str = Field(description="简要说明分类理由，30字以内")


T = TypeVar('T', bound=BaseModel)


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


CLASSIFY_PROMPT = """你是一个量化策略分类专家。请根据以下因子/策略信息，判断：

1. **是否需要深度学习** (is_deep_learning)
   - True: 需要神经网络(CNN/RNN/LSTM/GRU)、Transformer、注意力机制、GNN图神经网络、Autoencoder、VAE、强化学习等深度学习/机器学习模型
   - False: 传统量化因子，可以用简单数学公式、统计指标(均值/标准差/相关系数)、技术指标(MACD/RSI/布林带)等计算

2. **是否是多股策略** (is_multi_stock)
   - True: 需要多只股票的数据进行横截面比较、排序选股、行业轮动、配对交易等
   - False: 单股策略，只需要单只股票的历史OHLCV数据即可计算

## 输入信息

策略名称: {strategy_name}
因子: {factor_name}
定义: {definition}
策略设计理由: {reason}
策略逻辑: {logic}

请判断并给出分类结果。"""


async def classify_factor(
    row_data: dict,
    model: str = None,
    max_retries: int = None,
    timeout: int = None
) -> tuple[Classification, dict]:
    """
    分类单个因子/策略
    """
    if model is None:
        model = Config.DEFAULT_MODEL
    if max_retries is None:
        max_retries = Config.MAX_RETRIES
    if timeout is None:
        timeout = Config.TIMEOUT

    prompt = CLASSIFY_PROMPT.format(
        strategy_name=row_data.get("策略名称", ""),
        factor_name=row_data.get("因子", ""),
        definition=row_data.get("因子或因子策略定义", ""),
        reason=str(row_data.get("策略设计理由", ""))[:500],
        logic=str(row_data.get("策略逻辑", ""))[:500]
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
                        "response_format": build_response_format(Classification)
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

                return parse_response(content, Classification), usage_info

            except httpx.HTTPStatusError as e:
                print(f"[尝试 {attempt + 1}/{max_retries}] HTTP错误: {e.response.status_code}")
                if attempt == max_retries - 1:
                    raise
            except Exception as e:
                print(f"[尝试 {attempt + 1}/{max_retries}] 错误: {e}")
                if attempt == max_retries - 1:
                    raise

    raise RuntimeError("分类失败")


async def classify_batch(
    df: pd.DataFrame,
    concurrency: int = None
) -> tuple[pd.DataFrame, dict]:
    """
    批量分类（支持断点续传）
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

    total = len(df)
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

    async def process_one(idx: int, row: pd.Series) -> dict:
        async with semaphore:
            completed[0] += 1
            progress = completed[0]

            # 检查是否已处理
            key = str(idx)
            if key in checkpoint:
                return checkpoint[key]

            strategy_name = str(row.get("策略名称", ""))[:30]
            print(f"[{progress}/{total}] 处理: {strategy_name}...")

            if progress > 1 and Config.REQUEST_DELAY > 0:
                await asyncio.sleep(Config.REQUEST_DELAY)

            try:
                row_dict = row.to_dict()
                result, usage_info = await classify_factor(row_dict)
                result_dict = {
                    "idx": idx,
                    "success": True,
                    "is_deep_learning": result.is_deep_learning,
                    "is_multi_stock": result.is_multi_stock,
                    "reasoning": result.reasoning,
                    "usage": usage_info
                }
                total_usage["total_cost"] += usage_info.get("cost", 0.0)
                total_usage["total_prompt_tokens"] += usage_info.get("prompt_tokens", 0)
                total_usage["total_completion_tokens"] += usage_info.get("completion_tokens", 0)

                dl_label = "深度学习" if result.is_deep_learning else "传统因子"
                stock_label = "多股" if result.is_multi_stock else "单股"
                print(f"[{progress}/{total}] OK: {strategy_name} -> {dl_label}, {stock_label}")
            except Exception as e:
                result_dict = {
                    "idx": idx,
                    "success": False,
                    "is_deep_learning": None,
                    "is_multi_stock": None,
                    "reasoning": str(e),
                    "usage": {}
                }
                print(f"[{progress}/{total}] FAIL: {strategy_name} - {e}")

            async with results_lock:
                checkpoint[key] = result_dict
            await save_checkpoint()

            return result_dict

    print(f"开始处理 {total} 条记录，并发数: {concurrency}")
    print("-" * 50)

    try:
        tasks = [process_one(idx, row) for idx, row in df.iterrows()]
        results = await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        await save_checkpoint()

    # 合并结果到DataFrame
    is_dl_list = []
    is_multi_list = []
    reasoning_list = []

    for idx in range(len(df)):
        key = str(idx)
        if key in checkpoint and checkpoint[key].get("success"):
            is_dl_list.append(checkpoint[key]["is_deep_learning"])
            is_multi_list.append(checkpoint[key]["is_multi_stock"])
            reasoning_list.append(checkpoint[key]["reasoning"])
        else:
            is_dl_list.append(None)
            is_multi_list.append(None)
            reasoning_list.append("处理失败")

    df_result = df.copy()
    df_result["是否深度学习"] = is_dl_list
    df_result["是否多股策略"] = is_multi_list
    df_result["分类理由"] = reasoning_list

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


def export_to_excel(df: pd.DataFrame, output_path: str = None):
    """导出为Excel"""
    if output_path is None:
        output_path = Config.OUTPUT_FILE

    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, Alignment, PatternFill
    except ImportError:
        print("[WARN] 需要安装openpyxl: pip install openpyxl")
        return

    wb = Workbook()
    ws = wb.active
    ws.title = "因子分类结果"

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
    for col_idx, col_name in enumerate(headers, 1):
        if col_name in ["策略代码", "策略逻辑", "策略设计理由"]:
            ws.column_dimensions[chr(64 + col_idx) if col_idx <= 26 else f"{chr(64 + (col_idx-1)//26)}{chr(64 + (col_idx-1)%26 + 1)}"].width = 50
        elif col_name in ["是否深度学习", "是否多股策略"]:
            ws.column_dimensions[chr(64 + col_idx) if col_idx <= 26 else f"{chr(64 + (col_idx-1)//26)}{chr(64 + (col_idx-1)%26 + 1)}"].width = 15
        else:
            ws.column_dimensions[chr(64 + col_idx) if col_idx <= 26 else f"{chr(64 + (col_idx-1)//26)}{chr(64 + (col_idx-1)%26 + 1)}"].width = 30

    wb.save(output_path)
    print(f"[OK] Excel已保存至: {output_path}")


# ============ 主函数 ============
async def main():
    print("=" * 50)
    print("因子/策略分类器")
    print("=" * 50)

    Config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 读取输入文件
    print(f"读取文件: {Config.INPUT_FILE}")
    df = pd.read_excel(Config.INPUT_FILE)
    print(f"共 {len(df)} 条记录")
    print(f"列: {list(df.columns)}")
    print("-" * 50)

    # 批量分类
    df_result, total_usage = await classify_batch(df)

    # 统计结果
    print("\n" + "=" * 50)
    print("分类结果统计")
    print("=" * 50)

    dl_count = df_result["是否深度学习"].sum() if df_result["是否深度学习"].notna().any() else 0
    traditional_count = (~df_result["是否深度学习"]).sum() if df_result["是否深度学习"].notna().any() else 0
    multi_count = df_result["是否多股策略"].sum() if df_result["是否多股策略"].notna().any() else 0
    single_count = (~df_result["是否多股策略"]).sum() if df_result["是否多股策略"].notna().any() else 0

    print(f"深度学习因子: {dl_count}")
    print(f"传统因子: {traditional_count}")
    print(f"多股策略: {multi_count}")
    print(f"单股策略: {single_count}")

    print("\n" + "-" * 50)
    print("费用汇总")
    print("-" * 50)
    print(f"总费用: ${total_usage['total_cost']:.6f}")
    print(f"输入Token: {total_usage['total_prompt_tokens']:,}")
    print(f"输出Token: {total_usage['total_completion_tokens']:,}")

    # 导出Excel
    export_to_excel(df_result)

    # 删除断点文件
    if Config.CHECKPOINT_FILE.exists():
        Config.CHECKPOINT_FILE.unlink()
        print("[OK] 已清理断点文件")


if __name__ == "__main__":
    asyncio.run(main())
