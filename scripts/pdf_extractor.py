"""
PDF Extractor - 使用 Gemini 多模态能力提取 PDF 内容并返回结构化 JSON
"""
import httpx
import json
import base64
import asyncio
import ast
import tempfile
import os
from pathlib import Path
from typing import List, Optional, Type, TypeVar
from pydantic import BaseModel, Field
from json_repair import repair_json
from PyPDF2 import PdfReader

# 从.env文件中加载环境变量
from dotenv import load_dotenv
load_dotenv(verbose=True)


# ============ 配置 ============
class Config:
    # API配置
    OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "<your openrouter api key>")
    DEFAULT_MODEL = "google/gemini-3-flash-preview"  # 或 "google/gemini-3-pro-preview"

    # 处理参数
    CONCURRENCY = 5          # 并发数
    MAX_RETRIES = 3          # 单个PDF最大重试次数
    TIMEOUT = 180            # 请求超时时间（秒）
    MAX_PDF_SIZE_MB = 20   # PDF最大大小限制（MB），超过此大小的文件将被跳过
    REQUEST_DELAY = 1        # 每个请求之间的延迟（秒），防止限流

    # 输入输出路径
    PDF_DIR = Path(__file__).parent.parent / "data" / "SFT" / "raw" / "PDF_data"  # PDF输入文件夹
    OUTPUT_DIR = Path(__file__).parent.parent / "data" / "SFT" / "processed" / "PDF_data"  # 输出文件夹
    OUTPUT_FILE = OUTPUT_DIR / "PDF_data.json"  # 输出JSON文件
    OUTPUT_EXCEL = OUTPUT_DIR / "PDF_data.xlsx"  # 输出Excel文件

    

    # 提取Prompt
    DEFAULT_PROMPT = """你是一个量化策略提取专家。请从这份研报PDF中提取**本文提出的核心策略**。

## 提取规则
1. 只提取本文**原创提出**的策略，不要提取：
   - 摘要中简单提及的策略
   - 引用其他文献的策略
   - 作为对比基准的已有策略
2. 一篇研报可能包含多个核心策略，请全部提取
3. 如果研报没有提出具体可执行的策略，返回空列表

## 每个策略需要提取
1. **名称**：策略的中英文名称
2. **因子**：策略使用的核心因子名称
3. **定义**：因子的数学定义，使用LaTeX公式
4. **策略逻辑**：完整的交易规则，包括做多、做空、观望的条件
5. **设计理由（COT）**：详细解释该策略为什么有效，包括：
   - 该策略捕捉的是什么市场现象/规律？（如动量效应、均值回归、市场微观结构等）
   - 为什么这个因子/信号能预测未来收益？背后的金融逻辑是什么？
   - 该策略相比传统方法的优势在哪里？
   - 在什么市场环境下该策略表现更好/更差？
6. **策略类型**：
   - `rule_based`: 规则型策略（如均线、RSI、布林带等，可直接用代码实现）
   - `model_based`: 模型型策略（如机器学习、深度学习，需要预训练模型）
7. **策略代码**：Python代码

## 代码规范（必须严格遵守）

### 规则型策略 (rule_based) 代码模板：
```python
import pandas as pd
import numpy as np

def generate_signal(df: pd.DataFrame) -> pd.Series:
    '''
    Args:
        df: DataFrame，包含列：open, high, low, close, volume
            以及可能需要的技术指标列（如 ma_5, ma_20, rsi_14 等，假设已计算好）
    Returns:
        pd.Series: 信号，1=做多, -1=做空, 0=观望
    '''
    signal = pd.Series(0, index=df.index)

    # 直接使用df中的列实现策略逻辑
    # 例如: signal[df['close'] > df['ma_20']] = 1

    return signal
```

### 模型型策略 (model_based) 代码模板：
```python
import pandas as pd
import numpy as np

def generate_signal(df: pd.DataFrame) -> pd.Series:
    '''
    Args:
        df: DataFrame，必须包含 'model_score' 列（模型预测的分数/收益率）
            model_score 由外部模型预先计算好
    Returns:
        pd.Series: 信号，1=做多, -1=做空, 0=观望
    '''
    signal = pd.Series(0, index=df.index)

    # 基于模型分数生成信号（假设 model_score 列已存在）
    # 例如：分数排名前10%做多，后10%做空
    score = df['model_score']
    signal[score >= score.quantile(0.9)] = 1
    signal[score <= score.quantile(0.1)] = -1

    return signal
```

## 代码要求
- 函数名必须是 `generate_signal`
- 输入必须是 `df: pd.DataFrame`
- 返回必须是 `pd.Series`，值为 1, -1, 0
- **禁止**使用未定义的变量、函数或外部模型对象
- **禁止**在代码中定义或调用神经网络/机器学习模型
- 规则型策略：直接用df的列计算信号
- 模型型策略：假设df中已有 `model_score` 列，只写信号生成逻辑
"""


# ============ 数据结构定义 ============
class Strategy(BaseModel):
    """单个策略的结构"""
    name: str = Field(description="策略名称，中英文")
    factor: str = Field(description="核心因子名称")
    definition: str = Field(description="因子的数学定义，使用LaTeX公式")
    logic: str = Field(description="策略逻辑，包括做多、做空、观望条件")
    reason: str = Field(description="策略设计理由(COT)：该策略为什么有效？捕捉什么市场规律？背后的金融逻辑是什么？")
    strategy_type: str = Field(description="策略类型: rule_based 或 model_based")
    code: str = Field(description="Python策略代码，函数名generate_signal")
    code_valid: bool = Field(default=True, description="代码语法是否有效")
    code_error: Optional[str] = Field(default=None, description="代码语法错误信息")


class ExtractedStrategies(BaseModel):
    """研报提取结果"""
    title: str = Field(description="研报标题")
    strategies: List[Strategy] = Field(description="提取的核心策略列表，如果没有则为空列表")


T = TypeVar('T', bound=BaseModel)


# ============ 核心函数 ============
def fix_code_newlines(code: str) -> str:
    """修复代码中的字面换行符"""
    if r'\n' in code:
        code = code.replace(r'\n', '\n')
    if r'\t' in code:
        code = code.replace(r'\t', '\t')
    return code


def validate_python_code(code: str) -> tuple[bool, Optional[str]]:
    """
    验证Python代码语法是否正确

    Args:
        code: Python代码字符串

    Returns:
        tuple: (是否有效, 错误信息或None)
    """
    try:
        ast.parse(code)
        return True, None
    except SyntaxError as e:
        return False, f"语法错误 (行{e.lineno}): {e.msg}"
    except Exception as e:
        return False, f"解析错误: {str(e)}"


def validate_and_fix_strategies(data: dict) -> dict:
    """
    验证并标记策略代码的有效性

    Args:
        data: 包含strategies的字典

    Returns:
        dict: 添加了code_valid和code_error字段的数据
    """
    if "strategies" not in data:
        return data

    for strategy in data["strategies"]:
        code = strategy.get("code", "")
        if code:
            # 先尝试修复换行符问题
            code = fix_code_newlines(code)
            strategy["code"] = code

            is_valid, error_msg = validate_python_code(code)
            strategy["code_valid"] = is_valid
            strategy["code_error"] = error_msg
        else:
            strategy["code_valid"] = False
            strategy["code_error"] = "代码为空"

        # 确保reason字段存在
        if "reason" not in strategy:
            strategy["reason"] = ""

        # 确保strategy_type字段存在，默认为rule_based
        if "strategy_type" not in strategy:
            strategy["strategy_type"] = "rule_based"

    return data


def encode_pdf_to_base64(pdf_path: str) -> str:
    """将PDF文件编码为base64"""
    with open(pdf_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def extract_text_from_pdf(pdf_path: str) -> str:
    """从PDF中提取纯文本"""
    reader = PdfReader(pdf_path)
    text_parts = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            text_parts.append(text)
    return "\n\n".join(text_parts)


def build_messages(pdf_base64: str, prompt: str) -> List[dict]:
    """构建发送给API的消息（PDF base64模式）"""
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "file",
                    "file": {
                        "filename": "document.pdf",
                        "file_data": f"data:application/pdf;base64,{pdf_base64}"
                    }
                }
            ]
        }
    ]


def build_text_messages(text: str, prompt: str) -> List[dict]:
    """构建发送给API的消息（纯文本模式，用于大文件）"""
    return [
        {
            "role": "user",
            "content": f"{prompt}\n\n--- 以下是研报内容 ---\n\n{text}"
        }
    ]


def build_response_format(schema_class: Type[BaseModel]) -> dict:
    """将Pydantic模型转换为JSON Schema格式"""
    schema = schema_class.model_json_schema()

    # 处理 $defs 引用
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

    # 确保所有object类型都有additionalProperties: false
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
    """解析API响应，带json_repair容错，并验证代码语法"""
    data = None

    # 第1层：直接解析
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        pass

    # 第2层：json_repair修复
    if data is None:
        try:
            repaired = repair_json(content)
            data = json.loads(repaired)
        except Exception as e:
            raise ValueError(f"JSON解析失败: {e}\n原始内容: {content[:500]}")

    # 验证策略代码语法
    data = validate_and_fix_strategies(data)

    return schema_class.model_validate(data)


async def extract_pdf(
    pdf_path: str,
    prompt: str = None,
    response_format: Type[T] = ExtractedStrategies,
    model: str = None,
    max_retries: int = None,
    timeout: int = None
) -> tuple[T, dict]:
    """
    提取单个PDF的内容

    Args:
        pdf_path: PDF文件路径
        prompt: 提取指令，默认使用Config.DEFAULT_PROMPT
        response_format: Pydantic模型类，定义输出结构
        model: 使用的模型，默认使用Config.DEFAULT_MODEL
        max_retries: 最大重试次数，默认使用Config.MAX_RETRIES
        timeout: 请求超时时间，默认使用Config.TIMEOUT

    Returns:
        tuple: (解析后的Pydantic模型实例, 费用信息dict)
               费用信息: {"cost": float, "prompt_tokens": int, "completion_tokens": int}
    """
    if prompt is None:
        prompt = Config.DEFAULT_PROMPT
    if model is None:
        model = Config.DEFAULT_MODEL
    if max_retries is None:
        max_retries = Config.MAX_RETRIES
    if timeout is None:
        timeout = Config.TIMEOUT

    # 检查文件大小，超过限制则用文本模式
    file_size_mb = Path(pdf_path).stat().st_size / 1024 / 1024
    if file_size_mb > Config.MAX_PDF_SIZE_MB:
        print(f"   [TEXT] 文件过大({file_size_mb:.1f}MB)，使用文本模式")
        pdf_text = extract_text_from_pdf(pdf_path)
        messages = build_text_messages(pdf_text, prompt)
    else:
        pdf_base64 = encode_pdf_to_base64(pdf_path)
        messages = build_messages(pdf_base64, prompt)

    usage_info = {"cost": 0.0, "prompt_tokens": 0, "completion_tokens": 0}

    async with httpx.AsyncClient(timeout=float(timeout)) as client:
        for attempt in range(max_retries):
            try:
                response = await client.post(
                    f"{Config.OPENROUTER_API_BASE}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {Config.OPENROUTER_API_KEY}",
                        "Content-Type": "application/json"
                    },
                    json={
                        "model": model,
                        "messages": messages,
                        "response_format": build_response_format(response_format)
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
                elif "content" in result:
                    content = result["content"]
                elif "message" in result:
                    content = result["message"].get("content", str(result["message"]))
                else:
                    raise ValueError(f"无法解析响应: {list(result.keys())}")

                return parse_response(content, response_format), usage_info

            except httpx.HTTPStatusError as e:
                print(f"[尝试 {attempt + 1}/{max_retries}] HTTP错误: {e.response.status_code}")
                if attempt == max_retries - 1:
                    raise
            except Exception as e:
                print(f"[尝试 {attempt + 1}/{max_retries}] 错误: {e}")
                if attempt == max_retries - 1:
                    raise

    raise RuntimeError("提取失败")


async def extract_pdfs_batch(
    pdf_paths: List[str],
    prompt: str = None,
    response_format: Type[T] = ExtractedStrategies,
    model: str = None,
    concurrency: int = None,
    output_file: str = None
) -> tuple[List[dict], dict]:
    """
    批量提取多个PDF（支持断点续传）

    Args:
        pdf_paths: PDF文件路径列表
        prompt: 提取指令，默认使用Config.DEFAULT_PROMPT
        response_format: Pydantic模型类
        model: 使用的模型，默认使用Config.DEFAULT_MODEL
        concurrency: 并发数，默认使用Config.CONCURRENCY
        output_file: 输出文件路径，默认使用Config.OUTPUT_FILE
            每处理完一个PDF就会保存，支持断点续传

    Returns:
        tuple: (结果列表, 费用汇总dict)
               结果列表每项包含 {path, success, data/error, usage}
               费用汇总: {"total_cost": float, "total_prompt_tokens": int, "total_completion_tokens": int}
    """
    if prompt is None:
        prompt = Config.DEFAULT_PROMPT
    if model is None:
        model = Config.DEFAULT_MODEL
    if concurrency is None:
        concurrency = Config.CONCURRENCY
    if output_file is None:
        output_file = Config.OUTPUT_FILE

    # ========== 断点续传：加载已处理的结果 ==========
    existing_results = {}
    output_path = Path(output_file)
    if output_path.exists():
        try:
            with open(output_path, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
                for item in existing_data:
                    if item.get("success"):
                        existing_results[item["path"]] = item
            print(f"[OK] 检测到已有结果文件，已处理成功: {len(existing_results)} 个")
        except Exception as e:
            print(f"[WARN] 读取已有结果文件失败: {e}，将重新处理所有文件")

    # 过滤出需要处理的PDF
    pending_paths = [p for p in pdf_paths if p not in existing_results]
    skipped_count = len(pdf_paths) - len(pending_paths)

    if skipped_count > 0:
        print(f"[SKIP] 跳过已处理: {skipped_count} 个")
    if not pending_paths:
        print("[OK] 所有PDF已处理完成，无需重新处理")
        # 计算已有结果的费用
        total_usage = {"total_cost": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0}
        for r in existing_results.values():
            if "usage" in r:
                total_usage["total_cost"] += r["usage"].get("cost", 0.0)
                total_usage["total_prompt_tokens"] += r["usage"].get("prompt_tokens", 0)
                total_usage["total_completion_tokens"] += r["usage"].get("completion_tokens", 0)
        return list(existing_results.values()), total_usage

    print(f"-> 待处理: {len(pending_paths)} 个")
    print("-" * 50)

    # ========== 处理PDF ==========
    total = len(pending_paths)
    semaphore = asyncio.Semaphore(concurrency)
    completed = [0]
    results_lock = asyncio.Lock()

    # 合并已有结果
    all_results = dict(existing_results)

    # 费用统计
    total_usage = {"total_cost": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0}
    # 先累加已有结果的费用
    for r in existing_results.values():
        if "usage" in r:
            total_usage["total_cost"] += r["usage"].get("cost", 0.0)
            total_usage["total_prompt_tokens"] += r["usage"].get("prompt_tokens", 0)
            total_usage["total_completion_tokens"] += r["usage"].get("completion_tokens", 0)

    async def save_results():
        """保存当前结果到文件"""
        async with results_lock:
            try:
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(list(all_results.values()), f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[WARN] 保存JSON失败: {e}")

    async def process_one(path: str) -> dict:
        async with semaphore:
            completed[0] += 1
            idx = completed[0]
            filename = Path(path).name
            print(f"[{idx}/{total}] 处理中: {filename}")

            # 请求延迟，防止限流
            if idx > 1 and Config.REQUEST_DELAY > 0:
                await asyncio.sleep(Config.REQUEST_DELAY)

            try:
                result, usage_info = await extract_pdf(path, prompt, response_format, model)
                result_dict = {
                    "path": path,
                    "success": True,
                    "data": result.model_dump(),
                    "usage": usage_info
                }
                # 累加费用
                total_usage["total_cost"] += usage_info.get("cost", 0.0)
                total_usage["total_prompt_tokens"] += usage_info.get("prompt_tokens", 0)
                total_usage["total_completion_tokens"] += usage_info.get("completion_tokens", 0)

                cost_str = f"${usage_info.get('cost', 0):.6f}"
                print(f"[{idx}/{total}] OK 完成: {filename} (费用: {cost_str})")
            except Exception as e:
                result_dict = {"path": path, "success": False, "error": str(e), "usage": {}}
                print(f"[{idx}/{total}] FAIL 失败: {filename} - {e}")

            # 保存结果（每处理完一个就保存，确保断点续传）
            async with results_lock:
                all_results[path] = result_dict
            await save_results()

            return result_dict

    # 使用try-finally确保即使出错也能保存结果
    try:
        tasks = [process_one(p) for p in pending_paths]
        await asyncio.gather(*tasks, return_exceptions=True)
    except Exception as e:
        print(f"[ERROR] 批量处理出错: {e}")
    finally:
        # 确保最终结果被保存
        await save_results()
        print(f"[OK] 结果已保存至: {output_file}")

    return list(all_results.values()), total_usage


def sanitize_for_excel(text: str) -> str:
    """
    清理文本使其可以安全写入Excel
    Excel不允许某些特殊字符组合（如以=开头的公式、某些LaTeX字符等）
    """
    if not text:
        return text

    # 移除Excel非法字符
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    text = ILLEGAL_CHARACTERS_RE.sub('', text)

    # 如果以=、+、-、@开头，添加单引号前缀防止被解释为公式
    if text and text[0] in ('=', '+', '-', '@'):
        text = "'" + text
    return text


def export_to_excel(results: List[dict], output_path: str = None):
    """
    将提取结果导出为Excel文件，一行一个策略

    Args:
        results: extract_pdfs_batch返回的结果列表
        output_path: 输出文件路径，默认使用Config.OUTPUT_EXCEL
    """
    if output_path is None:
        output_path = Config.OUTPUT_EXCEL

    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, Alignment, PatternFill
    except ImportError:
        print("[WARN] 需要安装openpyxl: pip install openpyxl")
        return

    wb = Workbook()
    ws = wb.active
    ws.title = "策略列表"

    # 表头 (新增: 策略类型)
    headers = ["来源文件", "研报标题", "策略名称", "策略类型", "因子", "定义", "设计理由(COT)", "策略逻辑", "代码", "代码有效", "错误信息"]
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")

    for col, header in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    # 数据行
    row_num = 2
    valid_count = 0
    invalid_count = 0
    rule_based_count = 0
    model_based_count = 0

    for r in results:
        if not r.get("success"):
            continue

        filename = Path(r["path"]).name
        data = r["data"]
        title = data.get("title", "")

        for strategy in data.get("strategies", []):
            ws.cell(row=row_num, column=1, value=sanitize_for_excel(filename))
            ws.cell(row=row_num, column=2, value=sanitize_for_excel(title))
            ws.cell(row=row_num, column=3, value=sanitize_for_excel(strategy.get("name", "")))

            # 策略类型
            strategy_type = strategy.get("strategy_type", "rule_based")
            type_display = "规则型" if strategy_type == "rule_based" else "模型型"
            ws.cell(row=row_num, column=4, value=type_display)
            if strategy_type == "model_based":
                ws.cell(row=row_num, column=4).fill = PatternFill(start_color="FFF3CD", end_color="FFF3CD", fill_type="solid")
                model_based_count += 1
            else:
                rule_based_count += 1

            ws.cell(row=row_num, column=5, value=sanitize_for_excel(strategy.get("factor", "")))
            ws.cell(row=row_num, column=6, value=sanitize_for_excel(strategy.get("definition", "")))
            ws.cell(row=row_num, column=7, value=sanitize_for_excel(strategy.get("reason", "")))
            ws.cell(row=row_num, column=8, value=sanitize_for_excel(strategy.get("logic", "")))
            ws.cell(row=row_num, column=9, value=sanitize_for_excel(strategy.get("code", "")))

            # 代码有效性
            code_valid = strategy.get("code_valid", True)
            ws.cell(row=row_num, column=10, value="是" if code_valid else "否")
            ws.cell(row=row_num, column=11, value=strategy.get("code_error", ""))

            # 统计
            if code_valid:
                valid_count += 1
            else:
                invalid_count += 1
                # 标红无效代码行
                ws.cell(row=row_num, column=10).fill = PatternFill(start_color="FF6B6B", end_color="FF6B6B", fill_type="solid")

            # 设置自动换行
            for col in range(1, 12):
                ws.cell(row=row_num, column=col).alignment = Alignment(wrap_text=True, vertical="top")

            row_num += 1

    # 调整列宽
    column_widths = [25, 35, 25, 10, 15, 40, 30, 40, 60, 8, 30]
    for col, width in enumerate(column_widths, 1):
        ws.column_dimensions[chr(64 + col)].width = width

    # 保存
    wb.save(output_path)
    print(f"[OK] Excel已保存至: {output_path}")
    print(f"   共 {row_num - 2} 条策略记录")
    print(f"   策略类型: 规则型 {rule_based_count} 条, 模型型 {model_based_count} 条")
    print(f"   代码有效: {valid_count} 条, 代码无效: {invalid_count} 条")


# ============ 测试代码 ============
async def main():
    # 使用Config中的路径配置
    pdf_dir = Config.PDF_DIR

    # 确保输出目录存在
    Config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("提取策略")
    print("=" * 50)

    pdf_files = list(pdf_dir.glob("*.pdf"))

    if not pdf_files:
        print("未找到PDF文件")
        return

    print(f"找到 {len(pdf_files)} 个PDF文件")

    # 统计文件大小
    max_size_bytes = Config.MAX_PDF_SIZE_MB * 1024 * 1024
    oversized = [f for f in pdf_files if f.stat().st_size > max_size_bytes]
    if oversized:
        print(f"\n[INFO] 有 {len(oversized)} 个文件超过 {Config.MAX_PDF_SIZE_MB}MB，将使用文本模式:")
        for f in oversized:
            print(f"   - {f.name} ({f.stat().st_size / 1024 / 1024:.1f}MB)")

    print(f"\n待处理: {len(pdf_files)} 个PDF文件")
    print(f"并发数: {Config.CONCURRENCY}")
    print(f"请求延迟: {Config.REQUEST_DELAY}s")
    print(f"输出文件: {Config.OUTPUT_FILE}")
    print("-" * 50)

    # 批量提取所有PDF
    pdf_paths = [str(f) for f in pdf_files]

    try:
        results, total_usage = await extract_pdfs_batch(pdf_paths=pdf_paths)
    except Exception as e:
        print(f"[ERROR] 批量处理异常: {e}")
        # 尝试从文件加载已保存的结果
        output_path = Path(Config.OUTPUT_FILE)
        if output_path.exists():
            with open(output_path, "r", encoding="utf-8") as f:
                results = json.load(f)
            total_usage = {"total_cost": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0}
            for r in results:
                if "usage" in r:
                    total_usage["total_cost"] += r["usage"].get("cost", 0.0)
                    total_usage["total_prompt_tokens"] += r["usage"].get("prompt_tokens", 0)
                    total_usage["total_completion_tokens"] += r["usage"].get("completion_tokens", 0)
            print(f"[OK] 已从文件恢复 {len(results)} 条结果")
        else:
            print("[ERROR] 无法恢复结果")
            return

    # 打印结果汇总
    print("\n" + "=" * 50)
    print("提取结果汇总")
    print("=" * 50)

    success_count = 0
    fail_count = 0
    total_strategies = 0

    for r in results:
        filename = Path(r["path"]).name
        if r["success"]:
            success_count += 1
            data = r["data"]
            strategy_count = len(data["strategies"])
            total_strategies += strategy_count
            cost = r.get("usage", {}).get("cost", 0)
            print(f"\n[FILE] {filename} (${cost:.6f})")
            print(f"   标题: {data['title']}")
            print(f"   策略数量: {strategy_count}")
            for i, s in enumerate(data["strategies"], 1):
                print(f"   [{i}] {s['name']}")
        else:
            fail_count += 1
            print(f"\n[FAIL] {filename}")
            print(f"   错误: {r['error']}")

    print("\n" + "=" * 50)
    print(f"处理完成: 成功 {success_count} 个, 失败 {fail_count} 个")
    print(f"共提取策略: {total_strategies} 个")
    print(f"JSON已保存至: {Config.OUTPUT_FILE}")

    # 费用汇总
    print("\n" + "-" * 50)
    print("费用汇总 (OpenRouter)")
    print("-" * 50)
    print(f"总费用: ${total_usage['total_cost']:.6f}")
    print(f"输入Token: {total_usage['total_prompt_tokens']:,}")
    print(f"输出Token: {total_usage['total_completion_tokens']:,}")
    print(f"总Token: {total_usage['total_prompt_tokens'] + total_usage['total_completion_tokens']:,}")

    # 导出Excel (用try保护)
    try:
        export_to_excel(results)
    except Exception as e:
        print(f"[ERROR] 导出Excel失败: {e}")


if __name__ == "__main__":
    asyncio.run(main())
