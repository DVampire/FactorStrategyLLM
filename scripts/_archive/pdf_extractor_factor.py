"""
PDF Factor Extractor - 从 PDF 中提取因子信息（因子名称、因子表达式、因子设计理由）
"""
import httpx
import json
import base64
import asyncio
import os
from pathlib import Path
from typing import List, Type, TypeVar
from pydantic import BaseModel, Field
from json_repair import repair_json
from PyPDF2 import PdfReader

# 从.env文件中加载环境变量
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
    USE_API = "local"

    # 模型配置
    MODEL_PRO = "gemini-3-pro-preview"
    MODEL_FLASH = "gemini-3-flash-preview"
    DEFAULT_MODEL = MODEL_FLASH

    # 处理参数
    CONCURRENCY = 5
    MAX_RETRIES = 3
    TIMEOUT = 180
    MAX_PDF_SIZE_MB = 20
    REQUEST_DELAY = 1

    @classmethod
    def get_api_base(cls):
        return cls.LOCAL_API_BASE if cls.USE_API == "local" else cls.OPENROUTER_API_BASE

    @classmethod
    def get_api_key(cls):
        return cls.LOCAL_API_KEY if cls.USE_API == "local" else cls.OPENROUTER_API_KEY

    # 输入输出路径
    PDF_DIR = Path(__file__).parent.parent / "data" / "SFT" / "raw" / "PDF_data"
    OUTPUT_DIR = Path(__file__).parent.parent / "data" / "SFT" / "processed" / "PDF_factor"
    OUTPUT_FILE = OUTPUT_DIR / "factors.json"
    OUTPUT_EXCEL = OUTPUT_DIR / "factors.xlsx"

    # 提取Prompt
    DEFAULT_PROMPT = """你是一个量化因子提取专家。请从这份研报PDF中提取**本文提出的所有因子**。

## 提取规则
1. 只提取本文**原创提出或详细定义**的因子，不要提取：
   - 仅在摘要中简单提及的因子
   - 引用其他文献但未给出具体定义的因子
   - 作为对比基准的已有因子（除非给出了完整定义）
2. 一篇研报可能包含多个因子，请全部提取
3. 如果研报没有提出具体的因子定义，返回空列表

## 每个因子需要提取以下3个字段

### 1. 因子名称 (name)
- 因子的中文或英文名称
- 如有缩写，格式为："全称 (缩写)"，例如："市净率 (PB)"

### 2. 因子表达式 (expression)
- 因子的数学定义或计算公式
- 使用 LaTeX 格式书写公式
- 如果是文字描述的计算逻辑，也要完整记录
- 示例：`$PB = \\frac{Price}{Book Value Per Share}$`

### 3. 因子设计理由 (reason)
详细解释该因子为什么有效，包括：
- 该因子捕捉的是什么市场现象/规律？（如动量效应、均值回归、价值效应等）
- 为什么这个因子能预测未来收益？背后的金融逻辑是什么？
- 该因子相比传统因子的优势在哪里？
- 在什么市场环境下该因子表现更好/更差？
"""


# ============ 数据结构定义 ============
class Factor(BaseModel):
    """单个因子的结构"""
    name: str = Field(description="因子名称")
    expression: str = Field(description="因子表达式/计算公式，使用LaTeX格式")
    reason: str = Field(description="因子设计理由：该因子为什么有效？捕捉什么市场规律？")


class ExtractedFactors(BaseModel):
    """研报因子提取结果"""
    title: str = Field(description="研报标题")
    factors: List[Factor] = Field(description="提取的因子列表，如果没有则为空列表")


T = TypeVar('T', bound=BaseModel)


# ============ 核心函数 ============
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

    return schema_class.model_validate(data)


async def extract_pdf(
    pdf_path: str,
    prompt: str = None,
    response_format: Type[T] = ExtractedFactors,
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
                    f"{Config.get_api_base()}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {Config.get_api_key()}",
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
    response_format: Type[T] = ExtractedFactors,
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
    将提取结果导出为Excel文件，一行一个因子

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
    ws.title = "因子列表"

    # 表头：来源文件、研报标题、因子名称、因子表达式、因子设计理由
    headers = ["来源文件", "研报标题", "因子名称", "因子表达式", "因子设计理由"]
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")

    for col, header in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    # 数据行
    row_num = 2

    for r in results:
        if not r.get("success"):
            continue

        filename = Path(r["path"]).name
        data = r["data"]
        title = data.get("title", "")

        for factor in data.get("factors", []):
            ws.cell(row=row_num, column=1, value=sanitize_for_excel(filename))
            ws.cell(row=row_num, column=2, value=sanitize_for_excel(title))
            ws.cell(row=row_num, column=3, value=sanitize_for_excel(factor.get("name", "")))
            ws.cell(row=row_num, column=4, value=sanitize_for_excel(factor.get("expression", "")))
            ws.cell(row=row_num, column=5, value=sanitize_for_excel(factor.get("reason", "")))

            # 设置自动换行
            for col in range(1, 6):
                ws.cell(row=row_num, column=col).alignment = Alignment(wrap_text=True, vertical="top")

            row_num += 1

    # 调整列宽
    column_widths = [30, 40, 25, 50, 60]
    for col, width in enumerate(column_widths, 1):
        ws.column_dimensions[chr(64 + col)].width = width

    # 保存
    wb.save(output_path)
    print(f"[OK] Excel已保存至: {output_path}")
    print(f"   共 {row_num - 2} 条因子记录")


# ============ 主函数 ============
async def main():
    pdf_dir = Config.PDF_DIR
    Config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("提取因子")
    print("=" * 50)

    pdf_files = list(pdf_dir.glob("*.pdf"))

    if not pdf_files:
        print("未找到PDF文件")
        return

    print(f"找到 {len(pdf_files)} 个PDF文件")

    max_size_bytes = Config.MAX_PDF_SIZE_MB * 1024 * 1024
    oversized = [f for f in pdf_files if f.stat().st_size > max_size_bytes]
    if oversized:
        print(f"\n[INFO] 有 {len(oversized)} 个文件超过 {Config.MAX_PDF_SIZE_MB}MB，将使用文本模式:")
        for f in oversized:
            print(f"   - {f.name} ({f.stat().st_size / 1024 / 1024:.1f}MB)")

    print(f"\n待处理: {len(pdf_files)} 个PDF文件")
    print(f"并发数: {Config.CONCURRENCY}")
    print(f"输出文件: {Config.OUTPUT_FILE}")
    print("-" * 50)

    pdf_paths = [str(f) for f in pdf_files]

    try:
        results, total_usage = await extract_pdfs_batch(pdf_paths=pdf_paths)
    except Exception as e:
        print(f"[ERROR] 批量处理异常: {e}")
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
    total_factors = 0

    for r in results:
        filename = Path(r["path"]).name
        if r["success"]:
            success_count += 1
            data = r["data"]
            factor_count = len(data["factors"])
            total_factors += factor_count
            cost = r.get("usage", {}).get("cost", 0)
            print(f"\n[FILE] {filename} (${cost:.6f})")
            print(f"   标题: {data['title']}")
            print(f"   因子数量: {factor_count}")
            for i, f in enumerate(data["factors"], 1):
                print(f"   [{i}] {f['name']}")
        else:
            fail_count += 1
            print(f"\n[FAIL] {filename}")
            print(f"   错误: {r['error']}")

    print("\n" + "=" * 50)
    print(f"处理完成: 成功 {success_count} 个, 失败 {fail_count} 个")
    print(f"共提取因子: {total_factors} 个")
    print(f"JSON已保存至: {Config.OUTPUT_FILE}")

    # 费用汇总
    print("\n" + "-" * 50)
    print("费用汇总 (OpenRouter)")
    print("-" * 50)
    print(f"总费用: ${total_usage['total_cost']:.6f}")
    print(f"输入Token: {total_usage['total_prompt_tokens']:,}")
    print(f"输出Token: {total_usage['total_completion_tokens']:,}")

    # 导出Excel
    try:
        export_to_excel(results)
    except Exception as e:
        print(f"[ERROR] 导出Excel失败: {e}")


if __name__ == "__main__":
    asyncio.run(main())
