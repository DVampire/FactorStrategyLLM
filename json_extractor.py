"""
JSON Extractor - 使用 Gemini 多模态能力提取聚宽策略 JSON 并返回结构化 JSON
"""
import httpx
import json
import asyncio
import ast
from pathlib import Path
from typing import List, Optional, Type, TypeVar
from pydantic import BaseModel, Field
from json_repair import repair_json


# ============ 配置 ============
class Config:
    # API配置
    OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
    OPENROUTER_API_KEY = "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"
    DEFAULT_MODEL = "google/gemini-3-flash-preview"  # 或 "google/gemini-3-pro-preview"

    # 处理参数
    CONCURRENCY = 2          # 并发数
    MAX_RETRIES = 2          # 单个JSON最大重试次数
    TIMEOUT = 180            # 请求超时时间（秒）
    REQUEST_DELAY = 2        # 每个请求之间的延迟（秒），防止限流

    # 输入输出路径
    JSON_DIR = "json_code"                              # JSON文件夹
    OUTPUT_DIR = "json_after_gemini"                    # 输出文件夹
    PROGRESS_FILE = "json_after_gemini/progress.json"   # 进度文件（用于断点续传）

    # 提取Prompt（从 test.ipynb 中提取）
    DEFAULT_PROMPT = """你是一个量化策略分析专家。我会给你一个聚宽平台的策略代码和描述，请你深入分析并提取策略信息。

## 分析重点
1. **代码是核心**：策略的主要逻辑都在代码中，仔细分析代码的选股逻辑、交易规则、参数设置
2. **描述作为补充**：描述可能包含策略的背景、理由、改进思路等信息
3. **标题仅供参考**：标题可能包含策略简要信息或性能指标

## 需要提取的信息

### 1. 策略名称
- 根据代码逻辑和描述，总结一个准确的策略名称（中文）

### 2. 核心因子
- 识别策略使用的核心因子（如：市值、动量、成交量、财务指标等）
- **以字符串形式返回**，多个因子用逗号和空格分隔（例如："市值, ROE, 动量"）

### 3. 因子定义
- 用数学公式或文字描述因子的计算方法
- 如果代码中有具体计算，用 LaTeX 格式表示

### 4. 策略逻辑
完整描述策略的交易规则，包括：
- **选股规则**：如何筛选股票池
- **买入条件**：什么情况下买入
- **卖出条件**：什么情况下卖出
- **仓位管理**：如何分配资金
- **调仓频率**：多久调仓一次

### 5. 设计理由 (COT)
详细解释策略为什么有效，包括：
- 该策略捕捉的是什么市场现象/规律？（如小盘效应、动量效应、均值回归等）
- 为什么这些因子能预测未来收益？背后的金融逻辑是什么？
- 该策略相比传统方法的优势在哪里？
- 在什么市场环境下表现更好/更差？

### 6. 策略类型
判断策略类型：
- `rule_based`: 规则型策略（基于技术指标、财务指标等规则）
- `model_based`: 模型型策略（使用机器学习、深度学习模型）

### 7. 标准化代码
将策略转换为标准格式的 `generate_signal` 函数：

**规则型策略模板：**
```python
import pandas as pd
import numpy as np

def generate_signal(df: pd.DataFrame) -> pd.Series:
    '''
    Args:
        df: DataFrame，包含列：open, high, low, close, volume
            以及可能需要的技术指标列
    Returns:
        pd.Series: 信号，1=做多, -1=做空, 0=观望
    '''
    signal = pd.Series(0, index=df.index)
    # 实现策略逻辑
    return signal
```

**模型型策略模板：**
```python
import pandas as pd
import numpy as np

def generate_signal(df: pd.DataFrame) -> pd.Series:
    '''
    Args:
        df: DataFrame，必须包含 'model_score' 列
    Returns:
        pd.Series: 信号，1=做多, -1=做空, 0=观望
    '''
    signal = pd.Series(0, index=df.index)
    score = df['model_score']
    # 基于模型分数生成信号
    return signal
```

## 代码转换要求
- **保留核心逻辑**：选股、买卖条件等核心逻辑必须保留
- **简化实现**：去掉聚宽平台特定的函数调用，用标准 pandas/numpy 实现
- **清晰注释**：用中文注释说明每个步骤
- **可执行性**：代码必须语法正确，逻辑完整
- 函数名必须是 `generate_signal`
- 输入必须是 `df: pd.DataFrame`
- 返回必须是 `pd.Series`，值为 1, -1, 0
- **禁止**使用未定义的变量、函数或外部模型对象
- **禁止**在代码中定义或调用神经网络/机器学习模型
- 规则型策略：直接用df的列计算信号
- 模型型策略：假设df中已有 `model_score` 列，只写信号生成逻辑

## 输出格式
请以 JSON 格式返回，严格遵循以下结构：
```json
{
  "title": "策略名称",
  "strategies": [
    {
      "name": "策略名称",
      "factor": "因子1, 因子2, 因子3（字符串类型，多个因子用逗号分隔）",
      "definition": "因子定义（LaTeX 格式）",
      "logic": "策略逻辑（包括选股、买入、卖出、仓位管理）",
      "reason": "设计理由（COT 分析）",
      "strategy_type": "rule_based 或 model_based",
      "code": "标准化后的 Python 代码"
    }
  ]
}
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
    joinquant_code: str = Field(description="原始聚宽平台代码")
    code_valid: bool = Field(default=True, description="代码语法是否有效")
    code_error: Optional[str] = Field(default=None, description="代码语法错误信息")


class ExtractedStrategies(BaseModel):
    """策略提取结果"""
    title: str = Field(description="策略标题")
    strategies: List[Strategy] = Field(description="提取的核心策略列表，如果没有则为空列表")


T = TypeVar('T', bound=BaseModel)


# ============ 核心函数 ============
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


def validate_and_fix_strategies(data: dict, original_code: str) -> dict:
    """
    验证并标记策略代码的有效性，添加原始聚宽代码

    Args:
        data: 包含strategies的字典
        original_code: 原始聚宽平台代码

    Returns:
        dict: 添加了code_valid、code_error和joinquant_code字段的数据
    """
    if "strategies" not in data:
        return data

    for strategy in data["strategies"]:
        # 添加原始聚宽代码
        strategy["joinquant_code"] = original_code

        # 验证标准化后的代码
        code = strategy.get("code", "")
        if code:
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


def build_messages(json_data: dict, prompt: str) -> List[dict]:
    """构建发送给API的消息"""
    user_message = f"""请分析以下策略：

## 标题
{json_data.get('title', 'N/A')}

## 代码
```python
{json_data.get('code', '')}
```

## 描述
{json_data.get('description', 'N/A')}
"""

    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": user_message}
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


def parse_response(content: str, schema_class: Type[T], original_code: str) -> T:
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

    # 验证策略代码语法并添加原始代码
    data = validate_and_fix_strategies(data, original_code)

    return schema_class.model_validate(data)


async def extract_json(
    json_path: str,
    prompt: str = None,
    response_format: Type[T] = ExtractedStrategies,
    model: str = None,
    max_retries: int = None,
    timeout: int = None
) -> tuple[T, dict]:
    """
    提取单个JSON的内容

    Args:
        json_path: JSON文件路径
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

    # 读取JSON文件
    with open(json_path, "r", encoding="utf-8") as f:
        json_data = json.load(f)

    original_code = json_data.get("code", "")
    messages = build_messages(json_data, prompt)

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
                        "response_format": {"type": "json_object"}
                    }
                )
                response.raise_for_status()

                result = response.json()

                # 提取费用信息
                if "usage" in result:
                    usage = result["usage"]
                    usage_info["cost"] = usage.get("cost", 0.0)
                    usage_info["prompt_tokens"] = usage.get("prompt_tokens", 0)
                    usage_info["completion_tokens"] = usage.get("completion_tokens", 0)

                # 检查API是否返回错误
                if "error" in result:
                    error_msg = result.get("error", {})
                    if isinstance(error_msg, dict):
                        error_msg = error_msg.get("message", str(error_msg))
                    raise ValueError(f"API返回错误: {error_msg}")

                # 健壮的响应解析
                if "choices" in result and result["choices"]:
                    content = result["choices"][0]["message"]["content"]
                elif "content" in result:
                    content = result["content"]
                elif "message" in result:
                    content = result["message"].get("content", str(result["message"]))
                else:
                    raise ValueError(f"无法解析响应: {list(result.keys())}")

                return parse_response(content, response_format, original_code), usage_info

            except httpx.HTTPStatusError as e:
                print(f"[尝试 {attempt + 1}/{max_retries}] HTTP错误: {e.response.status_code}")
                print(f"错误详情: {e.response.text}")
                if attempt == max_retries - 1:
                    raise
            except Exception as e:
                print(f"[尝试 {attempt + 1}/{max_retries}] 错误: {e}")
                if attempt == max_retries - 1:
                    raise

    raise RuntimeError("提取失败")


async def extract_jsons_batch(
    json_paths: List[str],
    prompt: str = None,
    response_format: Type[T] = ExtractedStrategies,
    model: str = None,
    concurrency: int = None,
    output_dir: str = None,
    progress_file: str = None
) -> tuple[List[dict], dict]:
    """
    批量提取多个JSON（支持断点续传）

    Args:
        json_paths: JSON文件路径列表
        prompt: 提取指令，默认使用Config.DEFAULT_PROMPT
        response_format: Pydantic模型类
        model: 使用的模型，默认使用Config.DEFAULT_MODEL
        concurrency: 并发数，默认使用Config.CONCURRENCY
        output_dir: 输出文件夹，默认使用Config.OUTPUT_DIR
        progress_file: 进度文件路径，默认使用Config.PROGRESS_FILE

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
    if output_dir is None:
        output_dir = Config.OUTPUT_DIR
    if progress_file is None:
        progress_file = Config.PROGRESS_FILE

    # 创建输出文件夹
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    progress_path = Path(progress_file)

    # ========== 断点续传：检查已成功处理的文件 ==========
    existing_results = {}
    pending_paths = []

    for json_path in json_paths:
        filename = Path(json_path).name
        output_file = output_path / filename

        # 检查输出文件是否存在且有效
        if output_file.exists():
            try:
                with open(output_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    # 验证是否是有效的策略提取结果（至少要有title和strategies字段）
                    if "title" in data and "strategies" in data:
                        # 构造existing_results格式以保持兼容性
                        existing_results[json_path] = {
                            "path": json_path,
                            "success": True,
                            "data": data,
                            "usage": {}  # 已处理的文件没有usage信息
                        }
                        continue  # 跳过这个文件
            except Exception as e:
                print(f"[WARN] 读取已有文件 {filename} 失败: {e}，将重新处理")

        # 需要处理的文件
        pending_paths.append(json_path)

    skipped_count = len(json_paths) - len(pending_paths)
    if skipped_count > 0:
        print(f"[SKIP] 跳过已成功处理: {skipped_count} 个")
    if not pending_paths:
        print("[OK] 所有JSON已处理完成，无需重新处理")
        # 不计算费用（因为这些文件是之前处理的）
        total_usage = {"total_cost": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0}
        return list(existing_results.values()), total_usage

    print(f"-> 待处理: {len(pending_paths)} 个")
    print("-" * 50)

    # ========== 处理JSON ==========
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

    async def save_progress():
        """保存当前进度到文件"""
        async with results_lock:
            try:
                with open(progress_path, "w", encoding="utf-8") as f:
                    json.dump({"processed": all_results}, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[WARN] 保存进度文件失败: {e}")

    async def save_individual_result(json_path: str, result_data: dict):
        """保存单个结果到独立文件"""
        try:
            filename = Path(json_path).name
            output_file = output_path / filename
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(result_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[WARN] 保存结果文件失败: {e}")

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
                result, usage_info = await extract_json(path, prompt, response_format, model)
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

                # 保存独立结果文件
                await save_individual_result(path, result.model_dump())

            except Exception as e:
                result_dict = {"path": path, "success": False, "error": str(e), "usage": {}}
                print(f"[{idx}/{total}] FAIL 失败: {filename} - {e}")

            # 保存结果（每处理完一个就保存，确保断点续传）
            async with results_lock:
                all_results[path] = result_dict
            await save_progress()

            return result_dict

    # 使用try-finally确保即使出错也能保存结果
    try:
        tasks = [process_one(p) for p in pending_paths]
        await asyncio.gather(*tasks, return_exceptions=True)
    except Exception as e:
        print(f"[ERROR] 批量处理出错: {e}")
    finally:
        # 确保最终结果被保存
        await save_progress()
        print(f"[OK] 进度已保存至: {progress_file}")

    return list(all_results.values()), total_usage


# ============ 主程序 ============
async def main():
    # 使用Config中的路径配置
    json_dir = Path(__file__).parent / Config.JSON_DIR
    json_files = list(json_dir.glob("*.json"))

    if not json_files:
        print("未找到JSON文件")
        return

    print(f"找到 {len(json_files)} 个JSON文件")
    print(f"并发数: {Config.CONCURRENCY}")
    print(f"请求延迟: {Config.REQUEST_DELAY}s")
    print(f"输出文件夹: {Config.OUTPUT_DIR}")
    print("-" * 50)

    # 批量提取所有JSON（使用Config中的参数）
    json_paths = [str(f) for f in json_files]

    try:
        results, total_usage = await extract_jsons_batch(json_paths=json_paths)
    except Exception as e:
        print(f"[ERROR] 批量处理异常: {e}")
        # 尝试从进度文件加载已保存的结果
        progress_path = Path(Config.PROGRESS_FILE)
        if progress_path.exists():
            with open(progress_path, "r", encoding="utf-8") as f:
                progress_data = json.load(f)
                results = list(progress_data.get("processed", {}).values())
            total_usage = {"total_cost": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0}
            for r in results:
                if "usage" in r:
                    total_usage["total_cost"] += r["usage"].get("cost", 0.0)
                    total_usage["total_prompt_tokens"] += r["usage"].get("prompt_tokens", 0)
                    total_usage["total_completion_tokens"] += r["usage"].get("completion_tokens", 0)
            print(f"[OK] 已从进度文件恢复 {len(results)} 条结果")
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
    print(f"结果已保存至文件夹: {Config.OUTPUT_DIR}")

    # 费用汇总
    print("\n" + "-" * 50)
    print("费用汇总 (OpenRouter)")
    print("-" * 50)
    print(f"总费用: ${total_usage['total_cost']:.6f}")
    print(f"输入Token: {total_usage['total_prompt_tokens']:,}")
    print(f"输出Token: {total_usage['total_completion_tokens']:,}")
    print(f"总Token: {total_usage['total_prompt_tokens'] + total_usage['total_completion_tokens']:,}")


if __name__ == "__main__":
    asyncio.run(main())
