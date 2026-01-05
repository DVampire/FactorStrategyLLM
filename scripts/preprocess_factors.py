"""
预处理因子数据：使用LLM将一行多因子拆分为标准格式
输出：每行一个因子
"""
import httpx
import json
import asyncio
import pandas as pd
from pathlib import Path
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv(verbose=True)


class Config:
    # OpenRouter API配置
    OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
    OPENROUTER_MODEL = "google/gemini-3-flash-preview"

    INPUT_FILE = Path(__file__).parent.parent / "data/SFT/processed/factor_classified.xlsx"  # 完整数据集
    OUTPUT_JSON = Path(__file__).parent.parent / "data/SFT/processed/factor_classified_normalized.json"  # 输出JSON
    CHECKPOINT_FILE = Path(__file__).parent.parent / "data/SFT/processed/preprocess_checkpoint.json"

    CONCURRENCY = 10  # 提高并发数
    TIMEOUT = 60
    REQUEST_DELAY = 0.2  # 降低请求间隔


NORMALIZE_PROMPT = """你是数据清洗专家。请分析以下因子信息，将多个因子拆分为独立的因子，每个因子包含名称和对应的定义。

规则：
1. 如果是单个因子，返回1个因子
2. 如果是多个因子（用逗号、分号、换行、"和"等分隔），拆分为多个
3. 保留每个因子的完整名称，不要截断
4. 括号内的逗号通常是因子名的一部分，不要拆分
5. 英文缩写中的逗号（如 "OBV_s,l"）是因子名的一部分，不要拆分
6. **重要**：从定义字段中提取每个因子对应的描述

示例1（多因子）：
输入:
  因子名称: "Hourly_Return, Session_Overlap_Indicator, Liquidity_Adjusted_Signal"
  因子定义: "因子1：Hourly_Return - 每小时收益率；因子2：Session_Overlap_Indicator - 交易时段重叠指示器；因子3：Liquidity_Adjusted_Signal - 流动性调整信号"
输出:
  Hourly_Return|||每小时收益率
  Session_Overlap_Indicator|||交易时段重叠指示器
  Liquidity_Adjusted_Signal|||流动性调整信号

示例2（单因子）：
输入:
  因子名称: "OBV 指标 (OBV_s,l)"
  因子定义: "基于成交量的能量潮指标，计算累积成交量变化"
输出:
  OBV 指标 (OBV_s,l)|||基于成交量的能量潮指标，计算累积成交量变化

现在请处理：
因子名称: {factor_name}
因子定义: {factor_definition}

输出格式：每行一个因子，格式为 "因子名|||因子定义"（用三个竖线分隔）"""

# 结构化输出的JSON Schema
NORMALIZE_SCHEMA = {
    "name": "factor_normalization",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "factors": {
                "type": "array",
                "description": "拆分后的因子列表",
                "items": {
                    "type": "object",
                    "properties": {
                        "factor_name": {
                            "type": "string",
                            "description": "因子名称"
                        },
                        "factor_definition": {
                            "type": "string",
                            "description": "因子定义"
                        }
                    },
                    "required": ["factor_name", "factor_definition"],
                    "additionalProperties": False
                }
            }
        },
        "required": ["factors"],
        "additionalProperties": False
    }
}


async def call_llm(prompt: str) -> list:
    """调用OpenRouter API（使用结构化输出），返回因子列表"""
    async with httpx.AsyncClient(timeout=Config.TIMEOUT) as client:
        headers = {
            "Authorization": f"Bearer {Config.OPENROUTER_API_KEY}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": Config.OPENROUTER_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 2000,  # 增加token限制，因为要返回定义
            "response_format": {
                "type": "json_schema",
                "json_schema": NORMALIZE_SCHEMA
            }
        }
        resp = await client.post(
            f"{Config.OPENROUTER_API_BASE}/chat/completions",
            headers=headers,
            json=payload
        )
        resp.raise_for_status()
        result = resp.json()

        # 解析结构化输出
        content = result["choices"][0]["message"]["content"]
        try:
            data = json.loads(content)
            return data.get("factors", [])
        except json.JSONDecodeError:
            # 如果JSON解析失败，返回空列表
            return []


async def normalize_factor_name(factor_name: str, factor_definition: str) -> list:
    """使用LLM规范化因子名称，返回[(因子名, 定义), ...]"""
    # 如果没有明显的分隔符，直接返回
    separators = [',', ';', '；', '\n', '和', 'and ']
    has_separator = any(sep in factor_name for sep in separators)

    if not has_separator and len(factor_name) < 60:
        return [(factor_name, factor_definition)]

    prompt = NORMALIZE_PROMPT.format(
        factor_name=factor_name,
        factor_definition=factor_definition[:1000] if factor_definition else "无"
    )

    try:
        factors = await call_llm(prompt)
        if not factors:
            return [(factor_name, factor_definition)]

        result = []
        for f in factors:
            fname = f.get("factor_name", "").strip()
            fdef = f.get("factor_definition", "").strip()
            if fname:
                result.append((fname, fdef if fdef else factor_definition))

        return result if result else [(factor_name, factor_definition)]
    except Exception as e:
        print(f"  LLM调用失败: {e}")
        return [(factor_name, factor_definition)]


async def process_batch(df: pd.DataFrame) -> pd.DataFrame:
    """批量处理DataFrame"""
    checkpoint_path = Config.CHECKPOINT_FILE
    checkpoint = {}

    if checkpoint_path.exists():
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            checkpoint = json.load(f)
        print(f"[OK] 断点: {len(checkpoint)} 条")

    sem = asyncio.Semaphore(Config.CONCURRENCY)
    lock = asyncio.Lock()

    async def save():
        async with lock:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(checkpoint, f, ensure_ascii=False, indent=2)

    async def process_one(idx: int, row: pd.Series):
        async with sem:
            key = str(idx)
            if key in checkpoint:
                return checkpoint[key]

            await asyncio.sleep(Config.REQUEST_DELAY)

            factor_name = str(row.get("因子", ""))
            factor_def = str(row.get("因子或因子策略定义", ""))

            # 返回 [(因子名, 定义), ...]
            normalized_factors = await normalize_factor_name(factor_name, factor_def)

            result = {
                "original_name": factor_name,
                "original_definition": factor_def,
                "factors": [{"name": n, "definition": d} for n, d in normalized_factors],
                "count": len(normalized_factors)
            }

            async with lock:
                checkpoint[key] = result
            await save()

            if result["count"] > 1:
                print(f"  [{idx}] {factor_name[:30]}... -> {result['count']}个因子")

            return result

    total = len(df)
    print(f"处理 {total} 行, 并发 {Config.CONCURRENCY}")
    print("-" * 50)

    tasks = [process_one(i, row) for i, row in df.iterrows()]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # 应用结果到DataFrame
    df["_normalized_result"] = [r if not isinstance(r, Exception) else None for r in results]

    await save()
    return df


def expand_multi_factor_rows(df: pd.DataFrame) -> pd.DataFrame:
    """将多因子行展开为多行，同时拆分定义"""
    expanded_rows = []

    for _, row in df.iterrows():
        result = row.get("_normalized_result")

        if not result or not isinstance(result, dict):
            # 没有规范化结果，保持原样
            new_row = row.to_dict()
            new_row.pop("_normalized_result", None)
            expanded_rows.append(new_row)
            continue

        factors = result.get("factors", [])
        if len(factors) <= 1:
            # 单因子，保持原样
            new_row = row.to_dict()
            if factors:
                new_row["因子"] = factors[0].get("name", row.get("因子", ""))
                new_row["因子或因子策略定义"] = factors[0].get("definition", row.get("因子或因子策略定义", ""))
            new_row.pop("_normalized_result", None)
            expanded_rows.append(new_row)
        else:
            # 多因子，展开为多行，每行有独立的定义
            for factor in factors:
                new_row = row.to_dict()
                new_row["因子"] = factor.get("name", "")
                new_row["因子或因子策略定义"] = factor.get("definition", "")
                new_row.pop("_normalized_result", None)
                expanded_rows.append(new_row)

    result_df = pd.DataFrame(expanded_rows)
    return result_df


async def main():
    print("=" * 50)
    print("因子名称预处理 - 规范化分隔符")
    print("=" * 50)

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

    # 统计需要处理的行
    separators = [',', ';', '；', '\n']
    needs_processing = df["因子"].apply(lambda x: any(sep in str(x) for sep in separators))
    print(f"需要LLM处理: {needs_processing.sum()} 行")
    print("-" * 50)

    # 使用LLM规范化
    df = await process_batch(df)

    # 展开多因子行
    print("\n展开多因子行...")
    df_expanded = expand_multi_factor_rows(df)
    print(f"展开后: {len(df_expanded)} 行")

    # 转换为JSON格式（按策略分组）
    print("\n转换为JSON格式...")
    strategies = []
    for strategy_name, group in df_expanded.groupby("策略名称", sort=False):
        first_row = group.iloc[0]

        strategy_data = {
            "strategy_name": strategy_name,
            "strategy_logic": str(first_row.get("策略逻辑", "")) if pd.notna(first_row.get("策略逻辑")) else "",
            "strategy_design_reason": str(first_row.get("策略设计理由", "")) if pd.notna(first_row.get("策略设计理由")) else "",
            "is_deep_learning": str(first_row.get("是否深度学习", "")) if pd.notna(first_row.get("是否深度学习")) else "",
            "is_multi_stock": str(first_row.get("是否多股策略", "")) if pd.notna(first_row.get("是否多股策略")) else "",
            "factors": []
        }

        for _, row in group.iterrows():
            factor = {
                "factor_name": str(row.get("因子", "")) if pd.notna(row.get("因子")) else "",
                "factor_definition": str(row.get("因子或因子策略定义", "")) if pd.notna(row.get("因子或因子策略定义")) else ""
            }
            strategy_data["factors"].append(factor)

        strategies.append(strategy_data)

    # 保存JSON
    with open(Config.OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(strategies, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] 已保存: {Config.OUTPUT_JSON}")

    # 统计
    print("\n" + "=" * 50)
    print("统计")
    print("=" * 50)
    single = sum(1 for s in strategies if len(s["factors"]) == 1)
    multi = sum(1 for s in strategies if len(s["factors"]) > 1)
    total_factors = sum(len(s["factors"]) for s in strategies)
    print(f"策略数量: {len(strategies)} (单因子: {single}, 多因子: {multi})")
    print(f"因子总数: {total_factors}")

    # 清理断点
    if Config.CHECKPOINT_FILE.exists():
        Config.CHECKPOINT_FILE.unlink()
        print("[OK] 已清理断点")


if __name__ == "__main__":
    asyncio.run(main())
