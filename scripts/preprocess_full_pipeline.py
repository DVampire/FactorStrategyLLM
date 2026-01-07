"""
完整预处理流程：从原始Excel到规范化JSON

流程：
1. 读取原始 factor_classified.xlsx
2. 合并分类列（是否多股策略、是否深度学习）
3. 轻量去重（完全重复行）
4. LLM因子拆分（一行多因子→多行）
5. 因子名规范化（空格、大小写等）
6. 拆分后精确去重
7. 输出 JSON 格式

输出文件：factor_normalized.json
后续步骤：运行 reason_completer.py 补充设计理由
"""
import httpx
import json
import asyncio
import pandas as pd
import re
from pathlib import Path
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv(verbose=True)


class Config:
    # OpenRouter API配置（与原 preprocess_factors.py 一致）
    OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
    OPENROUTER_MODEL = "google/gemini-3-flash-preview"  # 快速模型用于拆分

    # 输入输出文件
    INPUT_FILE = Path(__file__).parent.parent / "data/SFT/processed/factor_classified.xlsx"
    OUTPUT_JSON = Path(__file__).parent.parent / "data/SFT/processed/factor_normalized.json"
    CHECKPOINT_FILE = Path(__file__).parent.parent / "data/SFT/processed/preprocess_pipeline_checkpoint.json"

    # 并发配置
    CONCURRENCY = 10
    TIMEOUT = 60
    REQUEST_DELAY = 0.2


# LLM 因子拆分的 Prompt（与原代码一致）
# 注意：示例中的花括号需要转义为 {{ 和 }}，否则 str.format() 会报错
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
[
  {{"factor_name": "Hourly_Return", "factor_definition": "每小时收益率"}},
  {{"factor_name": "Session_Overlap_Indicator", "factor_definition": "交易时段重叠指示器"}},
  {{"factor_name": "Liquidity_Adjusted_Signal", "factor_definition": "流动性调整信号"}}
]

示例2（单因子）：
输入:
  因子名称: "OBV 指标 (OBV_s,l)"
  因子定义: "基于成交量的能量潮指标，计算累积成交量变化"
输出:
[
  {{"factor_name": "OBV 指标 (OBV_s,l)", "factor_definition": "基于成交量的能量潮指标，计算累积成交量变化"}}
]

现在请处理：
因子名称: {factor_name}
因子定义: {factor_definition}

请直接返回JSON数组格式。"""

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


def normalize_factor_name_text(name: str) -> str:
    """规范化因子名称（空格、大小写等）"""
    if not name:
        return ""
    # 去除首尾空格
    name = name.strip()
    # 全角转半角
    name = name.replace("，", ",").replace("；", ";").replace("：", ":")
    # 多个空格合并为一个
    name = re.sub(r'\s+', ' ', name)
    return name


def has_multi_factor_separator(factor_name: str) -> bool:
    """判断因子名是否包含多因子分隔符"""
    if not factor_name:
        return False

    # 常见分隔符
    separators = [',', ';', '；', '，', '\n', ' and ', ' & ', '、']

    # 检查是否有分隔符（排除括号内的）
    # 简单策略：如果有分隔符且长度较长，可能是多因子
    for sep in separators:
        if sep in factor_name:
            # 排除括号内的逗号
            # 简单检查：如果逗号在括号外，则认为是多因子
            if sep in [',', '，']:
                # 检查是否在括号内
                depth = 0
                for i, c in enumerate(factor_name):
                    if c in '([{':
                        depth += 1
                    elif c in ')]}':
                        depth -= 1
                    elif factor_name[i:i+len(sep)] == sep and depth == 0:
                        return True
            else:
                return True

    return False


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
            "max_tokens": 2000,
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

        # 检查HTTP错误
        if resp.status_code != 200:
            error_text = resp.text[:500]
            raise RuntimeError(f"API返回 {resp.status_code}: {error_text}")

        result = resp.json()

        # 检查API错误
        if "error" in result:
            raise RuntimeError(f"API错误: {result['error']}")

        # 解析结构化输出
        content = result["choices"][0]["message"]["content"]
        try:
            data = json.loads(content)
            return data.get("factors", [])
        except json.JSONDecodeError:
            return []


async def split_factor(factor_name: str, factor_definition: str) -> list:
    """使用LLM拆分多因子，返回[(因子名, 定义), ...]"""
    # 如果没有明显的分隔符，直接返回
    if not has_multi_factor_separator(factor_name):
        return [(normalize_factor_name_text(factor_name), factor_definition)]

    # 使用 replace 而不是 format，避免因子定义中的花括号导致 KeyError
    prompt = NORMALIZE_PROMPT.replace("{factor_name}", factor_name).replace(
        "{factor_definition}", factor_definition[:1500] if factor_definition else "无"
    )

    try:
        factors = await call_llm(prompt)
        if not factors:
            return [(normalize_factor_name_text(factor_name), factor_definition)]

        result = []
        for f in factors:
            # 检查 f 的类型
            if not isinstance(f, dict):
                raise TypeError(f"期望 dict，得到 {type(f).__name__}: {f}")

            fname = normalize_factor_name_text(f.get("factor_name", ""))
            fdef = f.get("factor_definition", "").strip()
            if fname:
                result.append((fname, fdef if fdef else factor_definition))

        return result if result else [(normalize_factor_name_text(factor_name), factor_definition)]
    except Exception as e:
        print(f"  LLM调用失败: {e}")
        return [(normalize_factor_name_text(factor_name), factor_definition)]


async def process_dataframe(df: pd.DataFrame) -> list:
    """处理DataFrame，返回拆分后的策略列表"""
    checkpoint_path = Config.CHECKPOINT_FILE
    checkpoint = {}

    if checkpoint_path.exists():
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            checkpoint = json.load(f)
        print(f"[断点恢复] 已处理: {len(checkpoint)} 条")

    sem = asyncio.Semaphore(Config.CONCURRENCY)
    lock = asyncio.Lock()

    async def save_checkpoint():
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

            factor_name = str(row.get("因子", "")) if pd.notna(row.get("因子")) else ""
            factor_def = str(row.get("因子或因子策略定义", "")) if pd.notna(row.get("因子或因子策略定义")) else ""

            # 拆分因子（带异常处理）
            try:
                split_factors = await split_factor(factor_name, factor_def)
            except Exception as e:
                import traceback
                print(f"  [ERROR] [{idx}] 拆分失败: {type(e).__name__}: {e}")
                traceback.print_exc()
                # 拆分失败时，保留原始因子
                split_factors = [(normalize_factor_name_text(factor_name), factor_def)]

            result = {
                "original_idx": idx,
                "strategy_name": str(row.get("策略名称", "")) if pd.notna(row.get("策略名称")) else "",
                "strategy_logic": str(row.get("策略逻辑", "")) if pd.notna(row.get("策略逻辑")) else "",
                "is_deep_learning": str(row.get("是否深度学习", "")) if pd.notna(row.get("是否深度学习")) else "",
                "is_multi_stock": str(row.get("是否多股策略", "")) if pd.notna(row.get("是否多股策略")) else "",
                "source": str(row.get("来源", "")) if pd.notna(row.get("来源")) else "",
                "original_factor_name": factor_name,
                "original_factor_definition": factor_def,
                "split_factors": [{"name": n, "definition": d} for n, d in split_factors],
                "split_count": len(split_factors)
            }

            async with lock:
                checkpoint[key] = result
            await save_checkpoint()

            if result["split_count"] > 1:
                print(f"  [{idx}] {factor_name[:40]}... -> {result['split_count']}个因子")

            return result

    total = len(df)
    print(f"处理 {total} 行, 并发 {Config.CONCURRENCY}")
    print("-" * 50)

    tasks = [process_one(i, row) for i, row in df.iterrows()]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # 统计异常
    exceptions = [r for r in results if isinstance(r, Exception)]
    if exceptions:
        print(f"\n[WARN] 有 {len(exceptions)} 个任务抛出异常:")
        for e in exceptions[:5]:
            print(f"  - {type(e).__name__}: {e}")
        if len(exceptions) > 5:
            print(f"  ... 还有 {len(exceptions) - 5} 个")

    # 过滤异常
    valid_results = [r for r in results if isinstance(r, dict)]
    print(f"\n有效结果: {len(valid_results)} / {total}")

    await save_checkpoint()
    return valid_results


def build_strategy_json(processed_rows: list) -> list:
    """将处理后的行数据构建为按策略分组的JSON"""
    # 按策略名分组
    strategy_map = {}

    for row in processed_rows:
        strategy_name = row["strategy_name"]
        if strategy_name not in strategy_map:
            strategy_map[strategy_name] = {
                "strategy_name": strategy_name,
                "strategy_logic": row["strategy_logic"],
                "is_deep_learning": row["is_deep_learning"],
                "is_multi_stock": row["is_multi_stock"],
                "source": row["source"],
                "factors": []
            }

        # 添加拆分后的因子
        for f in row["split_factors"]:
            factor_entry = {
                "factor_name": f["name"],
                "factor_definition": f["definition"],
                "reason": ""  # 留空，后续由 reason_completer.py 填充
            }
            strategy_map[strategy_name]["factors"].append(factor_entry)

    strategies = list(strategy_map.values())

    # 去重：同一策略下的重复因子
    for s in strategies:
        seen = set()
        unique_factors = []
        for f in s["factors"]:
            key = (f["factor_name"], f["factor_definition"])
            if key not in seen:
                seen.add(key)
                unique_factors.append(f)
        s["factors"] = unique_factors

    return strategies


async def main():
    print("=" * 60)
    print("完整预处理流程")
    print("=" * 60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Step 1: 读取原始文件
    print("[Step 1] 读取原始文件")
    print(f"  输入: {Config.INPUT_FILE}")
    df = pd.read_excel(Config.INPUT_FILE)
    print(f"  原始行数: {len(df)}")
    print(f"  列名: {list(df.columns)}")
    print()

    # Step 2: 检查分类列
    print("[Step 2] 检查分类列")
    if "是否深度学习" in df.columns:
        print(f"  是否深度学习分布: {df['是否深度学习'].value_counts(dropna=False).to_dict()}")
    if "是否多股策略" in df.columns:
        print(f"  是否多股策略分布: {df['是否多股策略'].value_counts(dropna=False).to_dict()}")
    print()

    # Step 3: 轻量去重（完全重复行）
    print("[Step 3] 轻量去重")
    cols = ["策略名称", "因子", "因子或因子策略定义"]
    cols = [c for c in cols if c in df.columns]
    before = len(df)
    df = df.drop_duplicates(subset=cols).reset_index(drop=True)
    print(f"  去重前: {before} 行")
    print(f"  去重后: {len(df)} 行")
    print(f"  删除: {before - len(df)} 行")
    print()

    # Step 4: 统计需要LLM处理的行
    print("[Step 4] 分析因子拆分需求")
    needs_split = df["因子"].apply(lambda x: has_multi_factor_separator(str(x)) if pd.notna(x) else False)
    print(f"  需要LLM拆分: {needs_split.sum()} 行")
    print(f"  无需拆分: {len(df) - needs_split.sum()} 行")
    print()

    # Step 5: LLM因子拆分
    print("[Step 5] LLM因子拆分")
    print("-" * 50)
    processed_rows = await process_dataframe(df)
    print("-" * 50)

    # 统计拆分结果
    total_split = sum(r["split_count"] for r in processed_rows)
    multi_split = sum(1 for r in processed_rows if r["split_count"] > 1)
    print(f"  处理完成: {len(processed_rows)} 行")
    print(f"  拆分后因子总数: {total_split}")
    print(f"  被拆分的行数: {multi_split}")
    print()

    # Step 6: 构建JSON并去重
    print("[Step 6] 构建JSON并去重")
    strategies = build_strategy_json(processed_rows)

    total_factors = sum(len(s["factors"]) for s in strategies)
    single_factor = sum(1 for s in strategies if len(s["factors"]) == 1)
    multi_factor = sum(1 for s in strategies if len(s["factors"]) > 1)

    print(f"  策略数量: {len(strategies)}")
    print(f"  因子总数: {total_factors}")
    print(f"  单因子策略: {single_factor}")
    print(f"  多因子策略: {multi_factor}")
    print()

    # Step 7: 保存JSON
    print("[Step 7] 保存JSON")
    with open(Config.OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(strategies, f, ensure_ascii=False, indent=2)
    print(f"  输出: {Config.OUTPUT_JSON}")
    print()

    # 清理断点
    if Config.CHECKPOINT_FILE.exists():
        Config.CHECKPOINT_FILE.unlink()
        print("[OK] 已清理断点文件")

    # 统计总结
    print()
    print("=" * 60)
    print("预处理完成")
    print("=" * 60)
    print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    print("下一步：运行 reason_completer.py 补充设计理由")
    print(f"  python scripts/reason_completer.py --input {Config.OUTPUT_JSON}")


if __name__ == "__main__":
    asyncio.run(main())
