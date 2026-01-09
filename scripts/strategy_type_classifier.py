"""
策略类型分类器 - 将二分类升级为三分类

输入：factor_normalized_with_reason.json (is_multi_stock: 是/否)
输出：factor_normalized_with_strategy_type.json (strategy_type: single/multi_trading/portfolio)

流程：
1. is_multi_stock=否 → strategy_type="single" (直接标记)
2. is_multi_stock=是 → LLM判断 multi_trading vs portfolio
"""
import httpx
import json
import asyncio
import os
from pathlib import Path
from typing import List, Optional, Literal
from pydantic import BaseModel, Field, confloat
from json_repair import repair_json
from datetime import datetime

from dotenv import load_dotenv
load_dotenv(verbose=True)


# ============ 配置 ============
class Config:
    # API配置 - OpenRouter
    OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

    # 使用与原分类脚本相同的模型
    DEFAULT_MODEL = "google/gemini-3-pro-preview"

    # 处理参数
    CONCURRENCY = 10
    MAX_RETRIES = 3
    TIMEOUT = 60
    REQUEST_DELAY = 0.5

    # 输入输出路径
    INPUT_FILE = Path(__file__).parent.parent / "data/SFT/processed/factor_normalized_with_reason.json"
    OUTPUT_FILE = Path(__file__).parent.parent / "data/SFT/processed/factor_normalized_with_strategy_type.json"
    CHECKPOINT_FILE = Path(__file__).parent.parent / "data/SFT/processed/strategy_type_checkpoint.json"
    AUDIT_FILE = Path(__file__).parent.parent / "data/SFT/processed/strategy_type_audit.jsonl"


# ============ 数据结构定义 ============
class StrategyTypeResult(BaseModel):
    """LLM分类结果 - 使用严格类型约束"""
    label: Literal["multi_trading", "portfolio"] = Field(description="策略类型，只能二选一")
    confidence: confloat(ge=0, le=1) = Field(description="置信度 0-1")
    evidence: List[str] = Field(description="判断依据，从原文提取的关键短语(1-5条)")


# ============ Prompt模板 ============
CLASSIFY_PROMPT = """你只需要做二分类：从 ["multi_trading", "portfolio"] 选择一个。

## 判定依据（按优先级）

1. **判为 portfolio**：只要策略需要以下任一特征：
   - 跨资产的权重向量/资金分配/归一化 (如 sum(weights)=1)
   - 组合优化/协方差矩阵/均值方差/风险平价/最大夏普
   - Top-N选股后等权分配/按分数归一化分配
   - 再平衡(rebalance)/净暴露/杠杆约束/行业风格预算

2. **判为 multi_trading**：如果策略是：
   - 每只股票独立产生买卖信号 (signal: 买/卖/持有)
   - 独立开平仓规则、逐标的止损止盈
   - 单票仓位上限（如"单票最大5%"）
   - 不要求全局权重归一化

**注意**：出现"仓位/权重"但语义是单票 position sizing，仍属于 multi_trading。

## 策略信息

策略名称: {strategy_name}
策略逻辑: {strategy_logic}
策略理由: {strategy_reason}
因子列表: {factors}

## 输出要求

输出必须是严格JSON（不要代码块、不要额外文字）：
{{"label": "multi_trading或portfolio", "confidence": 0.0-1.0, "evidence": ["关键短语1", "关键短语2"]}}
"""


# ============ 核心函数 ============
def build_response_format() -> dict:
    """构建结构化输出的JSON Schema"""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "strategy_type_result",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "label": {
                        "type": "string",
                        "enum": ["multi_trading", "portfolio"],
                        "description": "策略类型"
                    },
                    "confidence": {
                        "type": "number",
                        "description": "置信度 0-1"
                    },
                    "evidence": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "判断依据"
                    }
                },
                "required": ["label", "confidence", "evidence"],
                "additionalProperties": False
            }
        }
    }


def parse_response(content: str) -> StrategyTypeResult:
    """解析API响应"""
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        try:
            repaired = repair_json(content)
            data = json.loads(repaired)
        except Exception as e:
            raise ValueError(f"JSON解析失败: {e}\n原始内容: {content[:500]}")

    return StrategyTypeResult.model_validate(data)


# ============ 规则优先判断 ============
# 高精度关键词，命中即判定为 portfolio（节省LLM调用）
PORTFOLIO_KEYWORDS = [
    "risk parity", "风险平价",
    "mean-variance", "均值方差", "mean variance",
    "covariance", "协方差",
    "max sharpe", "最大夏普", "sharpe ratio optimization",
    "sum(weights)=1", "权重归一化", "weights sum to 1",
    "rebalance", "再平衡", "定期调仓",
    "equal weight", "等权配置", "等权分配",
    "portfolio optimization", "组合优化",
    "allocate weights", "分配权重",
    "long-short portfolio", "多空组合",
]

def rule_based_classify(strategy: dict) -> Optional[tuple[str, float, List[str]]]:
    """
    规则优先判断：高精度关键词命中直接返回结果
    返回: (label, confidence, evidence) 或 None（需要LLM）
    """
    text = " ".join([
        str(strategy.get("strategy_name", "")),
        str(strategy.get("strategy_logic", "")),
        str(strategy.get("strategy_reason", ""))
    ]).lower()

    matched_keywords = []
    for kw in PORTFOLIO_KEYWORDS:
        if kw.lower() in text:
            matched_keywords.append(kw)

    # 命中2个以上关键词，高置信度判定为 portfolio
    if len(matched_keywords) >= 2:
        return ("portfolio", 0.95, matched_keywords[:5])
    # 命中1个关键词，中等置信度
    elif len(matched_keywords) == 1:
        return ("portfolio", 0.85, matched_keywords)

    return None  # 需要LLM判断


async def classify_strategy(
    strategy: dict,
    model: str = None,
    max_retries: int = None,
    timeout: int = None
) -> tuple[StrategyTypeResult, dict]:
    """
    对单个策略进行分类
    """
    if model is None:
        model = Config.DEFAULT_MODEL
    if max_retries is None:
        max_retries = Config.MAX_RETRIES
    if timeout is None:
        timeout = Config.TIMEOUT

    # 构建因子列表字符串
    factors_str = ""
    if "factors" in strategy and strategy["factors"]:
        factors_list = [f.get("factor_name", "") for f in strategy["factors"][:5]]
        factors_str = ", ".join(factors_list)
        if len(strategy["factors"]) > 5:
            factors_str += f" ... (共{len(strategy['factors'])}个)"

    prompt = CLASSIFY_PROMPT.format(
        strategy_name=strategy.get("strategy_name", "")[:200],
        strategy_logic=strategy.get("strategy_logic", "")[:800],
        strategy_reason=strategy.get("strategy_reason", "")[:500],
        factors=factors_str
    )

    messages = [{"role": "user", "content": prompt}]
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
                        "response_format": build_response_format()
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

                return parse_response(content), usage_info

            except httpx.HTTPStatusError as e:
                print(f"[尝试 {attempt + 1}/{max_retries}] HTTP错误: {e.response.status_code}")
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(2 ** attempt)  # 指数退避
            except Exception as e:
                print(f"[尝试 {attempt + 1}/{max_retries}] 错误: {e}")
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(2 ** attempt)

    raise RuntimeError("分类失败")


async def classify_batch(
    strategies: List[dict],
    concurrency: int = None
) -> tuple[List[dict], dict]:
    """
    批量分类（支持断点续传）
    """
    if concurrency is None:
        concurrency = Config.CONCURRENCY

    checkpoint_path = Config.CHECKPOINT_FILE
    audit_path = Config.AUDIT_FILE

    # 加载断点
    checkpoint = {}
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                checkpoint = json.load(f)
            print(f"[OK] 加载断点，已处理: {len(checkpoint)} 条")
        except Exception as e:
            print(f"[WARN] 加载断点失败: {e}")

    # 统计
    total = len(strategies)
    need_llm = sum(1 for s in strategies if s.get("is_multi_stock") == "是")
    skip_single = total - need_llm

    print(f"总策略数: {total}")
    print(f"  - 单股策略 (直接标记 single): {skip_single}")
    print(f"  - 多股策略 (需要LLM分类): {need_llm}")
    print("-" * 50)

    semaphore = asyncio.Semaphore(concurrency)
    completed = [0]
    llm_completed = [0]
    rule_completed = [0]
    results_lock = asyncio.Lock()

    # 费用统计
    total_usage = {"total_cost": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0}

    # 分类统计
    type_counts = {"single": 0, "multi_trading": 0, "portfolio": 0}

    async def save_checkpoint():
        async with results_lock:
            try:
                with open(checkpoint_path, "w", encoding="utf-8") as f:
                    json.dump(checkpoint, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[WARN] 保存断点失败: {e}")

    async def save_audit(strategy_name: str, result: dict):
        """保存审计记录"""
        async with results_lock:
            try:
                with open(audit_path, "a", encoding="utf-8") as f:
                    audit_record = {
                        "timestamp": datetime.now().isoformat(),
                        "strategy_name": strategy_name,
                        **result
                    }
                    f.write(json.dumps(audit_record, ensure_ascii=False) + "\n")
            except Exception as e:
                print(f"[WARN] 保存审计失败: {e}")

    async def process_one(idx: int, strategy: dict) -> dict:
        async with semaphore:
            completed[0] += 1
            progress = completed[0]

            strategy_name = strategy.get("strategy_name", "")[:40]
            is_multi = strategy.get("is_multi_stock", "否")

            # 检查是否已处理
            key = strategy.get("strategy_name", str(idx))

            # 单股策略直接标记
            if is_multi != "是":
                result = strategy.copy()
                result["strategy_type"] = "single"
                result["strategy_type_confidence"] = 1.0
                result["strategy_type_evidence"] = ["is_multi_stock=否"]
                result["strategy_type_source"] = "direct"
                async with results_lock:
                    type_counts["single"] += 1
                return result

            # 多股策略：检查断点
            if key in checkpoint:
                cached = checkpoint[key]
                result = strategy.copy()
                result["strategy_type"] = cached["label"]
                result["strategy_type_confidence"] = cached["confidence"]
                result["strategy_type_evidence"] = cached["evidence"]
                result["strategy_type_source"] = cached.get("source", "checkpoint")
                async with results_lock:
                    type_counts[cached["label"]] += 1
                return result

            # 规则优先判断（节省LLM调用）
            rule_result = rule_based_classify(strategy)
            if rule_result:
                label, confidence, evidence = rule_result
                result_dict = {
                    "success": True,
                    "label": label,
                    "confidence": confidence,
                    "evidence": evidence,
                    "source": "rule",
                    "usage": {}
                }
                async with results_lock:
                    type_counts[label] += 1
                    checkpoint[key] = result_dict
                await save_checkpoint()

                result = strategy.copy()
                result["strategy_type"] = label
                result["strategy_type_confidence"] = confidence
                result["strategy_type_evidence"] = evidence
                result["strategy_type_source"] = "rule"

                rule_completed[0] += 1
                return result

            # 需要LLM分类
            llm_completed[0] += 1
            llm_progress = llm_completed[0]
            print(f"[{llm_progress}/{need_llm}] 分类: {strategy_name}...")

            if llm_progress > 1 and Config.REQUEST_DELAY > 0:
                await asyncio.sleep(Config.REQUEST_DELAY)

            try:
                classification, usage_info = await classify_strategy(strategy)

                result_dict = {
                    "success": True,
                    "label": classification.label,
                    "confidence": classification.confidence,
                    "evidence": classification.evidence,
                    "source": "llm",
                    "usage": usage_info
                }

                async with results_lock:
                    total_usage["total_cost"] += usage_info.get("cost", 0.0)
                    total_usage["total_prompt_tokens"] += usage_info.get("prompt_tokens", 0)
                    total_usage["total_completion_tokens"] += usage_info.get("completion_tokens", 0)
                    type_counts[classification.label] += 1

                print(f"[LLM {llm_progress}] OK: {strategy_name} -> {classification.label} ({classification.confidence:.2f})")

            except Exception as e:
                result_dict = {
                    "success": False,
                    "label": "multi_trading",  # 默认fallback
                    "confidence": 0.0,
                    "evidence": [f"ERROR: {str(e)}"],
                    "source": "llm_error",
                    "usage": {}
                }
                async with results_lock:
                    type_counts["multi_trading"] += 1
                print(f"[LLM {llm_progress}] FAIL: {strategy_name} - {e}")

            # 保存断点和审计
            async with results_lock:
                checkpoint[key] = result_dict
            await save_checkpoint()
            await save_audit(key, result_dict)

            # 构建结果
            result = strategy.copy()
            result["strategy_type"] = result_dict["label"]
            result["strategy_type_confidence"] = result_dict["confidence"]
            result["strategy_type_evidence"] = result_dict["evidence"]
            result["strategy_type_source"] = result_dict["source"]

            return result

    print(f"开始处理，并发数: {concurrency}")
    print("-" * 50)

    try:
        tasks = [process_one(idx, s) for idx, s in enumerate(strategies)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        await save_checkpoint()

    # 过滤异常
    valid_results = []
    for i, r in enumerate(results):
        if isinstance(r, Exception):
            print(f"[ERROR] 策略 {i} 处理异常: {r}")
            # 保留原策略，标记为 multi_trading
            fallback = strategies[i].copy()
            fallback["strategy_type"] = "multi_trading"
            fallback["strategy_type_confidence"] = 0.0
            fallback["strategy_type_evidence"] = [f"EXCEPTION: {str(r)}"]
            valid_results.append(fallback)
        else:
            valid_results.append(r)

    print("\n" + "=" * 50)
    print("分类结果统计")
    print("=" * 50)
    print(f"single (单股策略): {type_counts['single']}")
    print(f"multi_trading (多股交易型): {type_counts['multi_trading']}")
    print(f"portfolio (组合配置型): {type_counts['portfolio']}")
    print("-" * 50)
    print(f"规则判断: {rule_completed[0]} 条")
    print(f"LLM判断: {llm_completed[0]} 条")
    print("-" * 50)
    print(f"总费用: ${total_usage['total_cost']:.6f}")
    print(f"输入Token: {total_usage['total_prompt_tokens']:,}")
    print(f"输出Token: {total_usage['total_completion_tokens']:,}")

    return valid_results, total_usage


# ============ 主函数 ============
async def main():
    print("=" * 60)
    print("策略类型分类器")
    print("二分类 -> 三分类 (single / multi_trading / portfolio)")
    print("=" * 60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"模型: {Config.DEFAULT_MODEL}")
    print()

    # 检查API Key
    if not Config.OPENROUTER_API_KEY:
        print("[ERROR] 未设置 OPENROUTER_API_KEY 环境变量")
        return

    # 读取输入文件
    print(f"[Step 1] 读取输入文件")
    print(f"  路径: {Config.INPUT_FILE}")

    if not Config.INPUT_FILE.exists():
        print(f"[ERROR] 输入文件不存在: {Config.INPUT_FILE}")
        return

    with open(Config.INPUT_FILE, "r", encoding="utf-8") as f:
        strategies = json.load(f)

    print(f"  策略数量: {len(strategies)}")
    print()

    # 统计原始分布
    print("[Step 2] 原始分布")
    multi_count = sum(1 for s in strategies if s.get("is_multi_stock") == "是")
    single_count = len(strategies) - multi_count
    print(f"  is_multi_stock=是: {multi_count}")
    print(f"  is_multi_stock=否: {single_count}")
    print()

    # 批量分类
    print("[Step 3] 开始分类")
    results, usage = await classify_batch(strategies)
    print()

    # 保存结果
    print("[Step 4] 保存结果")
    Config.OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(Config.OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"  输出: {Config.OUTPUT_FILE}")
    print()

    # 清理断点
    if Config.CHECKPOINT_FILE.exists():
        Config.CHECKPOINT_FILE.unlink()
        print("[OK] 已清理断点文件")

    print()
    print("=" * 60)
    print("分类完成")
    print("=" * 60)
    print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"输出文件: {Config.OUTPUT_FILE}")
    print(f"审计文件: {Config.AUDIT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())
