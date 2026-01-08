"""
SFT Query Generator - 为量化策略生成多样化的用户提问

功能：
1. 读取预处理后的策略数据
2. 根据配置的风格画像，使用LLM反推用户可能的提问
3. 每个策略生成多组不同风格的query
4. 支持断点续传
"""
import os
import json
import asyncio
import hashlib
import random
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

import httpx
import yaml
from pydantic import BaseModel, Field
from json_repair import repair_json
from dotenv import load_dotenv

load_dotenv(verbose=True)


# ============ 数据模型 ============

class StyleProfile(BaseModel):
    """风格画像配置"""
    id: str
    intent: str
    risk_profile: str
    tone: str
    expertise: str
    language_form: str
    constraints: List[str] = []
    model: str
    temperature: float = 0.8
    num_queries: int = 2


class QueryItem(BaseModel):
    """生成的单条query"""
    text: str = Field(description="用户提问文本")
    intent: str = Field(default="", description="意图类型")


class LLMResponse(BaseModel):
    """LLM响应结构"""
    queries: List[QueryItem] = Field(default_factory=list)


class OutputRecord(BaseModel):
    """输出记录"""
    strategy_key: str
    strategy_name: str
    variant_id: str
    style_profile: Dict[str, Any]
    llm: Dict[str, Any]
    queries: List[Dict[str, str]]
    generated_at: str


# ============ 工具函数 ============

def make_strategy_key(strategy: dict) -> str:
    """生成策略的稳定哈希键"""
    base = strategy.get("strategy_name", "") + "|" + strategy.get("strategy_logic", "")[:500]
    factors = sorted([
        (f.get("factor_name", ""), f.get("factor_definition", "")[:200])
        for f in strategy.get("factors", [])
    ])
    base += "|" + "|".join([f"{a}:{b}" for a, b in factors])
    return hashlib.sha1(base.encode("utf-8")).hexdigest()[:16]


def safe_json_loads(content: str) -> dict:
    """安全解析JSON，失败时尝试修复"""
    content = content.strip()

    # 尝试提取JSON块
    if "```json" in content:
        start = content.find("```json") + 7
        end = content.find("```", start)
        if end > start:
            content = content[start:end].strip()
    elif "```" in content:
        start = content.find("```") + 3
        end = content.find("```", start)
        if end > start:
            content = content[start:end].strip()

    # 提取最外层的{}
    obj_start = content.find("{")
    obj_end = content.rfind("}") + 1
    if obj_start != -1 and obj_end > obj_start:
        content = content[obj_start:obj_end]

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        try:
            return json.loads(repair_json(content))
        except Exception as e:
            raise ValueError(f"JSON解析失败: {e}, content[:200]={content[:200]}")


def stable_sample_profiles(
    strategy_key: str,
    profiles: List[dict],
    k: int,
    seed: int
) -> List[dict]:
    """稳定随机采样k个风格画像（相同策略key总是返回相同结果）"""
    # 用策略key + 全局seed生成确定性随机
    combined_seed = int(hashlib.md5(f"{seed}|{strategy_key}".encode()).hexdigest()[:8], 16)
    rng = random.Random(combined_seed)

    if k >= len(profiles):
        return profiles.copy()

    return rng.sample(profiles, k)


# ============ Checkpoint管理 ============

class CheckpointStore:
    """断点续传管理"""

    def __init__(self, path: Path):
        self.path = path
        self.done: set = set()
        self.stats: dict = {"total": 0, "success": 0, "failed": 0}

    def load(self):
        if self.path.exists():
            try:
                data = json.load(open(self.path, "r", encoding="utf-8"))
                self.done = set(data.get("done", []))
                self.stats = data.get("stats", self.stats)
                print(f"[断点恢复] 已处理: {len(self.done)} 个策略")
            except Exception as e:
                print(f"[WARN] 加载断点失败: {e}")

    def is_done(self, key: str) -> bool:
        return key in self.done

    def mark_done(self, key: str, success: bool = True):
        self.done.add(key)
        self.stats["total"] += 1
        if success:
            self.stats["success"] += 1
        else:
            self.stats["failed"] += 1

    def save(self):
        try:
            data = {
                "done": sorted(self.done),
                "stats": self.stats,
                "updated_at": datetime.now().isoformat()
            }
            json.dump(data, open(self.path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[WARN] 保存断点失败: {e}")


# ============ OpenRouter客户端 ============

class OpenRouterClient:
    """OpenRouter API客户端"""

    def __init__(self, api_base: str, api_key: str, timeout: int = 120):
        self.api_base = api_base
        self.api_key = api_key
        self.timeout = timeout

    async def chat(
        self,
        messages: List[dict],
        model: str,
        temperature: float = 0.8,
        max_tokens: int = 2000
    ) -> dict:
        """发送聊天请求"""
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        async with httpx.AsyncClient(timeout=float(self.timeout)) as client:
            resp = await client.post(
                f"{self.api_base}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json=payload
            )
            resp.raise_for_status()
            return resp.json()


# ============ Prompt构建 ============

SYSTEM_PROMPT = """你是一个量化策略需求模拟器。你的任务是根据给定的策略信息，模拟真实用户可能会提出什么样的问题来得到这个策略。

重要规则：
1. 只生成用户提问，不要给出任何答案或解释
2. 问题要自然、像真实用户会说的话
3. 不要提到"策略信息"、"根据你提供的"等元信息
4. 不要在问题中透露策略的具体实现细节
5. 输出必须是有效的JSON格式"""

USER_PROMPT_TEMPLATE = """## 策略信息（仅供参考，不要在问题中透露）

策略名称: {strategy_name}
策略逻辑: {strategy_logic}
策略理由: {strategy_reason}

使用的因子:
{factors_info}

## 用户画像

- 风险偏好: {risk_profile}
- 口吻风格: {tone}
- 专业程度: {expertise}
- 需求类型: {intent}
- 表达方式: {language_form}
- 附加约束: {constraints}

## 任务

请模拟上述用户画像，生成恰好{num_queries}个提问（不多不少）。这些问题应该是用户在寻找类似策略时可能会问的。

## 输出格式（严格JSON，queries数组长度必须等于{num_queries}）

```json
{{
  "queries": [
{example_queries}
  ]
}}
```"""

# 风格描述映射
RISK_PROFILE_DESC = {
    "aggressive": "激进型，追求高收益，能承受较大波动",
    "conservative": "保守型，稳健为主，厌恶风险",
    "neutral": "平衡型，风险收益兼顾"
}

TONE_DESC = {
    "professional": "专业术语，量化从业者口吻",
    "colloquial": "口语化，日常表达，可能用词不精确"
}

EXPERTISE_DESC = {
    "beginner": "新手，可能概念模糊，描述不清晰",
    "intermediate": "有一定基础，知道基本概念",
    "advanced": "专业人士，熟悉量化细节"
}

INTENT_DESC = {
    "build_strategy": "想要一个策略/选股方法",
    "explain": "想了解策略原理/为什么有效",
    "modify": "想改进/优化现有思路",
    "debug": "想诊断问题/为什么失效",
    "implement": "想要具体实现/代码",
    "compare": "想比较/寻找替代方案"
}

LANGUAGE_FORM_DESC = {
    "short_single_question": "简短单句提问",
    "multi_question": "包含多个子问题的复杂提问",
    "vague_description": "模糊描述现象，不直接问"
}


def build_factors_info(factors: List[dict]) -> str:
    """构建因子信息字符串"""
    parts = []
    for i, f in enumerate(factors[:5], 1):  # 最多5个因子
        name = f.get("factor_name", "")
        definition = f.get("factor_definition", "")[:150]
        parts.append(f"  {i}. {name}: {definition}")

    if len(factors) > 5:
        parts.append(f"  ... (共{len(factors)}个因子)")

    return "\n".join(parts) if parts else "  (无)"


def build_messages(strategy: dict, profile: dict) -> List[dict]:
    """构建LLM消息"""
    factors_info = build_factors_info(strategy.get("factors", []))

    # 动态生成示例queries
    num_queries = int(profile.get("num_queries", 1))
    intent_label = INTENT_DESC.get(profile["intent"], profile["intent"])
    example_lines = []
    for i in range(num_queries):
        comma = "," if i < num_queries - 1 else ""
        example_lines.append(f'    {{"text": "问题{i+1}", "intent": "{intent_label}"}}{comma}')
    example_queries = "\n".join(example_lines)

    user_content = USER_PROMPT_TEMPLATE.format(
        strategy_name=strategy.get("strategy_name", ""),
        strategy_logic=str(strategy.get("strategy_logic", ""))[:500],
        strategy_reason=str(strategy.get("strategy_reason", ""))[:300],
        factors_info=factors_info,
        risk_profile=RISK_PROFILE_DESC.get(profile["risk_profile"], profile["risk_profile"]),
        tone=TONE_DESC.get(profile["tone"], profile["tone"]),
        expertise=EXPERTISE_DESC.get(profile["expertise"], profile["expertise"]),
        intent=intent_label,
        language_form=LANGUAGE_FORM_DESC.get(profile["language_form"], profile["language_form"]),
        constraints=", ".join(profile.get("constraints", [])),
        num_queries=num_queries,
        example_queries=example_queries
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content}
    ]


# ============ 核心生成逻辑 ============

async def generate_for_strategy(
    strategy: dict,
    profiles: List[dict],
    client: OpenRouterClient,
    cfg: dict,
    out_fp,
    checkpoint: CheckpointStore,
    semaphore: asyncio.Semaphore,
    idx: int,
    total: int
) -> bool:
    """为单个策略生成queries"""
    key = make_strategy_key(strategy)
    name = strategy.get("strategy_name", "")[:30]

    if checkpoint.is_done(key):
        return True

    # 采样风格画像
    picked_profiles = stable_sample_profiles(
        key, profiles,
        cfg["run"]["profiles_per_strategy"],
        cfg["run"]["seed"]
    )

    async with semaphore:
        print(f"[{idx}/{total}] 处理: {name}...")

        all_records = []
        success = True

        for profile in picked_profiles:
            for attempt in range(cfg["run"]["max_retries"]):
                try:
                    messages = build_messages(strategy, profile)

                    resp = await client.chat(
                        messages=messages,
                        model=profile["model"],
                        temperature=profile["temperature"]
                    )

                    content = resp["choices"][0]["message"]["content"]
                    data = safe_json_loads(content)
                    parsed = LLMResponse.model_validate(data)

                    # 强制截断/校验query数量
                    expected = int(profile.get("num_queries", 1))
                    if len(parsed.queries) < expected:
                        raise ValueError(f"query不足: {len(parsed.queries)} < {expected}")

                    if len(parsed.queries) > expected:
                        print(f"  [WARN] {name}: 截断 {len(parsed.queries)} -> {expected}")

                    queries = parsed.queries[:expected]

                    # 构建输出记录
                    record = OutputRecord(
                        strategy_key=key,
                        strategy_name=strategy.get("strategy_name", ""),
                        variant_id=f"{key}_{profile['id']}",
                        style_profile={
                            "id": profile["id"],
                            "intent": profile["intent"],
                            "risk_profile": profile["risk_profile"],
                            "tone": profile["tone"],
                            "expertise": profile["expertise"]
                        },
                        llm={
                            "model": profile["model"],
                            "temperature": profile["temperature"]
                        },
                        queries=[q.model_dump() for q in queries],
                        generated_at=datetime.now().isoformat()
                    )
                    all_records.append(record)
                    break

                except Exception as e:
                    if attempt == cfg["run"]["max_retries"] - 1:
                        print(f"  [FAIL] {name} | {profile['id']}: {e}")
                        success = False
                    else:
                        await asyncio.sleep(1)

            # 请求间隔
            await asyncio.sleep(cfg["run"]["request_delay_sec"])

        # 写入输出
        for record in all_records:
            out_fp.write(json.dumps(record.model_dump(), ensure_ascii=False) + "\n")
            out_fp.flush()

        checkpoint.mark_done(key, success)
        checkpoint.save()

        status = "OK" if success else "PARTIAL"
        print(f"[{idx}/{total}] {status}: {name} ({len(all_records)} variants)")

        return success


# ============ 主函数 ============

async def main():
    print("=" * 50)
    print("SFT Query Generator - Claude Haiku 4.5")
    print("=" * 50)

    # 加载配置
    config_path = Path(__file__).parent / "sft_query_gen_haiku.yaml"
    cfg = yaml.safe_load(open(config_path, "r", encoding="utf-8"))

    # 初始化客户端
    api_key = os.getenv(cfg["openrouter"]["api_key_env"])
    if not api_key:
        raise ValueError(f"未设置环境变量: {cfg['openrouter']['api_key_env']}")

    client = OpenRouterClient(
        api_base=cfg["openrouter"]["api_base"],
        api_key=api_key,
        timeout=cfg["run"]["timeout_sec"]
    )

    # 加载策略数据 (other目录在项目根目录下)
    input_path = Path(__file__).parent.parent / cfg["run"]["input_path"]
    print(f"读取: {input_path}")
    strategies = json.load(open(input_path, "r", encoding="utf-8"))
    print(f"共 {len(strategies)} 个策略")

    # 准备输出目录
    output_dir = Path(__file__).parent.parent / cfg["run"]["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / cfg["run"]["output_name"]
    checkpoint_path = output_dir / cfg["run"]["checkpoint_name"]

    # 加载断点
    checkpoint = CheckpointStore(checkpoint_path)
    checkpoint.load()

    # 限制数量
    limit = cfg["run"].get("limit")
    if limit:
        strategies = strategies[:limit]
        print(f"[限制] 只处理前 {limit} 个策略")

    # 风格画像
    profiles = cfg["style_profiles"]
    print(f"风格画像: {len(profiles)} 个")
    print(f"每策略采样: {cfg['run']['profiles_per_strategy']} 个")
    print("-" * 50)

    # 并发控制
    semaphore = asyncio.Semaphore(cfg["run"]["concurrency"])
    total = len(strategies)

    # 打开输出文件（追加模式）
    with open(output_path, "a", encoding="utf-8") as out_fp:
        tasks = []
        for idx, strategy in enumerate(strategies, 1):
            task = generate_for_strategy(
                strategy, profiles, client, cfg,
                out_fp, checkpoint, semaphore,
                idx, total
            )
            tasks.append(task)

        results = await asyncio.gather(*tasks, return_exceptions=True)

    # 统计
    print("\n" + "=" * 50)
    print("统计")
    print("=" * 50)
    print(f"总策略: {checkpoint.stats['total']}")
    print(f"成功: {checkpoint.stats['success']}")
    print(f"失败: {checkpoint.stats['failed']}")
    print(f"JSONL文件: {output_path}")

    # 导出Excel
    excel_name = cfg["run"].get("excel_name")
    if excel_name:
        excel_path = output_dir / excel_name
        export_to_excel(output_path, excel_path)
        print(f"Excel文件: {excel_path}")


def export_to_excel(jsonl_path: Path, excel_path: Path):
    """将JSONL转换为Excel格式"""
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, PatternFill
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

    wb = Workbook()
    ws = wb.active
    ws.title = "SFT Queries"

    # 表头
    headers = [
        "策略名称", "策略Key", "风格ID", "意图", "风险偏好",
        "口吻", "专业度", "Query文本", "模型", "生成时间"
    ]

    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")

    for col, header in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    # 读取JSONL并写入
    row_num = 2
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                record = json.loads(line.strip())
            except:
                continue

            strategy_name = record.get("strategy_name", "")
            strategy_key = record.get("strategy_key", "")
            style = record.get("style_profile", {})
            llm = record.get("llm", {})
            generated_at = record.get("generated_at", "")

            for query in record.get("queries", []):
                def clean(text):
                    if not text:
                        return ""
                    text = ILLEGAL_CHARACTERS_RE.sub('', str(text))
                    if text and text[0] in '=+-@':
                        text = "'" + text
                    return text

                ws.cell(row=row_num, column=1, value=clean(strategy_name))
                ws.cell(row=row_num, column=2, value=strategy_key)
                ws.cell(row=row_num, column=3, value=style.get("id", ""))
                ws.cell(row=row_num, column=4, value=style.get("intent", ""))
                ws.cell(row=row_num, column=5, value=style.get("risk_profile", ""))
                ws.cell(row=row_num, column=6, value=style.get("tone", ""))
                ws.cell(row=row_num, column=7, value=style.get("expertise", ""))
                ws.cell(row=row_num, column=8, value=clean(query.get("text", "")))
                ws.cell(row=row_num, column=9, value=llm.get("model", ""))
                ws.cell(row=row_num, column=10, value=generated_at[:19] if generated_at else "")

                # 设置换行
                for col in range(1, 11):
                    ws.cell(row=row_num, column=col).alignment = Alignment(wrap_text=True, vertical="top")

                row_num += 1

    # 调整列宽
    column_widths = [30, 18, 25, 15, 12, 12, 12, 60, 30, 20]
    for i, width in enumerate(column_widths, 1):
        ws.column_dimensions[chr(64 + i)].width = width

    wb.save(excel_path)
    print(f"[OK] Excel导出完成: {row_num - 2} 条query")


if __name__ == "__main__":
    asyncio.run(main())
