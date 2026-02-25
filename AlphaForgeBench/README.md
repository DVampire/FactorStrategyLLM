# AlphaForgeBench

AlphaForgeBench 是一个评测框架，用于评估大语言模型（LLM）生成量化交易策略代码的能力。基于 Pass@k 指标，支持多模型、多难度级别的自动化评测与回测。

## 目录结构

```
AlphaForgeBench/
├── benchmark.py              # 主评测入口（生成样本 → 提取代码 → 验证因子 → 回测 → 计算指标）
├── config.py                 # 评测配置定义
├── api_caller.py             # LLM API 调用
├── code_extractor.py         # 从 LLM 响应中提取策略代码
├── factor_validator.py       # 因子验证与缺失因子计算
├── backtest_runner.py        # 回测执行引擎
├── metrics.py                # Pass@k 指标计算
├── run_backtest.py           # 独立回测脚本（支持 watch 模式和并行）
├── run_backtest_priority.py  # 优先级回测脚本（快速获取各组合初始结果）
├── query_batch_generator.py  # 策略查询生成器
├── configs/
│   ├── benchmark_config.json # 评测配置
│   └── generation_config.json# 查询生成配置
├── prompts/
│   └── system_prompt.txt     # LLM 系统提示词
├── generated_queries/        # 生成的查询数据（运行时产生）
└── benchmark_results/        # 评测结果（运行时产生）
```

## 前置准备

### 1. 安装依赖

```bash
uv sync
```

### 2. 设置环境变量

```bash
export OPENROUTER_API_KEY="your-api-key"
```

### 3. 确认数据集

确保项目根目录下存在 `datasets/crypto/`，包含：
- `crypto_binance_price_1day/` — 价格数据（BTCUSDT.jsonl, ETHUSDT.jsonl 等）
- `crypto_binance_feature_1day/` — 特征数据
- `meta_info.json` — 因子元信息（基础因子）
- `meta_info_auto.json` — 因子自动计算元信息（回测时动态扩展的因子）

## 使用流程

所有命令均在项目根目录 `FactorStrategyLLM/` 下执行。

### Step 1: 配置

编辑 `AlphaForgeBench/configs/benchmark_config.json`：

```json
{
  "models": ["openrouter/gpt-5.2", "openrouter/claude-sonnet-4.5"],
  "num_samples": 5,
  "temperature": 0.0,
  "query_levels": ["L1_easy", "L1_medium", "L1_hard", ...],
  "query_file": "AlphaForgeBench/generated_queries/xxx/generated_queries.json",
  "results_dir": "AlphaForgeBench/benchmark_results",
  "system_prompt_path": "AlphaForgeBench/prompts/system_prompt.txt",
  "backtest": {
    "data_config": {"asset_name": "crypto", "source": "binance", "data_type": "price", "level": "1day"},
    "start_ts": "2021-01-01 00:00:00",
    "end_ts": "2026-01-01 00:00:00",
    "history_ts": 300,
    "symbols": ["BTCUSDT", "ETHUSDT", "AAPL", "GOOGL", "MSFT", "NVDA", "TSLA"],
    "data_path": "datasets/crypto"
  },
  "max_concurrent_requests": 16
}
```

关键字段说明：

| 字段 | 说明 |
|------|------|
| `models` | 待评测的 LLM 模型列表（OpenRouter 格式） |
| `num_samples` | Pass@k 中的 k，每个 query 生成的样本数 |
| `temperature` | LLM 采样温度 |
| `query_levels` | 评测的难度级别（L1/L2/L3 × easy/medium/hard） |
| `query_file` | 生成的查询文件路径 |
| `symbols` | 回测的交易标的 |
| `history_ts` | 历史数据窗口（天数） |

### Step 2: 生成查询（Query Generation）

根据 `generation_config.json` 中定义的难度级别和风格，使用 LLM 批量生成策略需求查询。

```bash
uv run python -m AlphaForgeBench.query_batch_generator
```

- 输入：`AlphaForgeBench/configs/generation_config.json`
- 输出：`AlphaForgeBench/generated_queries/{model}_{timestamp}/generated_queries.json`
- 支持断点续传，中断后重新运行会自动恢复

### Step 3: 运行评测（Benchmark）

一键运行完整评测流程：生成样本 → 提取代码 → 验证因子 → 回测 → 计算 Pass@k 指标。

```bash
# 使用配置文件运行（推荐）
uv run python -m AlphaForgeBench.benchmark --backtest

# 指定模型和采样数
uv run python -m AlphaForgeBench.benchmark \
  --models "openrouter/gpt-5.2,openrouter/claude-sonnet-4.5" \
  --samples 5 --backtest

# 从中断的评测恢复
uv run python -m AlphaForgeBench.benchmark --resume auto --backtest
```

常用参数：

| 参数 | 说明 |
|------|------|
| `--config` | 配置文件路径（默认 `AlphaForgeBench/configs/benchmark_config.json`） |
| `--models` | 逗号分隔的模型列表，覆盖配置文件 |
| `--samples` | 每个 query 的采样数（Pass@k 的 k） |
| `--temperature` | 采样温度 |
| `--backtest` | 启用回测和指标计算（默认跳过） |
| `--resume auto` | 自动查找兼容的已有评测并续跑 |
| `--retry-failed` | 重试之前 API 调用失败的样本 |
| `--no-cache` | 禁用回测缓存 |

### Step 4: 单独回测（可选）

如果已有生成的样本，可以跳过 Step 3 直接运行回测。提供两种模式：

**标准回测** — 支持 watch 模式、并行 worker、按 pass 过滤：

```bash
uv run python -m AlphaForgeBench.run_backtest \
  --samples-dir AlphaForgeBench/benchmark_results/bench_xxx/samples \
  --workers 4 \
  --allow-compute-factors
```

**优先级回测** — 优先为每个 model/level/difficulty 组合获取首个结果：

```bash
uv run python -m AlphaForgeBench.run_backtest_priority \
  --samples-dir AlphaForgeBench/benchmark_results/bench_xxx/samples
```

`run_backtest.py` 常用参数：

| 参数 | 说明 |
|------|------|
| `--samples-dir` | （必填）样本目录 |
| `--workers` | 并行 worker 数（默认 1） |
| `--pass-count` | 只处理 sample_id < N 的样本（如 `--pass-count 1` 跑 Pass@1） |
| `--watch` | 监听模式，持续处理新增样本 |
| `--allow-compute-factors` | 允许动态计算 meta_info 中不存在的因子 |
| `--symbol` | 只回测指定标的（如 `BTCUSDT`） |
| `--retry-errors` | 清除缓存中的运行时错误并重试 |

### Step 5: 结果说明

评测结果存放在 `AlphaForgeBench/benchmark_results/bench_{timestamp}/`，目录结构如下：

```
bench_{timestamp}/
├── benchmark_config.json   # 本次评测使用的配置快照
├── system_prompt.txt       # 本次评测使用的系统提示词
├── samples/                # LLM 生成的代码样本（JSON 文件）
├── extracted_codes.json    # 从样本中提取的策略代码
├── backtest_results.json   # 各标的的回测结果
├── results.json            # 最终 Pass@k 指标汇总
├── invalid_factors.json    # 无效因子报告
└── cache/
    └── backtest_cache.json # 回测缓存（避免重复计算）
```

`results.json` 包含按 model × level × difficulty 维度聚合的 Pass@k 指标，以及 Sharpe、最大回撤、年化收益等回测指标。
