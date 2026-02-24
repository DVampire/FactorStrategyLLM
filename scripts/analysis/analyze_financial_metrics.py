#!/usr/bin/env python3
"""
LLM量化策略生成能力评估 - 金融指标深度分析
按Level和Difficulty分析各模型生成策略的金融指标差异
"""
import json
import pandas as pd
import numpy as np
import os

# 路径配置
DATA_PATH = '.mingxuan/benchmark_results/bench_20260129_005653/result_pass_1_20260129_142449/backtest_results.json'
TABLES_PATH = 'results/tables/'

os.makedirs(TABLES_PATH, exist_ok=True)

print("=" * 70)
print("LLM量化策略生成能力评估 - 金融指标深度分析")
print("=" * 70)

# 加载数据
with open(DATA_PATH, 'r') as f:
    data = json.load(f)

df = pd.DataFrame(data)

MODEL_MAP = {
    'openrouter/claude-sonnet-4.5': 'Claude',
    'openrouter/deepseek-v3.2': 'DeepSeek',
    'openrouter/gemini-3-flash-preview': 'Gemini Flash',
    'openrouter/gemini-3-pro-preview': 'Gemini Pro',
    'openrouter/gpt-5.2': 'GPT-5.2',
    'openrouter/grok-4.1-fast': 'Grok'
}
df['model_name'] = df['model'].map(MODEL_MAP)
df['level'] = df['query_id'].str.extract(r'(L[123])')
df['difficulty'] = df['query_id'].str.extract(r'_(easy|medium|hard)_')

df_valid = df[df['backtest_valid'] == True].copy()

# 清洗异常值
df_valid['sortino_clean'] = df_valid['sortino'].clip(-10, 10)
df_valid['calmar_clean'] = df_valid['calmar'].clip(-10, 10)

model_order = ['Gemini Pro', 'Claude', 'Grok', 'Gemini Flash', 'DeepSeek', 'GPT-5.2']

def analyze_subset(subset, title):
    """分析子集的金融指标"""
    if len(subset) == 0:
        return None

    stats = subset.groupby('model_name').agg({
        'sharpe': ['mean', 'std', 'count'],
        'sortino_clean': 'mean',
        'max_drawdown': 'mean',
        'volatility': 'mean',
        'win_rate': 'mean',
        'num_trades': 'mean',
        'total_return': 'mean'
    }).round(4)

    stats.columns = ['Sharpe_mean', 'Sharpe_std', 'Count', 'Sortino',
                     'MaxDD', 'Vol', 'WinRate', 'Trades', 'Return']
    stats = stats.reindex([m for m in model_order if m in stats.index])
    return stats

# 存储所有结果
all_results = {}

# ============================================================================
# L2 Level 分析
# ============================================================================
print("\n" + "=" * 70)
print("L2 Level (Grey-box) - 各难度金融指标分析")
print("=" * 70)

for diff in ['easy', 'medium', 'hard']:
    subset = df_valid[(df_valid['level'] == 'L2') & (df_valid['difficulty'] == diff)]
    stats = analyze_subset(subset, f'L2_{diff}')
    if stats is not None:
        all_results[f'L2_{diff}'] = stats
        print(f"\n--- L2 {diff.upper()} (n={len(subset)}) ---")
        print(stats[['Sharpe_mean', 'Sharpe_std', 'MaxDD', 'Vol', 'WinRate', 'Trades']].to_string())

# L2 汇总
l2_all = df_valid[df_valid['level'] == 'L2']
l2_summary = analyze_subset(l2_all, 'L2_ALL')
all_results['L2_summary'] = l2_summary
print(f"\n--- L2 汇总 (n={len(l2_all)}) ---")
print(l2_summary[['Sharpe_mean', 'Sharpe_std', 'MaxDD', 'Vol', 'WinRate', 'Trades']].to_string())

# ============================================================================
# L3 Level 分析
# ============================================================================
print("\n" + "=" * 70)
print("L3 Level (Black-box) - 各难度金融指标分析")
print("=" * 70)

for diff in ['easy', 'medium', 'hard']:
    subset = df_valid[(df_valid['level'] == 'L3') & (df_valid['difficulty'] == diff)]
    stats = analyze_subset(subset, f'L3_{diff}')
    if stats is not None:
        all_results[f'L3_{diff}'] = stats
        print(f"\n--- L3 {diff.upper()} (n={len(subset)}) ---")
        print(stats[['Sharpe_mean', 'Sharpe_std', 'MaxDD', 'Vol', 'WinRate', 'Trades']].to_string())

# L3 汇总
l3_all = df_valid[df_valid['level'] == 'L3']
l3_summary = analyze_subset(l3_all, 'L3_ALL')
all_results['L3_summary'] = l3_summary
print(f"\n--- L3 汇总 (n={len(l3_all)}) ---")
print(l3_summary[['Sharpe_mean', 'Sharpe_std', 'MaxDD', 'Vol', 'WinRate', 'Trades']].to_string())

# ============================================================================
# 关键发现分析
# ============================================================================
print("\n" + "=" * 70)
print("关键发现分析")
print("=" * 70)

# 1. L2 vs L3 Sharpe对比
print("\n[1] L2 vs L3 平均Sharpe对比:")
for model in model_order:
    if model in l2_summary.index and model in l3_summary.index:
        l2_sh = l2_summary.loc[model, 'Sharpe_mean']
        l3_sh = l3_summary.loc[model, 'Sharpe_mean']
        diff = l3_sh - l2_sh
        print(f"  {model:12s}: L2={l2_sh:+.4f}, L3={l3_sh:+.4f}, 差异={diff:+.4f}")

# 2. 难度对Sharpe的影响
print("\n[2] 难度对Sharpe的影响 (L2):")
for diff in ['easy', 'medium', 'hard']:
    key = f'L2_{diff}'
    if key in all_results:
        avg_sharpe = all_results[key]['Sharpe_mean'].mean()
        print(f"  {diff:8s}: 平均Sharpe={avg_sharpe:+.4f}")

print("\n[3] 难度对Sharpe的影响 (L3):")
for diff in ['easy', 'medium', 'hard']:
    key = f'L3_{diff}'
    if key in all_results:
        avg_sharpe = all_results[key]['Sharpe_mean'].mean()
        print(f"  {diff:8s}: 平均Sharpe={avg_sharpe:+.4f}")

# 4. 风险特征对比
print("\n[4] 风险特征对比 (MaxDD):")
print("  L2汇总:")
for model in model_order:
    if model in l2_summary.index:
        mdd = l2_summary.loc[model, 'MaxDD']
        print(f"    {model:12s}: {mdd:.4f}")

# ============================================================================
# 导出CSV
# ============================================================================
print("\n" + "=" * 70)
print("导出CSV文件")
print("=" * 70)

for key, stats in all_results.items():
    filename = f'{TABLES_PATH}metrics_{key}.csv'
    stats.to_csv(filename)
    print(f"  ✓ {filename}")

print("\n分析完成!")
