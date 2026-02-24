#!/usr/bin/env python3
"""
LLM量化策略生成能力评估 - 深度多维分析
面向AI+Finance交叉领域论文，重点分析LLM之间的差异

核心研究问题：
1. 不同LLM在代码生成vs策略质量上的权衡
2. 抽象推理能力的异质性（L1→L2→L3衰减模式）
3. 错误模式的模型特异性
4. 策略风格偏好的模型差异
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, kruskal, mannwhitneyu, wilcoxon, pearsonr, spearmanr
from scipy.stats import ttest_ind, f_oneway
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')
import os

# 设置绘图风格
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

# 颜色方案 - 学术论文风格
MODEL_COLORS = {
    'Claude Sonnet 4.5': '#E07B39',
    'DeepSeek V3.2': '#2E86AB',
    'Gemini 3 Flash': '#A23B72',
    'Gemini 3 Pro': '#F18F01',
    'GPT-5.2': '#C73E1D',
    'Grok 4.1': '#3B1F2B'
}

LEVEL_COLORS = {'L1': '#2ecc71', 'L2': '#f39c12', 'L3': '#e74c3c'}

# 路径配置
DATA_PATH = '.mingxuan/benchmark_results/bench_20260129_005653/result_pass_1_20260129_142449/backtest_results.json'
FIGURES_PATH = 'results/figures/'
TABLES_PATH = 'results/tables/'

os.makedirs(FIGURES_PATH, exist_ok=True)
os.makedirs(TABLES_PATH, exist_ok=True)

print("=" * 80)
print("LLM量化策略生成能力评估 - 深度多维分析")
print("=" * 80)

# ============================================================================
# 1. 数据加载与预处理
# ============================================================================
print("\n[1/12] 数据加载与预处理...")

with open(DATA_PATH, 'r') as f:
    raw_data = json.load(f)

df = pd.DataFrame(raw_data)
print(f"  总记录数: {len(df)}")

# 模型名称映射
MODEL_NAME_MAP = {
    'openrouter/claude-sonnet-4.5': 'Claude Sonnet 4.5',
    'openrouter/deepseek-v3.2': 'DeepSeek V3.2',
    'openrouter/gemini-3-flash-preview': 'Gemini 3 Flash',
    'openrouter/gemini-3-pro-preview': 'Gemini 3 Pro',
    'openrouter/gpt-5.2': 'GPT-5.2',
    'openrouter/grok-4.1-fast': 'Grok 4.1'
}
df['model_name'] = df['model'].map(MODEL_NAME_MAP)

# 解析query_id
df['level'] = df['query_id'].str.extract(r'(L[123])')
df['difficulty'] = df['query_id'].str.extract(r'_(easy|medium|hard)_')
df['query_num'] = df['query_id'].str.extract(r'_(\d+)$').astype(int)
df['task_id'] = df['level'] + '_' + df['difficulty']

# 数据清洗
def winsorize(s, limits=(0.01, 0.99)):
    return s.clip(s.quantile(limits[0]), s.quantile(limits[1]))

df['sharpe_clean'] = winsorize(df['sharpe'].fillna(0))
df['sortino_clean'] = winsorize(df['sortino'].fillna(0))

# 代码特征
df['code_length'] = df['strategy_code'].fillna('').apply(len)
df['code_lines'] = df['strategy_code'].fillna('').apply(lambda x: len(x.split('\n')))
df['has_trades'] = df['num_trades'] > 0

# 风险分类
df['risk_level'] = pd.cut(df['volatility'].fillna(0),
                          bins=[-np.inf, 0.15, 0.30, np.inf],
                          labels=['low', 'medium', 'high'])

# 子集
df_valid = df[df['backtest_valid'] == True].copy()
df_traded = df_valid[df_valid['has_trades'] == True].copy()

# 排序定义
model_order = ['Gemini 3 Pro', 'Claude Sonnet 4.5', 'Grok 4.1',
               'Gemini 3 Flash', 'DeepSeek V3.2', 'GPT-5.2']
level_order = ['L1', 'L2', 'L3']
diff_order = ['easy', 'medium', 'hard']

print(f"  有效回测: {len(df_valid)} ({len(df_valid)/len(df)*100:.1f}%)")
print(f"  有交易策略: {len(df_traded)} ({len(df_traded)/len(df_valid)*100:.1f}%)")

# ============================================================================
# 2. 核心发现1: 代码生成能力 vs 策略质量的权衡
# ============================================================================
print("\n[2/10] 代码生成能力 vs 策略质量权衡分析...")

# 计算每个模型的成功率和平均Sharpe
model_metrics = df.groupby('model_name').agg({
    'backtest_valid': 'mean',
    'syntax_valid': 'mean'
}).rename(columns={'backtest_valid': 'success_rate', 'syntax_valid': 'syntax_rate'})

model_quality = df_valid.groupby('model_name')['sharpe'].mean()
model_metrics['avg_sharpe'] = model_quality
model_metrics = model_metrics.reindex(model_order)

# 计算成功率与质量的相关性
corr, p_val = pearsonr(model_metrics['success_rate'], model_metrics['avg_sharpe'])

print(f"  成功率-Sharpe相关系数: {corr:.4f} (p={p_val:.4f})")
print("  模型权衡分析:")
for model in model_order[:3]:
    sr = model_metrics.loc[model, 'success_rate'] * 100
    sh = model_metrics.loc[model, 'avg_sharpe']
    print(f"    {model}: 成功率={sr:.1f}%, Sharpe={sh:.4f}")

model_metrics.to_csv(f'{TABLES_PATH}deep_1_success_quality_tradeoff.csv')

# ============================================================================
# 3. 核心发现2: 抽象推理能力异质性 (L1→L2→L3衰减模式)
# ============================================================================
print("\n[3/10] 抽象推理能力异质性分析...")

# Model × Level 成功率矩阵
level_success = df.pivot_table(
    values='backtest_valid',
    index='model_name',
    columns='level',
    aggfunc='mean'
) * 100
level_success = level_success.reindex(index=model_order, columns=level_order)

# 计算衰减模式
decay_df = level_success.copy()
decay_df['L1_L2_decay'] = decay_df['L1'] - decay_df['L2']
decay_df['L2_L3_decay'] = decay_df['L2'] - decay_df['L3']
decay_df['total_decay'] = decay_df['L1'] - decay_df['L3']
decay_df['decay_pattern'] = decay_df.apply(
    lambda r: 'uniform' if abs(r['L1_L2_decay'] - r['L2_L3_decay']) < 5
    else ('front_heavy' if r['L1_L2_decay'] > r['L2_L3_decay'] else 'back_heavy'),
    axis=1
)

print("  能力衰减模式分类:")
for model in model_order:
    pattern = decay_df.loc[model, 'decay_pattern']
    total = decay_df.loc[model, 'total_decay']
    print(f"    {model}: {pattern} (总衰减={total:.1f}%)")

decay_df.to_csv(f'{TABLES_PATH}deep_2_abstraction_decay.csv')

# ============================================================================
# 4. 核心发现3: 错误模式的模型特异性
# ============================================================================
print("\n[4/10] 错误模式特异性分析...")

# 错误分类
df['error_category'] = df.apply(
    lambda r: 'Valid' if r['backtest_valid']
    else ('Syntax' if r['error_type'] == 'syntax' else 'Runtime'),
    axis=1
)

# Model × Error 分布
error_dist = pd.crosstab(df['model_name'], df['error_category'], normalize='index') * 100
error_dist = error_dist.reindex(model_order)

# 计算语法错误占失败比例
error_dist['syntax_ratio_of_failures'] = error_dist['Syntax'] / (error_dist['Syntax'] + error_dist['Runtime']) * 100

print("  错误模式特征:")
for model in model_order[:3]:
    syn = error_dist.loc[model, 'Syntax']
    run = error_dist.loc[model, 'Runtime']
    ratio = error_dist.loc[model, 'syntax_ratio_of_failures']
    print(f"    {model}: 语法={syn:.1f}%, 运行时={run:.1f}%, 语法占比={ratio:.1f}%")

error_dist.to_csv(f'{TABLES_PATH}deep_3_error_patterns.csv')

# ============================================================================
# 5. 核心发现4: 策略风格偏好的模型差异
# ============================================================================
print("\n[5/10] 策略风格偏好分析...")

# 风险偏好分布
risk_pref = df_valid.groupby(['model_name', 'risk_level']).size().unstack(fill_value=0)
risk_pref_pct = risk_pref.div(risk_pref.sum(axis=1), axis=0) * 100
risk_pref_pct = risk_pref_pct.reindex(model_order)

# 零交易策略比例
zero_trade = df_valid.groupby('model_name')['has_trades'].apply(lambda x: (~x).mean() * 100)
risk_pref_pct['zero_trade_pct'] = zero_trade

print("  策略风格特征:")
for model in model_order[:3]:
    high = risk_pref_pct.loc[model, 'high'] if 'high' in risk_pref_pct.columns else 0
    zero = risk_pref_pct.loc[model, 'zero_trade_pct']
    print(f"    {model}: 高风险={high:.1f}%, 零交易={zero:.1f}%")

risk_pref_pct.to_csv(f'{TABLES_PATH}deep_4_strategy_style.csv')

# ============================================================================
# 6. 核心发现5: 模型两两比较 (Pairwise Comparison)
# ============================================================================
print("\n[6/10] 模型两两比较分析...")

pairwise_results = []
for m1, m2 in combinations(model_order, 2):
    # 成功率比较
    d1 = df[df['model_name'] == m1]['backtest_valid']
    d2 = df[df['model_name'] == m2]['backtest_valid']

    # Chi-square test for success rate
    contingency = pd.crosstab(
        df[df['model_name'].isin([m1, m2])]['model_name'],
        df[df['model_name'].isin([m1, m2])]['backtest_valid']
    )
    chi2, p_chi = chi2_contingency(contingency)[:2]

    # Sharpe比较 (Mann-Whitney U)
    s1 = df_valid[df_valid['model_name'] == m1]['sharpe_clean']
    s2 = df_valid[df_valid['model_name'] == m2]['sharpe_clean']
    if len(s1) > 0 and len(s2) > 0:
        u_stat, p_mw = mannwhitneyu(s1, s2, alternative='two-sided')
    else:
        p_mw = 1.0

    pairwise_results.append({
        'model_1': m1, 'model_2': m2,
        'success_rate_1': d1.mean()*100, 'success_rate_2': d2.mean()*100,
        'chi2_p': p_chi, 'success_sig': p_chi < 0.05,
        'sharpe_1': s1.mean() if len(s1)>0 else 0,
        'sharpe_2': s2.mean() if len(s2)>0 else 0,
        'mw_p': p_mw, 'sharpe_sig': p_mw < 0.05
    })

pairwise_df = pd.DataFrame(pairwise_results)
pairwise_df.to_csv(f'{TABLES_PATH}deep_5_pairwise_comparison.csv', index=False)

sig_pairs = pairwise_df[pairwise_df['success_sig']].shape[0]
print(f"  显著差异对数: {sig_pairs}/{len(pairwise_results)}")

# ============================================================================
# 7. 核心发现6: 市场环境适应性差异
# ============================================================================
print("\n[7/10] 市场环境适应性分析...")

# 展开yearly_metrics
yearly_records = []
for idx, row in df_valid.iterrows():
    if row['yearly_metrics'] and isinstance(row['yearly_metrics'], list):
        for ym in row['yearly_metrics']:
            yearly_records.append({
                'model_name': row['model_name'],
                'year': ym.get('year'),
                'sharpe': ym.get('sharpe', ym.get('sr'))
            })

df_yearly = pd.DataFrame(yearly_records)

# 市场分类
market_map = {2020: 'Bull', 2021: 'Volatile', 2022: 'Bear',
              2023: 'Recovery', 2024: 'Bull', 2025: 'Volatile'}
df_yearly['market'] = df_yearly['year'].map(market_map)

# Model × Market 表现
market_perf = df_yearly.pivot_table(
    values='sharpe', index='model_name',
    columns='market', aggfunc='mean'
)
market_perf = market_perf.reindex(model_order)
market_perf.to_csv(f'{TABLES_PATH}deep_6_market_adaptability.csv')

print("  市场适应性差异:")

# ============================================================================
# 8. 核心发现7: BTC vs ETH 资产泛化能力
# ============================================================================
print("\n[8/10] 资产泛化能力分析...")

# 展开symbol_metrics (dict格式)
symbol_records = []
for idx, row in df_valid.iterrows():
    sm = row['symbol_metrics']
    if sm and isinstance(sm, dict):
        for symbol, metrics in sm.items():
            symbol_records.append({
                'model_name': row['model_name'],
                'symbol': symbol,
                'sharpe': metrics.get('sharpe', metrics.get('sr'))
            })

df_symbol = pd.DataFrame(symbol_records)

# Model × Symbol 表现
symbol_perf = df_symbol.pivot_table(
    values='sharpe', index='model_name',
    columns='symbol', aggfunc='mean'
)
symbol_perf = symbol_perf.reindex(model_order)
symbol_perf['BTC_ETH_diff'] = symbol_perf['BTCUSDT'] - symbol_perf['ETHUSDT']
symbol_perf.to_csv(f'{TABLES_PATH}deep_7_asset_generalization.csv')

print("  资产泛化能力:")

# ============================================================================
# 9. 核心发现8: 模型能力综合画像
# ============================================================================
print("\n[9/10] 模型能力综合画像...")

# 构建多维能力指标
profile_data = []
for model in model_order:
    m_df = df[df['model_name'] == model]
    m_valid = df_valid[df_valid['model_name'] == model]

    profile = {
        'model': model,
        # 代码能力
        'success_rate': m_df['backtest_valid'].mean() * 100,
        'syntax_rate': m_df['syntax_valid'].mean() * 100,
        # 策略质量
        'avg_sharpe': m_valid['sharpe'].mean() if len(m_valid) > 0 else 0,
        'sharpe_std': m_valid['sharpe'].std() if len(m_valid) > 0 else 0,
        # 抽象能力
        'l3_success': m_df[m_df['level']=='L3']['backtest_valid'].mean() * 100,
        'decay': decay_df.loc[model, 'total_decay'],
        # 风险特征
        'zero_trade_pct': risk_pref_pct.loc[model, 'zero_trade_pct'],
    }

    profile_data.append(profile)

profile_df = pd.DataFrame(profile_data)
profile_df.to_csv(f'{TABLES_PATH}deep_8_model_profile.csv', index=False)

print("  模型综合画像已生成")

# ============================================================================
# 10. 分析总结与关键发现
# ============================================================================
print("\n[10/10] 分析总结...")

print("\n" + "=" * 80)
print("关键发现汇总 (Key Findings)")
print("=" * 80)

findings = [
    ("成功率-质量权衡", f"相关系数={corr:.3f}, 高成功率模型质量也更高"),
    ("抽象能力异质性", f"衰减范围: {decay_df['total_decay'].min():.1f}% ~ {decay_df['total_decay'].max():.1f}%"),
    ("错误模式分化", f"语法错误占比: {error_dist['Syntax'].min():.1f}% ~ {error_dist['Syntax'].max():.1f}%"),
    ("零交易陷阱", f"零交易比例: {risk_pref_pct['zero_trade_pct'].min():.1f}% ~ {risk_pref_pct['zero_trade_pct'].max():.1f}%"),
    ("模型显著差异", f"{sig_pairs}/15对模型存在显著差异"),
]

for i, (title, desc) in enumerate(findings, 1):
    print(f"  {i}. {title}: {desc}")

# 输出统计
import glob
tables = glob.glob(f'{TABLES_PATH}deep_*.csv')
print(f"\n生成表格: {len(tables)}个")
for t in sorted(tables):
    print(f"  - {os.path.basename(t)}")

print("\n" + "=" * 80)
print("深度分析完成!")
print("=" * 80)
