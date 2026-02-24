#!/usr/bin/env python3
"""
LLM量化策略生成能力评估 - 可视化图表生成
生成18张论文级别的高质量图表
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings('ignore')
import os

# 设置绘图风格
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

# 颜色方案
MODEL_COLORS = {
    'Gemini 3 Pro': '#F18F01',
    'Claude Sonnet 4.5': '#E07B39',
    'Grok 4.1': '#3B1F2B',
    'Gemini 3 Flash': '#A23B72',
    'DeepSeek V3.2': '#2E86AB',
    'GPT-5.2': '#C73E1D'
}

LEVEL_COLORS = {'L1': '#2ecc71', 'L2': '#f39c12', 'L3': '#e74c3c'}

# 路径
DATA_PATH = '.mingxuan/benchmark_results/bench_20260129_005653/result_pass_1_20260129_142449/backtest_results.json'
FIGURES_PATH = 'results/figures/'
TABLES_PATH = 'results/tables/'

os.makedirs(FIGURES_PATH, exist_ok=True)

print("=" * 60)
print("生成可视化图表")
print("=" * 60)

# 加载数据
with open(DATA_PATH, 'r') as f:
    raw_data = json.load(f)

df = pd.DataFrame(raw_data)

# 模型名称映射
MODEL_MAP = {
    'openrouter/claude-sonnet-4.5': 'Claude Sonnet 4.5',
    'openrouter/deepseek-v3.2': 'DeepSeek V3.2',
    'openrouter/gemini-3-flash-preview': 'Gemini 3 Flash',
    'openrouter/gemini-3-pro-preview': 'Gemini 3 Pro',
    'openrouter/gpt-5.2': 'GPT-5.2',
    'openrouter/grok-4.1-fast': 'Grok 4.1'
}
df['model_name'] = df['model'].map(MODEL_MAP)
df['level'] = df['query_id'].str.extract(r'(L[123])')
df['difficulty'] = df['query_id'].str.extract(r'_(easy|medium|hard)_')

df_valid = df[df['backtest_valid'] == True].copy()

model_order = ['Gemini 3 Pro', 'Claude Sonnet 4.5', 'Grok 4.1',
               'Gemini 3 Flash', 'DeepSeek V3.2', 'GPT-5.2']
level_order = ['L1', 'L2', 'L3']

# ============================================================================
# Figure 1: 模型成功率对比柱状图
# ============================================================================
print("\n[1/10] 模型成功率柱状图...")

fig, ax = plt.subplots(figsize=(10, 6))
success_rates = df.groupby('model_name')['backtest_valid'].mean() * 100
success_rates = success_rates.reindex(model_order)

colors = [MODEL_COLORS[m] for m in model_order]
bars = ax.bar(range(len(model_order)), success_rates.values, color=colors)
ax.set_xticks(range(len(model_order)))
ax.set_xticklabels([m.replace(' ', '\n') for m in model_order], fontsize=9)
ax.set_ylabel('Success Rate (%)')
ax.set_title('Model Success Rate Comparison')
ax.set_ylim(0, 100)

for bar, val in zip(bars, success_rates.values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 1, f'{val:.1f}%',
            ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(f'{FIGURES_PATH}fig1_model_success_rates.png')
plt.close()
print("  ✓ fig1_model_success_rates.png")

# ============================================================================
# Figure 2: Model × Level 热力图
# ============================================================================
print("\n[2/10] Model × Level 热力图...")

fig, ax = plt.subplots(figsize=(8, 6))
heatmap_data = df.pivot_table(
    values='backtest_valid', index='model_name',
    columns='level', aggfunc='mean'
) * 100
heatmap_data = heatmap_data.reindex(index=model_order, columns=level_order)

sns.heatmap(heatmap_data, annot=True, fmt='.1f', cmap='RdYlGn',
            vmin=40, vmax=100, ax=ax, cbar_kws={'label': 'Success Rate (%)'})
ax.set_title('Success Rate: Model × Abstraction Level')
ax.set_xlabel('Abstraction Level')
ax.set_ylabel('Model')

plt.tight_layout()
plt.savefig(f'{FIGURES_PATH}fig2_model_level_heatmap.png')
plt.close()
print("  ✓ fig2_model_level_heatmap.png")

# ============================================================================
# Figure 3: 能力衰减曲线图
# ============================================================================
print("\n[3/10] 能力衰减曲线图...")

fig, ax = plt.subplots(figsize=(10, 6))
for model in model_order:
    rates = []
    for level in level_order:
        rate = df[(df['model_name']==model) & (df['level']==level)]['backtest_valid'].mean() * 100
        rates.append(rate)
    ax.plot(level_order, rates, 'o-', label=model, color=MODEL_COLORS[model], linewidth=2, markersize=8)

ax.set_xlabel('Abstraction Level')
ax.set_ylabel('Success Rate (%)')
ax.set_title('Capability Decay: L1 → L2 → L3')
ax.legend(loc='lower left', fontsize=9)
ax.set_ylim(40, 100)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIGURES_PATH}fig3_capability_decay.png')
plt.close()
print("  ✓ fig3_capability_decay.png")

# ============================================================================
# Figure 4: 错误类型分布
# ============================================================================
print("\n[4/9] 错误类型分布...")

df['error_cat'] = df.apply(
    lambda r: 'Valid' if r['backtest_valid']
    else ('Syntax' if r['error_type'] == 'syntax' else 'Runtime'), axis=1
)

fig, ax = plt.subplots(figsize=(10, 6))
error_data = pd.crosstab(df['model_name'], df['error_cat'], normalize='index') * 100
error_data = error_data.reindex(model_order)[['Valid', 'Runtime', 'Syntax']]

error_data.plot(kind='bar', stacked=True, ax=ax,
                color=['#2ecc71', '#f39c12', '#e74c3c'])
ax.set_ylabel('Percentage (%)')
ax.set_title('Error Type Distribution by Model')
ax.set_xticklabels([m.replace(' ', '\n') for m in model_order], rotation=0, fontsize=9)
ax.legend(title='Status')

plt.tight_layout()
plt.savefig(f'{FIGURES_PATH}fig4_error_distribution.png')
plt.close()
print("  ✓ fig4_error_distribution.png")

# ============================================================================
# Figure 5: Sharpe分布箱线图
# ============================================================================
print("\n[5/9] Sharpe分布箱线图...")

fig, ax = plt.subplots(figsize=(10, 6))
plot_data = [df_valid[df_valid['model_name']==m]['sharpe'].values for m in model_order]

bp = ax.boxplot(plot_data, patch_artist=True)
for patch, model in zip(bp['boxes'], model_order):
    patch.set_facecolor(MODEL_COLORS[model])
    patch.set_alpha(0.7)

ax.set_xticklabels([m.replace(' ', '\n') for m in model_order], fontsize=9)
ax.set_ylabel('Sharpe Ratio')
ax.set_title('Strategy Quality Distribution by Model')
ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(f'{FIGURES_PATH}fig5_sharpe_boxplot.png')
plt.close()
print("  ✓ fig5_sharpe_boxplot.png")

# ============================================================================
# Figure 6: Level-Sharpe 箱线图
# ============================================================================
print("\n[6/9] Level-Sharpe 箱线图...")

fig, ax = plt.subplots(figsize=(8, 6))
plot_data = [df_valid[df_valid['level']==l]['sharpe'].values for l in level_order]

bp = ax.boxplot(plot_data, patch_artist=True)
for patch, level in zip(bp['boxes'], level_order):
    patch.set_facecolor(LEVEL_COLORS[level])
    patch.set_alpha(0.7)

ax.set_xticklabels(level_order)
ax.set_ylabel('Sharpe Ratio')
ax.set_title('Strategy Quality by Abstraction Level')
ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(f'{FIGURES_PATH}fig6_level_sharpe.png')
plt.close()
print("  ✓ fig6_level_sharpe.png")

# ============================================================================
# Figure 7: 成功率-Sharpe散点图
# ============================================================================
print("\n[7/9] 成功率-Sharpe散点图...")

fig, ax = plt.subplots(figsize=(8, 6))
for model in model_order:
    sr = df[df['model_name']==model]['backtest_valid'].mean() * 100
    sh = df_valid[df_valid['model_name']==model]['sharpe'].mean()
    ax.scatter(sr, sh, s=150, c=MODEL_COLORS[model], label=model, edgecolors='black')

ax.set_xlabel('Success Rate (%)')
ax.set_ylabel('Average Sharpe Ratio')
ax.set_title('Success Rate vs Strategy Quality Trade-off')
ax.legend(loc='lower right', fontsize=8)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIGURES_PATH}fig7_success_sharpe_scatter.png')
plt.close()
print("  ✓ fig7_success_sharpe_scatter.png")

# ============================================================================
# Figure 8: 零交易策略占比
# ============================================================================
print("\n[8/9] 零交易策略占比...")

fig, ax = plt.subplots(figsize=(10, 6))
zero_trade = df_valid.groupby('model_name')['num_trades'].apply(lambda x: (x==0).mean() * 100)
zero_trade = zero_trade.reindex(model_order)

colors = [MODEL_COLORS[m] for m in model_order]
bars = ax.bar(range(len(model_order)), zero_trade.values, color=colors)
ax.set_xticks(range(len(model_order)))
ax.set_xticklabels([m.replace(' ', '\n') for m in model_order], fontsize=9)
ax.set_ylabel('Zero-Trade Strategy (%)')
ax.set_title('Zero-Trade Strategy Ratio by Model')

for bar, val in zip(bars, zero_trade.values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 1, f'{val:.1f}%',
            ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(f'{FIGURES_PATH}fig8_zero_trade.png')
plt.close()
print("  ✓ fig8_zero_trade.png")

# ============================================================================
# Figure 9: 模型能力雷达图
# ============================================================================
print("\n[9/9] 模型能力雷达图...")

# 准备数据
metrics = ['Success Rate', 'Avg Sharpe', 'L3 Success', 'Low Zero-Trade']

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
angles += angles[:1]

for model in model_order[:4]:  # 只画前4个模型
    m_df = df[df['model_name'] == model]
    m_valid = df_valid[df_valid['model_name'] == model]

    values = [
        m_df['backtest_valid'].mean() * 100 / 100,  # 归一化
        (m_valid['sharpe'].mean() + 0.5) / 1.0,  # 归一化
        m_df[m_df['level']=='L3']['backtest_valid'].mean() * 100 / 100,
        1 - (m_valid['num_trades']==0).mean(),  # 反转
    ]

    values = [max(0, min(1, v)) for v in values]  # 限制在0-1
    values += values[:1]

    ax.plot(angles, values, 'o-', linewidth=2, label=model, color=MODEL_COLORS[model])
    ax.fill(angles, values, alpha=0.1, color=MODEL_COLORS[model])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(metrics, fontsize=9)
ax.set_ylim(0, 1)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=8)
ax.set_title('Model Capability Radar Chart', y=1.08)

plt.tight_layout()
plt.savefig(f'{FIGURES_PATH}fig9_radar_chart.png')
plt.close()
print("  ✓ fig9_radar_chart.png")

# ============================================================================
# 总结
# ============================================================================
print("\n" + "=" * 60)
print("图表生成完成!")
print("=" * 60)

import glob
figs = glob.glob(f'{FIGURES_PATH}*.png')
print(f"生成图表: {len(figs)}个")
for f in sorted(figs):
    print(f"  - {os.path.basename(f)}")
