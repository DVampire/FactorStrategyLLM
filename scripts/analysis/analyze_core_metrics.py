#!/usr/bin/env python3
"""
核心金融指标分析脚本
分析: Sharpe, MaxDD, AnnualReturn, NumTrades
维度: 9个细分Level + 3个汇总Level
兼容: 单LLM / 多LLM
"""

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 核心指标定义
CORE_METRICS = ['sharpe', 'max_drawdown', 'annual_return', 'num_trades']
METRIC_LABELS = {
    'sharpe': 'Sharpe Ratio',
    'max_drawdown': 'Max Drawdown',
    'annual_return': 'Annual Return',
    'num_trades': 'Number of Trades'
}

# Level和Difficulty定义
LEVELS = ['L1', 'L2', 'L3']
DIFFICULTIES = ['easy', 'medium', 'hard']
LEVEL_DIFFICULTY_COMBOS = [f"{l}_{d}" for l in LEVELS for d in DIFFICULTIES]


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='核心金融指标分析脚本')
    parser.add_argument('--data', '-d', type=str, required=True,
                        help='输入数据文件路径 (JSON格式) 或 bench 目录路径')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出目录路径 (默认与输入文件同目录)')
    parser.add_argument('--prefix', '-p', type=str, default='core_metrics',
                        help='输出文件前缀')
    return parser.parse_args()


def resolve_data_path(data_path: str) -> str:
    """解析数据路径，支持 bench 目录自动查找最新结果

    如果输入是 bench 目录 (如 .mingxuan/benchmark_results/bench_xxx)，
    则自动查找该目录下最新的 result_pass_*/backtest_results.json
    """
    path = Path(data_path)

    # 如果是文件，直接返回
    if path.is_file():
        return str(path)

    # 如果是目录，查找最新的 result_pass_* 子目录
    if path.is_dir():
        result_dirs = sorted(path.glob('result_pass_*'), reverse=True)
        if result_dirs:
            latest_result = result_dirs[0]
            backtest_file = latest_result / 'backtest_results.json'
            if backtest_file.exists():
                print(f"自动选择最新结果: {backtest_file}")
                return str(backtest_file)

    # 如果都不是，返回原路径（让后续报错）
    return data_path


def load_data(data_path: str) -> pd.DataFrame:
    """加载JSON数据并转换为DataFrame"""
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    df = pd.DataFrame(data)
    return df


def parse_query_id(query_id: str) -> Tuple[Optional[str], Optional[str]]:
    """从query_id解析level和difficulty

    例如: L1_easy_0 -> ('L1', 'easy')
    """
    pattern = r'^(L[123])_(easy|medium|hard)_\d+$'
    match = re.match(pattern, query_id)
    if match:
        return match.group(1), match.group(2)
    return None, None


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """预处理数据"""
    # 过滤有效回测数据
    df = df[df['backtest_valid'] == True].copy()

    # 解析level和difficulty
    parsed = df['query_id'].apply(lambda x: parse_query_id(x))
    df['level'] = parsed.apply(lambda x: x[0])
    df['difficulty'] = parsed.apply(lambda x: x[1])

    # 创建level_difficulty组合列
    df['level_difficulty'] = df['level'] + '_' + df['difficulty']

    # 过滤无效解析的行
    df = df[df['level'].notna() & df['difficulty'].notna()]

    return df


def detect_mode(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """检测单LLM/多LLM模式

    Returns:
        (is_multi_llm, model_list)
    """
    models = df['model'].unique().tolist()
    is_multi_llm = len(models) > 1
    return is_multi_llm, models


def compute_statistics(data: pd.Series) -> Dict:
    """计算统计指标"""
    if len(data) == 0:
        return {
            'mean': np.nan, 'std': np.nan, 'median': np.nan,
            'min': np.nan, 'max': np.nan, 'count': 0
        }
    return {
        'mean': data.mean(),
        'std': data.std(),
        'median': data.median(),
        'min': data.min(),
        'max': data.max(),
        'count': len(data)
    }


def analyze_by_level_difficulty(df: pd.DataFrame) -> pd.DataFrame:
    """按9个细分Level统计"""
    results = []

    for ld in LEVEL_DIFFICULTY_COMBOS:
        subset = df[df['level_difficulty'] == ld]
        row = {'level_difficulty': ld}

        for metric in CORE_METRICS:
            if metric in subset.columns:
                stats_dict = compute_statistics(subset[metric].dropna())
                for stat_name, stat_val in stats_dict.items():
                    row[f'{metric}_{stat_name}'] = stat_val

        results.append(row)

    return pd.DataFrame(results)


def analyze_by_level(df: pd.DataFrame) -> pd.DataFrame:
    """按3个汇总Level统计"""
    results = []

    for level in LEVELS:
        subset = df[df['level'] == level]
        row = {'level': level}

        for metric in CORE_METRICS:
            if metric in subset.columns:
                stats_dict = compute_statistics(subset[metric].dropna())
                for stat_name, stat_val in stats_dict.items():
                    row[f'{metric}_{stat_name}'] = stat_val

        results.append(row)

    return pd.DataFrame(results)


def analyze_summary(df: pd.DataFrame) -> pd.DataFrame:
    """整体汇总统计"""
    row = {'category': 'overall'}

    for metric in CORE_METRICS:
        if metric in df.columns:
            stats_dict = compute_statistics(df[metric].dropna())
            for stat_name, stat_val in stats_dict.items():
                row[f'{metric}_{stat_name}'] = stat_val

    return pd.DataFrame([row])


def analyze_by_model(df: pd.DataFrame, models: List[str]) -> pd.DataFrame:
    """按模型统计 (多LLM模式)"""
    results = []

    for model in models:
        subset = df[df['model'] == model]
        row = {'model': model}

        for metric in CORE_METRICS:
            if metric in subset.columns:
                stats_dict = compute_statistics(subset[metric].dropna())
                for stat_name, stat_val in stats_dict.items():
                    row[f'{metric}_{stat_name}'] = stat_val

        results.append(row)

    return pd.DataFrame(results)


def analyze_by_model_level(df: pd.DataFrame, models: List[str]) -> pd.DataFrame:
    """按模型和Level统计 (多LLM模式)"""
    results = []

    for model in models:
        for level in LEVELS:
            subset = df[(df['model'] == model) & (df['level'] == level)]
            row = {'model': model, 'level': level}

            for metric in CORE_METRICS:
                if metric in subset.columns:
                    stats_dict = compute_statistics(subset[metric].dropna())
                    for stat_name, stat_val in stats_dict.items():
                        row[f'{metric}_{stat_name}'] = stat_val

            results.append(row)

    return pd.DataFrame(results)


# ============== 可视化函数 ==============

def plot_boxplot_by_level(df: pd.DataFrame, output_dir: str, prefix: str):
    """箱线图: 各Level的指标分布"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, metric in enumerate(CORE_METRICS):
        ax = axes[idx]
        data_by_level = [df[df['level'] == l][metric].dropna() for l in LEVELS]

        bp = ax.boxplot(data_by_level, tick_labels=LEVELS, patch_artist=True)
        colors = ['#3498db', '#e74c3c', '#2ecc71']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_title(METRIC_LABELS[metric])
        ax.set_xlabel('Level')
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{prefix}_boxplot_by_level.png'), dpi=150)
    plt.close()


def plot_boxplot_by_level_difficulty(df: pd.DataFrame, output_dir: str, prefix: str):
    """箱线图: 9个细分Level-Difficulty的指标分布"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()

    # 颜色: L1蓝色系, L2红色系, L3绿色系
    colors = ['#2980b9', '#3498db', '#5dade2',  # L1
              '#c0392b', '#e74c3c', '#ec7063',  # L2
              '#1e8449', '#2ecc71', '#58d68d']  # L3

    for idx, metric in enumerate(CORE_METRICS):
        ax = axes[idx]
        data_by_ld = [df[df['level_difficulty'] == ld][metric].dropna()
                      for ld in LEVEL_DIFFICULTY_COMBOS]

        bp = ax.boxplot(data_by_ld, tick_labels=LEVEL_DIFFICULTY_COMBOS, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_title(METRIC_LABELS[metric])
        ax.set_xlabel('Level-Difficulty')
        ax.set_ylabel(metric)
        ax.set_xticklabels(LEVEL_DIFFICULTY_COMBOS, rotation=45, ha='right')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{prefix}_boxplot_by_level_difficulty.png'), dpi=150)
    plt.close()


def plot_line_by_level(df: pd.DataFrame, output_dir: str, prefix: str):
    """折线图: Level间指标变化趋势"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, metric in enumerate(CORE_METRICS):
        ax = axes[idx]
        means = [df[df['level'] == l][metric].mean() for l in LEVELS]
        stds = [df[df['level'] == l][metric].std() for l in LEVELS]

        ax.errorbar(LEVELS, means, yerr=stds, marker='o', capsize=5,
                    linewidth=2, markersize=8, color='#3498db')
        ax.set_title(f'{METRIC_LABELS[metric]} Trend')
        ax.set_xlabel('Level')
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{prefix}_line_by_level.png'), dpi=150)
    plt.close()


def plot_bar_by_level_difficulty(df: pd.DataFrame, output_dir: str, prefix: str):
    """柱状图: 9个细分Level平均值对比"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()

    x = np.arange(len(LEVEL_DIFFICULTY_COMBOS))
    colors = ['#3498db', '#3498db', '#3498db',
              '#e74c3c', '#e74c3c', '#e74c3c',
              '#2ecc71', '#2ecc71', '#2ecc71']

    for idx, metric in enumerate(CORE_METRICS):
        ax = axes[idx]
        means = [df[df['level_difficulty'] == ld][metric].mean()
                 for ld in LEVEL_DIFFICULTY_COMBOS]

        bars = ax.bar(x, means, color=colors, alpha=0.7, edgecolor='black')
        ax.set_title(f'{METRIC_LABELS[metric]} by Level-Difficulty')
        ax.set_xlabel('Level-Difficulty')
        ax.set_ylabel(metric)
        ax.set_xticks(x)
        ax.set_xticklabels(LEVEL_DIFFICULTY_COMBOS, rotation=45, ha='right')
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{prefix}_bar_by_level_difficulty.png'), dpi=150)
    plt.close()


def plot_bar_by_level_difficulty_per_model(df: pd.DataFrame, models: List[str],
                                            output_dir: str, prefix: str):
    """柱状图: 按模型分别绘制9个细分Level平均值对比 (多LLM模式)"""
    x = np.arange(len(LEVEL_DIFFICULTY_COMBOS))
    colors = ['#3498db', '#3498db', '#3498db',
              '#e74c3c', '#e74c3c', '#e74c3c',
              '#2ecc71', '#2ecc71', '#2ecc71']

    for model in models:
        model_df = df[df['model'] == model]
        # 简化模型名称用于文件名
        model_short = model.split('/')[-1] if '/' in model else model

        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        axes = axes.flatten()

        for idx, metric in enumerate(CORE_METRICS):
            ax = axes[idx]
            means = [model_df[model_df['level_difficulty'] == ld][metric].mean()
                     for ld in LEVEL_DIFFICULTY_COMBOS]

            ax.bar(x, means, color=colors, alpha=0.7, edgecolor='black')
            ax.set_title(f'{METRIC_LABELS[metric]} by Level-Difficulty')
            ax.set_xlabel('Level-Difficulty')
            ax.set_ylabel(metric)
            ax.set_xticks(x)
            ax.set_xticklabels(LEVEL_DIFFICULTY_COMBOS, rotation=45, ha='right')
            ax.grid(True, alpha=0.3, axis='y')

        fig.suptitle(f'Model: {model_short}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{prefix}_bar_by_level_difficulty_{model_short}.png'), dpi=150)
        plt.close()


def plot_grouped_bar_by_model(df: pd.DataFrame, models: List[str],
                               output_dir: str, prefix: str):
    """分组柱状图: 模型间对比 (多LLM模式)"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    x = np.arange(len(LEVELS))
    width = 0.8 / len(models)
    colors = plt.cm.Set2(np.linspace(0, 1, len(models)))

    for idx, metric in enumerate(CORE_METRICS):
        ax = axes[idx]

        for i, model in enumerate(models):
            means = [df[(df['model'] == model) & (df['level'] == l)][metric].mean()
                     for l in LEVELS]
            offset = (i - len(models)/2 + 0.5) * width
            ax.bar(x + offset, means, width, label=model, color=colors[i], alpha=0.8)

        ax.set_title(f'{METRIC_LABELS[metric]} by Model')
        ax.set_xlabel('Level')
        ax.set_ylabel(metric)
        ax.set_xticks(x)
        ax.set_xticklabels(LEVELS)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{prefix}_grouped_bar_by_model.png'), dpi=150)
    plt.close()


def plot_boxplot_by_model(df: pd.DataFrame, models: List[str],
                          output_dir: str, prefix: str):
    """箱线图: 模型间指标分布对比 (多LLM模式)"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    colors = plt.cm.Set2(np.linspace(0, 1, len(models)))

    for idx, metric in enumerate(CORE_METRICS):
        ax = axes[idx]
        data_by_model = [df[df['model'] == m][metric].dropna() for m in models]

        bp = ax.boxplot(data_by_model, tick_labels=models, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_title(f'{METRIC_LABELS[metric]} by Model')
        ax.set_xlabel('Model')
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{prefix}_boxplot_by_model.png'), dpi=150)
    plt.close()


# ============== 核心运行逻辑 ==============

def _run_core(df: pd.DataFrame, output_dir: str, prefix: str):
    """核心分析逻辑：预处理 → 统计 → 可视化"""
    os.makedirs(output_dir, exist_ok=True)

    print(f"原始数据量: {len(df)}")

    df = preprocess_data(df)
    print(f"有效数据量: {len(df)}")

    is_multi_llm, models = detect_mode(df)
    mode_str = "多LLM" if is_multi_llm else "单LLM"
    print(f"检测到模式: {mode_str}, 模型: {models}")

    # ===== 统计分析 =====
    print("\n开始统计分析...")

    df_ld = analyze_by_level_difficulty(df)
    ld_path = os.path.join(output_dir, f'{prefix}_by_level_difficulty.csv')
    df_ld.to_csv(ld_path, index=False)
    print(f"保存: {ld_path}")

    df_level = analyze_by_level(df)
    level_path = os.path.join(output_dir, f'{prefix}_by_level.csv')
    df_level.to_csv(level_path, index=False)
    print(f"保存: {level_path}")

    df_summary = analyze_summary(df)
    summary_path = os.path.join(output_dir, f'{prefix}_summary.csv')
    df_summary.to_csv(summary_path, index=False)
    print(f"保存: {summary_path}")

    if is_multi_llm:
        df_model = analyze_by_model(df, models)
        model_path = os.path.join(output_dir, f'{prefix}_by_model.csv')
        df_model.to_csv(model_path, index=False)
        print(f"保存: {model_path}")

        df_model_level = analyze_by_model_level(df, models)
        ml_path = os.path.join(output_dir, f'{prefix}_by_model_level.csv')
        df_model_level.to_csv(ml_path, index=False)
        print(f"保存: {ml_path}")

    # ===== 可视化 =====
    print("\n开始生成图表...")

    plot_boxplot_by_level(df, output_dir, prefix)
    print(f"保存: {os.path.join(output_dir, prefix + '_boxplot_by_level.png')}")

    plot_boxplot_by_level_difficulty(df, output_dir, prefix)
    print(f"保存: {os.path.join(output_dir, prefix + '_boxplot_by_level_difficulty.png')}")

    plot_line_by_level(df, output_dir, prefix)
    print(f"保存: {os.path.join(output_dir, prefix + '_line_by_level.png')}")

    plot_bar_by_level_difficulty(df, output_dir, prefix)
    print(f"保存: {os.path.join(output_dir, prefix + '_bar_by_level_difficulty.png')}")

    if is_multi_llm:
        plot_grouped_bar_by_model(df, models, output_dir, prefix)
        print(f"保存: {os.path.join(output_dir, prefix + '_grouped_bar_by_model.png')}")

        plot_boxplot_by_model(df, models, output_dir, prefix)
        print(f"保存: {os.path.join(output_dir, prefix + '_boxplot_by_model.png')}")

        plot_bar_by_level_difficulty_per_model(df, models, output_dir, prefix)
        for model in models:
            model_short = model.split('/')[-1] if '/' in model else model
            print(f"保存: {os.path.join(output_dir, prefix + f'_bar_by_level_difficulty_{model_short}.png')}")

    print("\n分析完成!")
    print(f"输出目录: {output_dir}")


def run(data: "BacktestData", output_dir: str, prefix: str = 'core_metrics'):
    """供 run_analysis.py 直接调用的入口。"""
    _run_core(data.flat, output_dir, prefix)


# ============== 主函数 ==============

def main():
    """主函数"""
    args = parse_args()

    data_path = resolve_data_path(args.data)

    if args.output:
        output_dir = args.output
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = os.path.join('results', 'core_metrics', timestamp)

    print(f"加载数据: {data_path}")
    df = load_data(data_path)

    _run_core(df, output_dir, args.prefix)


if __name__ == '__main__':
    main()
