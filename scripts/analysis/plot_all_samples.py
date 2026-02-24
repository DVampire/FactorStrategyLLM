#!/usr/bin/env python3
"""
绘制所有样本的核心金融指标折线图
支持单LLM / 多LLM模式

可视化方式：每个模型的值独立排序后绘制，横轴为分位数 (0-100%)
这样每条线都是单调递增的，可以直观比较不同模型在相同分位数位置的表现
"""

import argparse
import json
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

# 设置绘图风格
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 150

# 核心指标定义
CORE_METRICS = ['sharpe', 'max_drawdown', 'annual_return', 'num_trades']
METRIC_LABELS = {
    'sharpe': 'Sharpe Ratio',
    'max_drawdown': 'Max Drawdown',
    'annual_return': 'Annual Return',
    'num_trades': 'Number of Trades'
}

# 模型颜色配置
MODEL_COLORS = {
    'openrouter/gemini-3-pro-preview': '#F18F01',
    'openrouter/claude-sonnet-4.5': '#E07B39',
    'openrouter/gemini-3-flash-preview': '#A23B72',
    'openrouter/gpt-5.2': '#C73E1D',
    'openrouter/grok-4.1-fast': '#3B1F2B',
    'openrouter/deepseek-v3.2': '#2E86AB',
}

# 模型显示名称
MODEL_DISPLAY_NAMES = {
    'openrouter/gemini-3-pro-preview': 'Gemini 3 Pro',
    'openrouter/claude-sonnet-4.5': 'Claude Sonnet 4.5',
    'openrouter/gemini-3-flash-preview': 'Gemini 3 Flash',
    'openrouter/gpt-5.2': 'GPT-5.2',
    'openrouter/grok-4.1-fast': 'Grok 4.1',
    'openrouter/deepseek-v3.2': 'DeepSeek V3.2',
}


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='绘制所有样本的核心指标折线图')
    parser.add_argument('--data', '-d', type=str, required=True,
                        help='输入数据文件路径 (JSON格式) 或 bench 目录路径')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出目录路径')
    parser.add_argument('--prefix', '-p', type=str, default='all_samples',
                        help='输出文件前缀')
    return parser.parse_args()


def resolve_data_path(data_path: str) -> str:
    """解析数据路径，支持 bench 目录自动查找最新结果"""
    path = Path(data_path)
    if path.is_file():
        return str(path)
    if path.is_dir():
        result_dirs = sorted(path.glob('result_pass_*'), reverse=True)
        if result_dirs:
            backtest_file = result_dirs[0] / 'backtest_results.json'
            if backtest_file.exists():
                print(f"自动选择最新结果: {backtest_file}")
                return str(backtest_file)
    return data_path


def load_data(data_path: str) -> list:
    """加载JSON数据"""
    with open(data_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def filter_valid_data(data: list) -> list:
    """过滤有效回测数据"""
    return [d for d in data if d.get('backtest_valid') == True]


def detect_mode(data: list) -> Tuple[bool, List[str]]:
    """检测单LLM/多LLM模式"""
    models = list(set(d.get('model', 'unknown') for d in data))
    return len(models) > 1, sorted(models)


def detect_symbols(data: list) -> List[str]:
    """检测数据中的资产列表"""
    symbols = set()
    for d in data:
        if d.get('symbol_metrics'):
            symbols.update(d['symbol_metrics'].keys())
    return sorted(symbols) if symbols else []


def aggregate_metrics_by_model(data: list, metric: str) -> Dict[str, List[float]]:
    """按模型聚合指标值（多 sample 的同一 query 取平均后收集）"""
    # 先按 (query_id, model) 收集
    query_model_values = defaultdict(lambda: defaultdict(list))
    for d in data:
        query_id = d.get('query_id')
        model = d.get('model')
        value = d.get(metric)
        if query_id and model and value is not None:
            query_model_values[query_id][model].append(value)

    # 对每个 (query_id, model) 取平均，然后按模型收集
    model_values = defaultdict(list)
    for query_id, models_data in query_model_values.items():
        for model, values in models_data.items():
            avg_value = np.mean(values)
            model_values[model].append(avg_value)

    return dict(model_values)


def aggregate_metrics_by_model_and_symbol(
    data: list, metric: str, symbol: str
) -> Dict[str, List[float]]:
    """按模型和资产聚合指标值"""
    query_model_values = defaultdict(lambda: defaultdict(list))
    for d in data:
        query_id = d.get('query_id')
        model = d.get('model')
        symbol_metrics = d.get('symbol_metrics', {})
        if symbol in symbol_metrics:
            value = symbol_metrics[symbol].get(metric)
            if query_id and model and value is not None:
                query_model_values[query_id][model].append(value)

    model_values = defaultdict(list)
    for query_id, models_data in query_model_values.items():
        for model, values in models_data.items():
            avg_value = np.mean(values)
            model_values[model].append(avg_value)

    return dict(model_values)


def plot_quantile_lines(
    model_values: Dict[str, List[float]],
    ax: plt.Axes,
    metric: str,
    title_suffix: str = ""
):
    """绘制分位数折线图：每个模型独立排序"""
    for model, values in model_values.items():
        if not values:
            continue
        sorted_values = np.sort(values)
        percentiles = np.linspace(0, 100, len(sorted_values))

        color = MODEL_COLORS.get(model, '#888888')
        display_name = MODEL_DISPLAY_NAMES.get(model, model.split('/')[-1])
        ax.plot(percentiles, sorted_values, linewidth=1.5, color=color,
                label=display_name, alpha=0.8)

    # 计算并绘制所有模型的平均线
    all_values = []
    for values in model_values.values():
        all_values.extend(values)
    if all_values:
        sorted_all = np.sort(all_values)
        percentiles_all = np.linspace(0, 100, len(sorted_all))
        ax.plot(percentiles_all, sorted_all, linewidth=2.5, color='red',
                linestyle='--', label='All Models', alpha=0.9, zorder=10)

    title = METRIC_LABELS.get(metric, metric)
    if title_suffix:
        title = f"{title} - {title_suffix}"
    ax.set_title(title, fontsize=11)
    ax.set_xlabel('Percentile (%)', fontsize=10)
    ax.set_ylabel(metric, fontsize=10)
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)


def plot_multi_llm(data: list, models: List[str], output_dir: str, prefix: str):
    """绘制多LLM分位数折线图"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, metric in enumerate(CORE_METRICS):
        model_values = aggregate_metrics_by_model(data, metric)
        plot_quantile_lines(model_values, axes[idx], metric)

    plt.tight_layout()
    output_path = os.path.join(output_dir, f'{prefix}_quantile.png')
    plt.savefig(output_path)
    plt.close()
    print(f"保存: {output_path}")


def plot_by_symbol(
    data: list, models: List[str], symbol: str, output_dir: str, prefix: str
):
    """绘制单个资产的分位数折线图"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, metric in enumerate(CORE_METRICS):
        model_values = aggregate_metrics_by_model_and_symbol(data, metric, symbol)
        if model_values:
            plot_quantile_lines(model_values, axes[idx], metric, symbol)
        else:
            axes[idx].set_title(f'{METRIC_LABELS[metric]} - {symbol} (no data)')

    plt.tight_layout()
    output_path = os.path.join(output_dir, f'{prefix}_{symbol}.png')
    plt.savefig(output_path)
    plt.close()
    print(f"保存: {output_path}")


def main():
    """主函数"""
    args = parse_args()
    data_path = resolve_data_path(args.data)

    # 设置输出目录
    if args.output:
        output_dir = args.output
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = os.path.join('figures', 'quantile_plots', timestamp)
    os.makedirs(output_dir, exist_ok=True)

    print(f"加载数据: {data_path}")
    data = load_data(data_path)
    print(f"原始数据量: {len(data)}")

    data = filter_valid_data(data)
    print(f"有效数据量: {len(data)}")

    is_multi_llm, models = detect_mode(data)
    symbols = detect_symbols(data)

    print(f"模式: {'多LLM' if is_multi_llm else '单LLM'}, 模型数: {len(models)}")
    print(f"资产: {symbols if symbols else '无'}")

    print("\n生成图表...")

    if is_multi_llm:
        plot_multi_llm(data, models, output_dir, args.prefix)
        if symbols:
            print("\n按资产生成图表...")
            for symbol in symbols:
                plot_by_symbol(data, models, symbol, output_dir, args.prefix)

    print(f"\n完成! 输出目录: {output_dir}")


if __name__ == '__main__':
    main()
