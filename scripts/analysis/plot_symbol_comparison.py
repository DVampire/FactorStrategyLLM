#!/usr/bin/env python3
"""
按资产比较画图脚本

生成:
1. 分组柱状图: 各模型在不同资产上的表现
2. 箱线图: 各模型跨资产的分布
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# 设置绘图风格
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 150

SYMBOLS = ['BTCUSDT', 'ETHUSDT', 'AAPL', 'GOOGL', 'MSFT', 'NVDA', 'TSLA']

from scripts.analysis.constants import (
    MODEL_COLORS, MODEL_DISPLAY_NAMES,
    get_model_color, get_model_display_name,
)


def parse_args():
    parser = argparse.ArgumentParser(description='按资产比较画图')
    parser.add_argument('--summary-file', '-s', type=str, required=True,
                        help='summary_metrics JSON 文件路径')
    parser.add_argument('--output', '-o', type=str, required=True,
                        help='输出目录')
    return parser.parse_args()


def load_summary(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_symbol_data(overall: dict, metric: str = 'sr') -> dict:
    """提取各模型在各资产上的指标数据"""
    result = {}
    for model, model_data in overall.items():
        result[model] = {}
        for symbol in SYMBOLS:
            if symbol in model_data and metric in model_data[symbol]:
                result[model][symbol] = model_data[symbol][metric]
    return result


def plot_symbol_bar(symbol_data: dict, output_dir: str):
    """绘制按资产分组的柱状图"""
    models = list(symbol_data.keys())
    x = np.arange(len(SYMBOLS))
    width = 0.12

    fig, ax = plt.subplots(figsize=(14, 6))

    for i, model in enumerate(models):
        means = []
        for symbol in SYMBOLS:
            if symbol in symbol_data[model]:
                means.append(symbol_data[model][symbol]['mean'])
            else:
                means.append(0)

        color = MODEL_COLORS.get(model, '#888888')
        label = MODEL_DISPLAY_NAMES.get(model, model)
        offset = (i - len(models)/2 + 0.5) * width
        ax.bar(x + offset, means, width, label=label, color=color)

    ax.set_xlabel('Symbol')
    ax.set_ylabel('Sharpe Ratio')
    ax.set_title('Model Performance by Symbol')
    ax.set_xticks(x)
    ax.set_xticklabels(SYMBOLS)
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    output_path = Path(output_dir) / 'symbol_grouped_bar.png'
    plt.savefig(output_path)
    plt.close()
    print(f"保存: {output_path}")


def plot_boxplot(symbol_data: dict, output_dir: str):
    """绘制箱线图"""
    models = list(symbol_data.keys())
    data = []
    labels = []

    for model in models:
        values = []
        for symbol in SYMBOLS:
            if symbol in symbol_data[model]:
                values.append(symbol_data[model][symbol]['mean'])
        if values:
            data.append(values)
            labels.append(MODEL_DISPLAY_NAMES.get(model, model))

    fig, ax = plt.subplots(figsize=(10, 6))

    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)

    for i, (patch, model) in enumerate(zip(bp['boxes'], models)):
        color = MODEL_COLORS.get(model, '#888888')
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.set_ylabel('Sharpe Ratio')
    ax.set_title('Model Performance Distribution Across Symbols')
    ax.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=45, ha='right')

    plt.tight_layout()
    output_path = Path(output_dir) / 'symbol_boxplot.png'
    plt.savefig(output_path)
    plt.close()
    print(f"保存: {output_path}")


def run(summary: dict, output_dir: str):
    """供 run_analysis.py 直接调用的入口。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if 'overall' not in summary:
        print("错误: summary 文件中没有 'overall' 字段")
        return

    symbol_data = extract_symbol_data(summary['overall'], 'sr')
    print(f"找到 {len(symbol_data)} 个模型")

    plot_symbol_bar(symbol_data, str(output_dir))
    plot_boxplot(symbol_data, str(output_dir))

    print("完成!")


def main():
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"加载数据: {args.summary_file}")
    summary = load_summary(args.summary_file)

    run(summary, str(output_dir))


if __name__ == '__main__':
    main()
