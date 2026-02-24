#!/usr/bin/env python3
"""
按难度级别比较画图脚本

生成:
1. 分组柱状图: 各模型在 L1/L2/L3 三个级别上的 Sharpe Ratio 对比
2. 热力图: model × level 的指标矩阵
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

LEVELS = ['L1', 'L2', 'L3']

from scripts.analysis.constants import (
    MODEL_COLORS, MODEL_DISPLAY_NAMES,
    get_model_color, get_model_display_name,
)


def parse_args():
    parser = argparse.ArgumentParser(description='按难度级别比较画图')
    parser.add_argument('--summary-file', '-s', type=str, required=True,
                        help='summary_metrics JSON 文件路径')
    parser.add_argument('--output', '-o', type=str, required=True,
                        help='输出目录')
    return parser.parse_args()


def load_summary(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_level_data(by_level: dict, metric: str = 'sr') -> dict:
    """提取各模型在各级别的指标数据"""
    result = {}
    for level in LEVELS:
        if level not in by_level:
            continue
        for model, model_data in by_level[level].items():
            if model not in result:
                result[model] = {}
            if 'AVG' in model_data and metric in model_data['AVG']:
                result[model][level] = model_data['AVG'][metric]
    return result


def plot_grouped_bar(level_data: dict, output_dir: str):
    """绘制分组柱状图"""
    models = list(level_data.keys())
    x = np.arange(len(LEVELS))
    width = 0.12

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, model in enumerate(models):
        means = []
        for level in LEVELS:
            if level in level_data[model]:
                means.append(level_data[model][level]['mean'])
            else:
                means.append(0)

        color = MODEL_COLORS.get(model, '#888888')
        label = MODEL_DISPLAY_NAMES.get(model, model)
        offset = (i - len(models)/2 + 0.5) * width
        ax.bar(x + offset, means, width, label=label, color=color)

    ax.set_xlabel('Level')
    ax.set_ylabel('Sharpe Ratio')
    ax.set_title('Model Performance by Level')
    ax.set_xticks(x)
    ax.set_xticklabels(LEVELS)
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    output_path = Path(output_dir) / 'level_grouped_bar.png'
    plt.savefig(output_path)
    plt.close()
    print(f"保存: {output_path}")


def plot_heatmap(level_data: dict, output_dir: str):
    """绘制热力图"""
    models = list(level_data.keys())
    labels = [MODEL_DISPLAY_NAMES.get(m, m) for m in models]

    # 构建矩阵
    matrix = []
    for model in models:
        row = []
        for level in LEVELS:
            if level in level_data[model]:
                row.append(level_data[model][level]['mean'])
            else:
                row.append(0)
        matrix.append(row)

    matrix = np.array(matrix)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto')

    ax.set_xticks(np.arange(len(LEVELS)))
    ax.set_yticks(np.arange(len(models)))
    ax.set_xticklabels(LEVELS)
    ax.set_yticklabels(labels)

    # 添加数值标注
    for i in range(len(models)):
        for j in range(len(LEVELS)):
            ax.text(j, i, f'{matrix[i, j]:.3f}',
                    ha='center', va='center', color='black')

    ax.set_title('Model × Level Sharpe Ratio Heatmap')
    fig.colorbar(im, ax=ax, label='Sharpe Ratio')

    plt.tight_layout()
    output_path = Path(output_dir) / 'level_heatmap.png'
    plt.savefig(output_path)
    plt.close()
    print(f"保存: {output_path}")


def run(summary: dict, output_dir: str):
    """供 run_analysis.py 直接调用的入口。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if 'by_level' not in summary:
        print("错误: summary 文件中没有 'by_level' 字段")
        return

    level_data = extract_level_data(summary['by_level'], 'sr')
    print(f"找到 {len(level_data)} 个模型")

    plot_grouped_bar(level_data, str(output_dir))
    plot_heatmap(level_data, str(output_dir))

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
