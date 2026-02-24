#!/usr/bin/env python3
"""
模型整体比较画图脚本

生成:
1. 雷达图: 各模型在多个指标上的综合表现
2. 柱状图: 各模型在每个指标上的 mean±std 对比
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

# 指标配置
METRICS = ['sr', 'arr', 'mdd', 'cr', 'sor', 'vol']
METRIC_LABELS = {
    'sr': 'Sharpe Ratio',
    'arr': 'Annual Return',
    'mdd': 'Max Drawdown',
    'cr': 'Calmar Ratio',
    'sor': 'Sortino Ratio',
    'vol': 'Volatility'
}

from scripts.analysis.constants import (
    MODEL_COLORS, MODEL_DISPLAY_NAMES,
    get_model_color, get_model_display_name,
)


def parse_args():
    parser = argparse.ArgumentParser(description='模型整体比较画图')
    parser.add_argument('--summary-file', '-s', type=str, required=True,
                        help='summary_metrics JSON 文件路径')
    parser.add_argument('--output', '-o', type=str, required=True,
                        help='输出目录')
    return parser.parse_args()


def load_summary(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_model_metrics(overall: dict) -> dict:
    """从 overall 数据中提取各模型的 AVG 指标"""
    result = {}
    for model, model_data in overall.items():
        if 'AVG' in model_data:
            result[model] = {}
            for metric in METRICS:
                if metric in model_data['AVG']:
                    result[model][metric] = model_data['AVG'][metric]
    return result


def plot_radar(model_metrics: dict, output_dir: str):
    """绘制雷达图"""
    models = list(model_metrics.keys())
    metrics_to_plot = ['sr', 'arr', 'mdd', 'cr', 'sor']

    # 提取数据
    data = []
    for model in models:
        values = []
        for m in metrics_to_plot:
            if m in model_metrics[model]:
                val = model_metrics[model][m]['mean']
                values.append(val)
            else:
                values.append(0)
        data.append(values)

    data = np.array(data)

    # mdd 特殊处理：原值是负数，绝对值越小越好
    # 转换为：1 / |mdd|，这样回撤越小值越大
    mdd_idx = metrics_to_plot.index('mdd')
    data[:, mdd_idx] = 1.0 / (np.abs(data[:, mdd_idx]) + 1e-8)

    # 每个指标除以最大值，归一化到 0-1
    data_max = data.max(axis=0)
    data_scaled = data / (data_max + 1e-8)

    # 绘制雷达图
    angles = np.linspace(0, 2 * np.pi, len(metrics_to_plot), endpoint=False)
    angles = np.concatenate([angles, [angles[0]]])

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for i, model in enumerate(models):
        values = np.concatenate([data_scaled[i], [data_scaled[i][0]]])
        color = MODEL_COLORS.get(model, '#888888')
        label = MODEL_DISPLAY_NAMES.get(model, model)
        ax.plot(angles, values, 'o-', linewidth=2, color=color, label=label)
        ax.fill(angles, values, alpha=0.1, color=color)

    # 设置标签，mdd 显示为 "MDD (lower=better)"
    labels = [METRIC_LABELS[m] for m in metrics_to_plot]
    labels[mdd_idx] = 'MDD (lower=outer)'
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels([])  # 隐藏径向刻度，因为是相对值
    ax.set_title('Model Performance Radar Chart', fontsize=14, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

    plt.tight_layout()
    output_path = Path(output_dir) / 'model_radar.png'
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"保存: {output_path}")


def plot_bar_comparison(model_metrics: dict, output_dir: str):
    """绘制柱状图对比"""
    models = list(model_metrics.keys())
    metrics_to_plot = ['sr', 'arr', 'sor']

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx]
        means = []
        stds = []
        colors = []
        labels = []

        for model in models:
            if metric in model_metrics[model]:
                means.append(model_metrics[model][metric]['mean'])
                stds.append(model_metrics[model][metric].get('std', 0))
            else:
                means.append(0)
                stds.append(0)
            colors.append(MODEL_COLORS.get(model, '#888888'))
            labels.append(MODEL_DISPLAY_NAMES.get(model, model))

        x = np.arange(len(models))
        ax.bar(x, means, yerr=stds, color=colors, capsize=3, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_title(METRIC_LABELS[metric], fontsize=12)
        ax.set_ylabel(metric)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    output_path = Path(output_dir) / 'model_bar_comparison.png'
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

    model_metrics = extract_model_metrics(summary['overall'])
    print(f"找到 {len(model_metrics)} 个模型")

    plot_radar(model_metrics, str(output_dir))
    plot_bar_comparison(model_metrics, str(output_dir))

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
