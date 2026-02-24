#!/usr/bin/env python3
"""
回测结果统计分析脚本
输出: Level细分(9)层次 + 模型层次的金融指标统计
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


# 核心指标
METRICS = ['sharpe', 'max_drawdown', 'annual_return', 'num_trades']

# Level和Difficulty定义
LEVELS = ['L1', 'L2', 'L3']
DIFFICULTIES = ['easy', 'medium', 'hard']
LEVEL_DIFFICULTY_COMBOS = [f"{l}_{d}" for l in LEVELS for d in DIFFICULTIES]


def parse_args():
    parser = argparse.ArgumentParser(description='回测结果统计分析')
    parser.add_argument('--data', '-d', type=str, required=True,
                        help='回测结果JSON文件路径 或 bench 目录路径')
    return parser.parse_args()


def resolve_data_path(data_path: str) -> str:
    """解析数据路径，支持 bench 目录自动查找最新结果"""
    path = Path(data_path)

    if path.is_file():
        return str(path)

    if path.is_dir():
        result_dirs = sorted(path.glob('result_pass_*'), reverse=True)
        if result_dirs:
            latest_result = result_dirs[0]
            backtest_file = latest_result / 'backtest_results.json'
            if backtest_file.exists():
                print(f"自动选择最新结果: {backtest_file}")
                return str(backtest_file)

    return data_path


def load_data(path: str) -> list:
    with open(path, 'r') as f:
        return json.load(f)


def parse_query_id(query_id: str) -> Tuple[str, str]:
    """解析 query_id -> (level, difficulty)"""
    m = re.match(r'^(L[123])_(easy|medium|hard)_\d+$', query_id)
    if m:
        return m.group(1), m.group(2)
    return None, None


def filter_valid(data: list) -> list:
    return [d for d in data if d.get('backtest_valid') == True]


def get_models(data: list) -> List[str]:
    return sorted(set(d.get('model', 'unknown') for d in data))


def compute_stats(values: list) -> Dict:
    """计算统计值"""
    if not values:
        return {'mean': '-', 'std': '-', 'median': '-', 'min': '-', 'max': '-', 'count': 0}
    arr = np.array(values)
    return {
        'mean': f"{np.mean(arr):.4f}",
        'std': f"{np.std(arr):.4f}",
        'median': f"{np.median(arr):.4f}",
        'min': f"{np.min(arr):.4f}",
        'max': f"{np.max(arr):.4f}",
        'count': len(arr)
    }


def print_separator(title: str):
    print(f"\n{'='*80}")
    print(f" {title}")
    print('='*80)


def analyze_by_level_difficulty(data: list, models: List[str]):
    """按9个细分Level统计"""
    print_separator("按 Level-Difficulty 细分统计 (9个)")

    for model in models:
        model_data = [d for d in data if d.get('model') == model]
        short_name = model.split('/')[-1]
        print(f"\n>>> 模型: {short_name}")

        # 表头
        header = f"{'Level-Diff':<12} {'Count':>6}"
        for m in METRICS:
            header += f" {m:>12}"
        print(header)
        print("-" * len(header))

        for ld in LEVEL_DIFFICULTY_COMBOS:
            level, diff = ld.split('_')
            subset = [d for d in model_data
                      if parse_query_id(d['query_id']) == (level, diff)]

            row = f"{ld:<12} {len(subset):>6}"
            for m in METRICS:
                vals = [d[m] for d in subset if d.get(m) is not None]
                mean = np.mean(vals) if vals else float('nan')
                row += f" {mean:>12.4f}"
            print(row)


def analyze_by_model(data: list, models: List[str]):
    """按模型统计"""
    print_separator("按模型统计 (整体)")

    header = f"{'Model':<35} {'Count':>6}"
    for m in METRICS:
        header += f" {m:>12}"
    print(header)
    print("-" * len(header))

    for model in models:
        model_data = [d for d in data if d.get('model') == model]
        short_name = model.split('/')[-1][:30]

        row = f"{short_name:<35} {len(model_data):>6}"
        for m in METRICS:
            vals = [d[m] for d in model_data if d.get(m) is not None]
            mean = np.mean(vals) if vals else float('nan')
            row += f" {mean:>12.4f}"
        print(row)


def analyze_by_model_level(data: list, models: List[str]):
    """按模型和Level统计"""
    print_separator("按模型 x Level 统计")

    for model in models:
        model_data = [d for d in data if d.get('model') == model]
        short_name = model.split('/')[-1]
        print(f"\n>>> 模型: {short_name}")

        header = f"{'Level':<8} {'Count':>6}"
        for m in METRICS:
            header += f" {m:>12}"
        print(header)
        print("-" * len(header))

        for level in LEVELS:
            subset = [d for d in model_data
                      if parse_query_id(d['query_id'])[0] == level]
            row = f"{level:<8} {len(subset):>6}"
            for m in METRICS:
                vals = [d[m] for d in subset if d.get(m) is not None]
                mean = np.mean(vals) if vals else float('nan')
                row += f" {mean:>12.4f}"
            print(row)


def main():
    args = parse_args()

    # 解析数据路径（支持 bench 目录）
    data_path = resolve_data_path(args.data)

    print(f"加载数据: {data_path}")
    data = load_data(data_path)
    print(f"原始数据量: {len(data)}")

    data = filter_valid(data)
    print(f"有效数据量: {len(data)}")

    models = get_models(data)
    print(f"模型数量: {len(models)}")
    for m in models:
        print(f"  - {m}")

    # 输出统计
    analyze_by_model(data, models)
    analyze_by_model_level(data, models)
    analyze_by_level_difficulty(data, models)


if __name__ == '__main__':
    main()
