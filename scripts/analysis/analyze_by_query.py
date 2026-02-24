#!/usr/bin/env python3
"""
从Query角度分析回测结果
- 每个query所有模型的平均指标
- 零交易query统计
- 指标分布分析
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


METRICS = ['sharpe', 'max_drawdown', 'annual_return', 'num_trades']


def parse_args():
    parser = argparse.ArgumentParser(description='从Query角度分析回测结果')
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
            backtest_file = result_dirs[0] / 'backtest_results.json'
            if backtest_file.exists():
                print(f"自动选择最新结果: {backtest_file}")
                return str(backtest_file)
    return data_path


def load_data(path: str) -> list:
    with open(path, 'r') as f:
        return json.load(f)


def group_by_query(data: list) -> Dict[str, List[dict]]:
    """按query_id分组"""
    groups = defaultdict(list)
    for d in data:
        if d.get('backtest_valid'):
            groups[d['query_id']].append(d)
    return dict(groups)


def compute_query_stats(query_data: List[dict]) -> Dict:
    """计算单个query的统计信息"""
    stats = {'models': [], 'count': len(query_data)}

    for m in METRICS:
        vals = [d.get(m) for d in query_data if d.get(m) is not None]
        if vals:
            stats[f'{m}_mean'] = np.mean(vals)
            stats[f'{m}_std'] = np.std(vals)
            stats[f'{m}_min'] = np.min(vals)
            stats[f'{m}_max'] = np.max(vals)
        else:
            stats[f'{m}_mean'] = np.nan

    # 记录模型列表和各模型的num_trades
    for d in query_data:
        stats['models'].append({
            'model': d.get('model', '').split('/')[-1],
            'num_trades': d.get('num_trades', 0)
        })

    return stats


def analyze_zero_trades(query_stats: Dict[str, Dict]) -> Tuple[List[str], int, int]:
    """分析所有模型都是0交易的query"""
    zero_trade_queries = []
    for qid, stats in query_stats.items():
        all_zero = all(m['num_trades'] == 0 for m in stats['models'])
        if all_zero and stats['models']:
            zero_trade_queries.append(qid)
    return zero_trade_queries, len(zero_trade_queries), len(query_stats)


def print_distribution(values: list, name: str):
    """打印分布统计"""
    arr = np.array([v for v in values if not np.isnan(v)])
    if len(arr) == 0:
        print(f"  {name}: 无有效数据")
        return

    percentiles = [0, 10, 25, 50, 75, 90, 100]
    pct_vals = np.percentile(arr, percentiles)

    print(f"  {name}:")
    print(f"    Count: {len(arr)}")
    print(f"    Mean: {np.mean(arr):.4f}, Std: {np.std(arr):.4f}")
    print(f"    Min: {pct_vals[0]:.4f}, Max: {pct_vals[6]:.4f}")
    print(f"    Percentiles: P10={pct_vals[1]:.4f}, P25={pct_vals[2]:.4f}, "
          f"P50={pct_vals[3]:.4f}, P75={pct_vals[4]:.4f}, P90={pct_vals[5]:.4f}")


def main():
    args = parse_args()
    data_path = resolve_data_path(args.data)

    print(f"加载数据: {data_path}")
    data = load_data(data_path)
    print(f"原始数据量: {len(data)}")

    # 按query分组
    query_groups = group_by_query(data)
    print(f"有效Query数量: {len(query_groups)}")

    # 获取模型列表
    models = sorted(set(d.get('model', '').split('/')[-1]
                       for d in data if d.get('backtest_valid')))
    print(f"模型数量: {len(models)}")
    for m in models:
        print(f"  - {m}")

    # 计算每个query的统计
    query_stats = {qid: compute_query_stats(qdata)
                   for qid, qdata in query_groups.items()}

    # === 零交易分析 ===
    print("\n" + "="*70)
    print(" 零交易Query分析")
    print("="*70)

    zero_queries, zero_count, total_count = analyze_zero_trades(query_stats)
    pct = zero_count / total_count * 100 if total_count > 0 else 0

    print(f"所有模型都是0交易的Query: {zero_count}/{total_count} ({pct:.1f}%)")

    if zero_queries:
        print(f"\n零交易Query列表 (前20个):")
        for qid in sorted(zero_queries)[:20]:
            print(f"  - {qid}")
        if len(zero_queries) > 20:
            print(f"  ... 还有 {len(zero_queries)-20} 个")

    # === 指标分布分析 ===
    print("\n" + "="*70)
    print(" Query平均指标分布 (每个query所有模型的平均值)")
    print("="*70)

    sharpe_means = [s['sharpe_mean'] for s in query_stats.values()]
    ar_means = [s['annual_return_mean'] for s in query_stats.values()]
    trades_means = [s['num_trades_mean'] for s in query_stats.values()]
    mdd_means = [s['max_drawdown_mean'] for s in query_stats.values()]

    print_distribution(sharpe_means, "Sharpe Ratio")
    print_distribution(ar_means, "Annual Return")
    print_distribution(mdd_means, "Max Drawdown")
    print_distribution(trades_means, "Num Trades")

    # === 按模型统计 ===
    print("\n" + "="*70)
    print(" 按模型统计")
    print("="*70)

    model_stats = defaultdict(list)
    for d in data:
        if d.get('backtest_valid'):
            m = d.get('model', '').split('/')[-1]
            model_stats[m].append(d)

    header = f"{'Model':<25} {'Count':>6} {'Sharpe':>10} {'AR':>10} {'MDD':>10} {'Trades':>8}"
    print(header)
    print("-" * len(header))

    for model in sorted(model_stats.keys()):
        mdata = model_stats[model]
        cnt = len(mdata)
        sharpe = np.mean([d['sharpe'] for d in mdata if d.get('sharpe')])
        ar = np.mean([d['annual_return'] for d in mdata if d.get('annual_return')])
        mdd = np.mean([d['max_drawdown'] for d in mdata if d.get('max_drawdown')])
        trades = np.mean([d['num_trades'] for d in mdata if d.get('num_trades') is not None])
        print(f"{model:<25} {cnt:>6} {sharpe:>10.4f} {ar:>10.4f} {mdd:>10.4f} {trades:>8.1f}")

    # === Top/Bottom Queries ===
    print("\n" + "="*70)
    print(" Top 10 Queries (按平均Sharpe)")
    print("="*70)

    sorted_by_sharpe = sorted(query_stats.items(),
                               key=lambda x: x[1].get('sharpe_mean', -999),
                               reverse=True)

    print(f"{'Query':<20} {'Sharpe':>10} {'AR':>10} {'MDD':>10} {'Trades':>8}")
    print("-" * 60)
    for qid, stats in sorted_by_sharpe[:10]:
        print(f"{qid:<20} {stats.get('sharpe_mean', 0):>10.4f} "
              f"{stats.get('annual_return_mean', 0):>10.4f} "
              f"{stats.get('max_drawdown_mean', 0):>10.4f} "
              f"{stats.get('num_trades_mean', 0):>8.1f}")

    print("\n" + "="*70)
    print(" Bottom 10 Queries (按平均Sharpe)")
    print("="*70)

    print(f"{'Query':<20} {'Sharpe':>10} {'AR':>10} {'MDD':>10} {'Trades':>8}")
    print("-" * 60)
    for qid, stats in sorted_by_sharpe[-10:]:
        print(f"{qid:<20} {stats.get('sharpe_mean', 0):>10.4f} "
              f"{stats.get('annual_return_mean', 0):>10.4f} "
              f"{stats.get('max_drawdown_mean', 0):>10.4f} "
              f"{stats.get('num_trades_mean', 0):>8.1f}")


if __name__ == '__main__':
    main()
