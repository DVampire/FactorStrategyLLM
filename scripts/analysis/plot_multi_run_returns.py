#!/usr/bin/env python3
"""
绘制多次运行回测结果的累积收益图。

为benchmark结果绘制累积收益图，展示同一query在5次运行中的回测表现差异。
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd


LEVELS = [
    "L1_easy", "L1_medium", "L1_hard",
    "L2_easy", "L2_medium", "L2_hard",
    "L3_easy", "L3_medium", "L3_hard",
]

COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']


def load_backtest_results(result_dir: Path) -> list[dict]:
    """加载backtest_results.json"""
    result_file = result_dir / "backtest_results.json"
    with open(result_file, "r") as f:
        return json.load(f)


def get_level_from_query_id(query_id: str) -> str:
    """从query_id提取level，如 L1_easy_0 -> L1_easy"""
    match = re.match(r"(L\d+_\w+)_\d+", query_id)
    if match:
        return match.group(1)
    return None


def group_by_query_and_level(results: list[dict]) -> dict:
    """
    按level和query_id分组数据。
    返回: {level: {query_id: [results for each sample_id]}}
    """
    grouped = defaultdict(lambda: defaultdict(list))

    for item in results:
        query_id = item.get("query_id")
        level = get_level_from_query_id(query_id)
        if level:
            grouped[level][query_id].append(item)

    return grouped


def filter_zero_trade_queries(grouped: dict) -> dict:
    """过滤掉所有5次运行num_trades都为0的query"""
    filtered = defaultdict(dict)

    for level, queries in grouped.items():
        for query_id, runs in queries.items():
            # 检查是否所有运行的num_trades都为0
            all_zero = all(run.get("num_trades", 0) == 0 for run in runs)
            if not all_zero:
                filtered[level][query_id] = runs

    return filtered


def calculate_avg_sharpe(runs: list[dict]) -> float:
    """计算5次运行的平均sharpe"""
    sharpes = [run.get("sharpe", 0) or 0 for run in runs]
    return np.mean(sharpes)


def select_top_queries(grouped: dict, n: int = 10) -> dict:
    """每个level选择平均sharpe最高的n个query"""
    selected = {}

    for level, queries in grouped.items():
        # 计算每个query的平均sharpe并排序
        query_sharpes = [
            (query_id, calculate_avg_sharpe(runs))
            for query_id, runs in queries.items()
        ]
        query_sharpes.sort(key=lambda x: x[1], reverse=True)

        # 选择前n个
        top_queries = query_sharpes[:n]
        selected[level] = {
            query_id: grouped[level][query_id]
            for query_id, _ in top_queries
        }

    return selected


def calculate_cumulative_returns(runs: list[dict]) -> list[tuple]:
    """
    计算每次运行的累积收益曲线（天级别）。
    返回: [(sample_id, timestamps, cumulative_returns), ...]

    数据来源: symbol_metrics.BTCUSDT.yearly_metrics[].daily_values/daily_timestamps
    将所有年份的数据拼接成完整的时间序列。
    """
    curves = []

    for run in runs:
        sample_id = run.get("sample_id", 0)
        symbol_metrics = run.get("symbol_metrics")
        if not symbol_metrics:
            continue
        btc_metrics = symbol_metrics.get("BTCUSDT", {})
        if not btc_metrics:
            continue
        yearly_metrics = btc_metrics.get("yearly_metrics", [])

        if not yearly_metrics:
            continue

        # 按年份排序
        yearly_metrics = sorted(yearly_metrics, key=lambda x: x.get("year", 0))

        # 检查是否有daily_values数据
        has_daily = any(ym.get("daily_values") for ym in yearly_metrics)

        if has_daily:
            # 使用天级别数据
            all_values = []
            all_timestamps = []

            for ym in yearly_metrics:
                daily_values = ym.get("daily_values", [])
                daily_timestamps = ym.get("daily_timestamps", [])

                if daily_values:
                    if not all_values:
                        # 第一年：直接使用
                        all_values = daily_values.copy()
                        all_timestamps = daily_timestamps.copy() if daily_timestamps else []
                    else:
                        # 后续年份：调整基准
                        last_value = all_values[-1]
                        for i, v in enumerate(daily_values[1:], 1):
                            all_values.append(last_value * v)
                            if daily_timestamps and i < len(daily_timestamps):
                                all_timestamps.append(daily_timestamps[i])

            if all_values:
                # 如果有时间戳，转换为日期用于绘图
                if all_timestamps:
                    curves.append((sample_id, all_timestamps, all_values))
                else:
                    days = list(range(len(all_values)))
                    curves.append((sample_id, days, all_values))
        else:
            # 回退到年度数据
            years = [yearly_metrics[0].get("year", 2021) - 1]
            cumulative = [1.0]

            for ym in yearly_metrics:
                year = ym.get("year")
                total_return = ym.get("total_return", 0) or 0
                years.append(year)
                cumulative.append(cumulative[-1] * (1 + total_return))

            curves.append((sample_id, years, cumulative))

    return curves


def plot_level_figure(
    level: str,
    queries: dict,
    output_dir: Path,
    queries_per_level: int = 10
):
    """绘制一个level的大图"""
    sorted_queries = sorted(queries.items(), key=lambda x: x[0])
    n_queries = min(len(sorted_queries), queries_per_level)

    if n_queries == 0:
        print(f"  {level}: 没有有效的query，跳过")
        return

    n_cols = 5
    n_rows = 2

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 8))
    fig.suptitle(f"{level} - Cumulative Returns (5 Runs)", fontsize=16)
    axes = axes.flatten()

    for idx, (query_id, runs) in enumerate(sorted_queries[:n_queries]):
        ax = axes[idx]
        curves = calculate_cumulative_returns(runs)

        # 检测数据类型
        is_daily = curves and len(curves[0][1]) > 10
        has_timestamps = is_daily and curves and isinstance(curves[0][1][0], str)

        for sample_id, x_data, cumulative in curves:
            if has_timestamps:
                # 转换时间戳字符串为datetime
                dates = pd.to_datetime(x_data)
                ax.plot(dates, cumulative,
                    color=COLORS[sample_id % len(COLORS)],
                    label=f"Run {sample_id}",
                    linewidth=1.0, alpha=0.8)
            else:
                ax.plot(x_data, cumulative,
                    color=COLORS[sample_id % len(COLORS)],
                    label=f"Run {sample_id}",
                    linewidth=1.0 if is_daily else 1.5,
                    alpha=0.8)

        if has_timestamps:
            ax.xaxis.set_major_locator(mdates.YearLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

        ax.set_title(query_id, fontsize=10)
        ax.set_xlabel("Date" if has_timestamps else ("Day" if is_daily else "Year"), fontsize=8)
        ax.set_ylabel("Cumulative Return", fontsize=8)
        ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='both', labelsize=8)

        if idx == 0:
            ax.legend(fontsize=7, loc='upper left')

    for idx in range(n_queries, len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()

    output_file = output_dir / f"{level}.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {output_file}")


def extract_bench_id(result_dir: Path) -> str:
    """从结果目录路径提取bench_id"""
    # 路径格式: .../bench_20260131_191650/result_pass_5_.../
    parts = result_dir.parts
    for part in parts:
        if part.startswith("bench_"):
            return part
    return "unknown"


def main():
    parser = argparse.ArgumentParser(
        description="绘制多次运行回测结果的累积收益图"
    )
    parser.add_argument(
        "--result-dir",
        type=str,
        required=True,
        help="包含backtest_results.json的结果目录"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="输出目录，默认为 figures/multi_run_{bench_id}/"
    )
    parser.add_argument(
        "--queries-per-level",
        type=int,
        default=10,
        help="每个level选择的query数量 (默认: 10)"
    )

    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    bench_id = extract_bench_id(result_dir)

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(f"figures/multi_run_{bench_id}")

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"加载数据: {result_dir}")
    results = load_backtest_results(result_dir)
    print(f"  共 {len(results)} 条记录")

    print("按level和query分组...")
    grouped = group_by_query_and_level(results)

    print("过滤零交易query...")
    filtered = filter_zero_trade_queries(grouped)

    print(f"选择每个level的top {args.queries_per_level} query...")
    selected = select_top_queries(filtered, args.queries_per_level)

    print(f"绘制图表到: {output_dir}")
    for level in LEVELS:
        if level in selected:
            plot_level_figure(
                level,
                selected[level],
                output_dir,
                args.queries_per_level
            )
        else:
            print(f"  {level}: 没有数据，跳过")

    print("完成!")


if __name__ == "__main__":
    main()
