#!/usr/bin/env python3
"""
绘制对齐样本的核心金融指标折线图
支持单LLM / 多LLM模式

可视化方式：
- 横轴按所有模型的全局 mean 值排序（保持 query 对齐）
- 使用移动平均平滑解决波动问题
- 使用滑动窗口分位数带展示局部波动范围
"""

import argparse
import json
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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

from scripts.analysis.constants import get_model_color, get_model_display_name


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='绘制对齐样本的核心指标折线图')
    parser.add_argument('--data', '-d', type=str, required=True,
                        help='输入数据文件路径 (JSON格式) 或 bench 目录路径')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出目录路径')
    parser.add_argument('--prefix', '-p', type=str, default='aligned_samples',
                        help='输出文件前缀')
    parser.add_argument('--window', '-w', type=int, default=20,
                        help='移动平均窗口大小 (默认: 20)')
    parser.add_argument('--band', '-b', type=str, default='25,75',
                        help='分位数带范围，格式: "lower,upper" (默认: "25,75")')
    parser.add_argument('--show-raw', action='store_true',
                        help='显示原始线（默认隐藏）')
    parser.add_argument('--symbols', type=str, nargs='+', default=None,
                        help='指定要绘制的资产列表（默认全部）')
    parser.add_argument('--sort-by-sharpe', action='store_true',
                        help='所有子图统一按 sharpe 排序，不画红色均值线')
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


def compute_global_mean_order(
    data: list, metric: str, symbol: Optional[str] = None
) -> Tuple[List[str], Dict[str, float]]:
    """
    计算每个 query 的全局 mean（所有模型所有 sample 平均）并返回排序后的 query 列表

    Returns:
        sorted_query_ids: 按全局 mean 排序的 query_id 列表
        query_means: query_id -> mean 值的映射
    """
    query_values = defaultdict(list)

    for d in data:
        query_id = d.get('query_id')
        if not query_id:
            continue

        if symbol:
            symbol_metrics = d.get('symbol_metrics', {})
            if symbol in symbol_metrics:
                value = symbol_metrics[symbol].get(metric)
            else:
                continue
        else:
            value = d.get(metric)

        if value is not None:
            query_values[query_id].append(value)

    # 计算每个 query 的全局 mean
    query_means = {qid: np.mean(vals) for qid, vals in query_values.items()}

    # 按 mean 值排序
    sorted_query_ids = sorted(query_means.keys(), key=lambda x: query_means[x])

    return sorted_query_ids, query_means


def get_model_values_aligned(
    data: list,
    metric: str,
    sorted_query_ids: List[str],
    symbol: Optional[str] = None
) -> Dict[str, np.ndarray]:
    """
    按排序后的 query 顺序获取各模型的值
    同一 query 多 sample 取平均

    Returns:
        model_values: model -> 按排序顺序的值数组
    """
    # 先按 (query_id, model) 收集值
    query_model_values = defaultdict(lambda: defaultdict(list))

    for d in data:
        query_id = d.get('query_id')
        model = d.get('model')
        if not query_id or not model:
            continue

        if symbol:
            symbol_metrics = d.get('symbol_metrics', {})
            if symbol in symbol_metrics:
                value = symbol_metrics[symbol].get(metric)
            else:
                continue
        else:
            value = d.get(metric)

        if value is not None:
            query_model_values[query_id][model].append(value)

    # 获取所有模型
    all_models = set()
    for qid in query_model_values:
        all_models.update(query_model_values[qid].keys())

    # 按排序顺序构建每个模型的值数组
    model_values = {}
    for model in all_models:
        values = []
        for qid in sorted_query_ids:
            if qid in query_model_values and model in query_model_values[qid]:
                avg_val = np.mean(query_model_values[qid][model])
                values.append(avg_val)
            else:
                values.append(np.nan)
        model_values[model] = np.array(values)

    return model_values


def rolling_smooth(values: np.ndarray, window: int) -> np.ndarray:
    """
    移动平均平滑

    Args:
        values: 输入值数组
        window: 窗口大小

    Returns:
        平滑后的值数组
    """
    series = pd.Series(values)
    smoothed = series.rolling(window=window, min_periods=1, center=True).mean()
    return smoothed.values


def rolling_percentile_band(
    values: np.ndarray, window: int, lower_pct: float, upper_pct: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算滑动窗口内的分位数上下界

    Args:
        values: 输入值数组
        window: 窗口大小
        lower_pct: 下分位数 (0-100)
        upper_pct: 上分位数 (0-100)

    Returns:
        (lower_band, upper_band): 下界和上界数组
    """
    series = pd.Series(values)
    lower_band = series.rolling(
        window=window, min_periods=1, center=True
    ).quantile(lower_pct / 100.0)
    upper_band = series.rolling(
        window=window, min_periods=1, center=True
    ).quantile(upper_pct / 100.0)
    return lower_band.values, upper_band.values


def plot_aligned_lines(
    model_values: Dict[str, np.ndarray],
    ax: plt.Axes,
    metric: str,
    window: int,
    lower_pct: float,
    upper_pct: float,
    show_raw: bool = False,
    title_suffix: str = "",
    no_mean_line: bool = False,
    sorted_by_sharpe: bool = False
):
    """
    绘制对齐折线图：原始浅色 + 平滑实线 + 分位数带阴影 + 红色均值线

    Args:
        model_values: 模型 -> 值数组的映射
        ax: matplotlib axes
        metric: 指标名称
        window: 平滑窗口大小
        lower_pct: 分位数带下界百分比
        upper_pct: 分位数带上界百分比
        show_raw: 是否显示原始线
        title_suffix: 标题后缀
        no_mean_line: 是否隐藏红色均值线
    """
    # 收集所有模型的值用于计算均值
    all_values_list = []

    for model, values in model_values.items():
        if len(values) == 0 or np.all(np.isnan(values)):
            continue

        x = np.arange(len(values))
        color = get_model_color(model)
        display_name = get_model_display_name(model)

        # 绘制原始线（浅色）
        if show_raw:
            ax.plot(x, values, linewidth=0.5, color=color,
                    alpha=0.3, linestyle='-')

        # 计算并绘制平滑线
        smoothed = rolling_smooth(values, window)
        ax.plot(x, smoothed, linewidth=1.5, color=color,
                label=display_name, alpha=0.9)

        # 计算并绘制分位数带
        lower_band, upper_band = rolling_percentile_band(
            values, window, lower_pct, upper_pct
        )
        ax.fill_between(x, lower_band, upper_band, color=color, alpha=0.15)

        all_values_list.append(values)

    # 绘制所有模型的均值线（红色虚线）
    if all_values_list and not no_mean_line:
        stacked = np.vstack(all_values_list)
        mean_values = np.nanmean(stacked, axis=0)
        smoothed_mean = rolling_smooth(mean_values, window)
        x = np.arange(len(smoothed_mean))
        ax.plot(x, smoothed_mean, linewidth=2.5, color='red',
                linestyle='--', label='All Models', alpha=0.9, zorder=10)

    # 设置标题和标签
    title = METRIC_LABELS.get(metric, metric)
    if sorted_by_sharpe:
        title = f"{title} (sorted by Sharpe)"
    if title_suffix:
        title = f"{title} - {title_suffix}"
    ax.set_title(title, fontsize=11)
    xlabel = 'Query (sorted by Sharpe)' if sorted_by_sharpe else 'Query (sorted by global mean)'
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(metric, fontsize=10)
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)


def plot_multi_llm_aligned(
    data: list,
    output_dir: str,
    prefix: str,
    window: int,
    lower_pct: float,
    upper_pct: float,
    show_raw: bool,
    sort_by_sharpe: bool = False
):
    """绘制多LLM对齐折线图"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    # sort_by_sharpe 模式：预先按 sharpe 排序，所有子图共用
    sharpe_order = None
    if sort_by_sharpe:
        sharpe_order, _ = compute_global_mean_order(data, 'sharpe')

    for idx, metric in enumerate(CORE_METRICS):
        if sort_by_sharpe:
            sorted_query_ids = sharpe_order
        else:
            sorted_query_ids, _ = compute_global_mean_order(data, metric)
        model_values = get_model_values_aligned(data, metric, sorted_query_ids)
        # sharpe 子图保留均值线，其他子图在 sort_by_sharpe 模式下隐藏
        no_mean = sort_by_sharpe and metric != 'sharpe'
        plot_aligned_lines(
            model_values, axes[idx], metric,
            window, lower_pct, upper_pct, show_raw,
            no_mean_line=no_mean,
            sorted_by_sharpe=sort_by_sharpe
        )

    plt.tight_layout()
    output_path = os.path.join(output_dir, f'{prefix}_aligned.png')
    plt.savefig(output_path)
    plt.close()
    print(f"保存: {output_path}")


def plot_by_symbol_aligned(
    data: list,
    symbol: str,
    output_dir: str,
    prefix: str,
    window: int,
    lower_pct: float,
    upper_pct: float,
    show_raw: bool,
    sort_by_sharpe: bool = False
):
    """绘制单个资产的对齐折线图"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    sharpe_order = None
    if sort_by_sharpe:
        sharpe_order, _ = compute_global_mean_order(data, 'sharpe', symbol)

    for idx, metric in enumerate(CORE_METRICS):
        if sort_by_sharpe:
            sorted_query_ids = sharpe_order
        else:
            sorted_query_ids, _ = compute_global_mean_order(data, metric, symbol)
        if not sorted_query_ids:
            axes[idx].set_title(f'{METRIC_LABELS[metric]} - {symbol} (no data)')
            continue
        model_values = get_model_values_aligned(
            data, metric, sorted_query_ids, symbol
        )
        if model_values:
            no_mean = sort_by_sharpe and metric != 'sharpe'
            plot_aligned_lines(
                model_values, axes[idx], metric,
                window, lower_pct, upper_pct, show_raw, symbol,
                no_mean_line=no_mean,
                sorted_by_sharpe=sort_by_sharpe
            )
        else:
            axes[idx].set_title(f'{METRIC_LABELS[metric]} - {symbol} (no data)')

    plt.tight_layout()
    output_path = os.path.join(output_dir, f'{prefix}_{symbol}.png')
    plt.savefig(output_path)
    plt.close()
    print(f"保存: {output_path}")


def _reconstruct_records(flat_df, sm_df):
    """从 flat + symbol_metrics DataFrames 重建 list[dict] 格式（仅含绘图所需字段）"""
    # 过滤有效回测
    valid = flat_df[flat_df["backtest_valid"] == True]
    keys = valid[["query_id", "model", "sample_id"]].values.tolist()

    # 预建 symbol_metrics 索引: (query_id, model, sample_id) -> {symbol: {metric: val}}
    sm_index = {}
    for _, row in sm_df.iterrows():
        key = (row["query_id"], row["model"], row["sample_id"])
        if key not in sm_index:
            sm_index[key] = {}
        sym_dict = {}
        for col in sm_df.columns:
            if col not in ("query_id", "model", "sample_id", "symbol"):
                sym_dict[col] = row[col]
        sm_index[key][row["symbol"]] = sym_dict

    records = []
    for qid, model, sid in keys:
        rec = {
            "query_id": qid,
            "model": model,
            "sample_id": sid,
            "backtest_valid": True,
            "symbol_metrics": sm_index.get((qid, model, sid), {}),
        }
        # 复制顶层标量指标
        row_mask = (
            (valid["query_id"] == qid)
            & (valid["model"] == model)
            & (valid["sample_id"] == sid)
        )
        matched = valid[row_mask]
        if not matched.empty:
            row_data = matched.iloc[0]
            for col in CORE_METRICS:
                if col in valid.columns:
                    rec[col] = row_data[col]
        records.append(rec)
    return records


def run(data: "BacktestData", output_dir: str, prefix: str = "aligned",
        window: int = 20, band: str = "25,75", show_raw: bool = False,
        symbols: list = None, sort_by_sharpe: bool = False):
    """供 run_analysis.py 直接调用的入口。"""
    import os

    band_parts = band.split(",")
    lower_pct = float(band_parts[0])
    upper_pct = float(band_parts[1])

    os.makedirs(output_dir, exist_ok=True)

    print("重建记录列表...")
    records = _reconstruct_records(data.flat, data.symbol_metrics)
    print(f"有效数据量: {len(records)}")

    is_multi_llm, models = detect_mode(records)
    all_symbols = detect_symbols(records)
    target_symbols = symbols if symbols else all_symbols

    print(f"模式: {'多LLM' if is_multi_llm else '单LLM'}, 模型数: {len(models)}")
    print(f"资产: {target_symbols if target_symbols else '无'}")
    if sort_by_sharpe:
        print("排序模式: 统一按 sharpe 排序")

    print("\n生成图表...")
    if is_multi_llm:
        plot_multi_llm_aligned(
            records, output_dir, prefix, window, lower_pct, upper_pct,
            show_raw, sort_by_sharpe=sort_by_sharpe
        )
        if target_symbols:
            print("\n按资产生成图表...")
            for symbol in target_symbols:
                plot_by_symbol_aligned(
                    records, symbol, output_dir, prefix,
                    window, lower_pct, upper_pct, show_raw,
                    sort_by_sharpe=sort_by_sharpe
                )

    print(f"\n完成! 输出目录: {output_dir}")


def main():
    """主函数"""
    args = parse_args()
    data_path = resolve_data_path(args.data)

    # 解析分位数带参数
    band_parts = args.band.split(',')
    lower_pct = float(band_parts[0])
    upper_pct = float(band_parts[1])

    # 设置输出目录
    if args.output:
        output_dir = args.output
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = os.path.join('figures', 'aligned_plots', timestamp)
    os.makedirs(output_dir, exist_ok=True)

    print(f"加载数据: {data_path}")
    data = load_data(data_path)
    print(f"原始数据量: {len(data)}")

    data = filter_valid_data(data)
    print(f"有效数据量: {len(data)}")

    is_multi_llm, models = detect_mode(data)
    all_symbols = detect_symbols(data)
    target_symbols = args.symbols if args.symbols else all_symbols

    print(f"模式: {'多LLM' if is_multi_llm else '单LLM'}, 模型数: {len(models)}")
    print(f"资产: {target_symbols if target_symbols else '无'}")
    print(f"平滑窗口: {args.window}, 分位数带: {lower_pct}-{upper_pct}%")
    if args.sort_by_sharpe:
        print("排序模式: 统一按 sharpe 排序")

    print("\n生成图表...")

    if is_multi_llm:
        plot_multi_llm_aligned(
            data, output_dir, args.prefix,
            args.window, lower_pct, upper_pct, args.show_raw,
            sort_by_sharpe=args.sort_by_sharpe
        )
        if target_symbols:
            print("\n按资产生成图表...")
            for symbol in target_symbols:
                plot_by_symbol_aligned(
                    data, symbol, output_dir, args.prefix,
                    args.window, lower_pct, upper_pct, args.show_raw,
                    sort_by_sharpe=args.sort_by_sharpe
                )

    print(f"\n完成! 输出目录: {output_dir}")


if __name__ == '__main__':
    main()
