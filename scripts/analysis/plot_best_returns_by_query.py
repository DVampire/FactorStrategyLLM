#!/usr/bin/env python3
"""
按模型绘制最佳 Query 的多 Sample 收益对比图

- 6 个大图，每个大图对应 1 个模型
- 每个大图有 9 个子图，对应 9 个难度级别 (L1_easy, L1_medium, L1_hard, ...)
- 每个子图只画 BTCUSDT
- 每个子图选择该难度级别下平均 sharpe 最高的 query
- 该 query 的 5 个 sample 的日收益曲线画在一起，用同色系但有区分
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

# 设置绘图风格
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 150

# 难度级别
LEVELS = [
    'L1_easy', 'L1_medium', 'L1_hard',
    'L2_easy', 'L2_medium', 'L2_hard',
    'L3_easy', 'L3_medium', 'L3_hard',
]

from scripts.analysis.constants import get_model_color, get_model_display_name

# 5 个 sample 的不同颜色
SAMPLE_COLORS = [
    '#E74C3C',  # 红色
    '#3498DB',  # 蓝色
    '#2ECC71',  # 绿色
    '#F39C12',  # 橙色
    '#9B59B6',  # 紫色
]


def parse_args():
    parser = argparse.ArgumentParser(description='按模型绘制最佳 Query 的多 Sample 收益对比图')
    parser.add_argument('--result-file', '-r', type=str, required=True,
                        help='backtest_results.json 文件路径')
    parser.add_argument('--output-dir', '-o', type=str, required=True,
                        help='输出目录')
    parser.add_argument('--config-file', '-c', type=str, default=None,
                        help='benchmark_config.json 文件路径（用于获取回测日期）')
    parser.add_argument('--price-file', '-p', type=str, default=None,
                        help='BTC 价格文件路径')
    parser.add_argument('--date-range', type=str, nargs=2, default=None,
                        metavar=('START', 'END'),
                        help='日期范围，格式: 2025-01-01 2026-01-01')
    parser.add_argument('--show-quantiles', action='store_true',
                        help='除最佳sharpe外，还展示上四分位、中位数、下四分位的query')
    return parser.parse_args()


def normalize_model_name(model: str) -> str:
    """标准化模型名称，去除 openrouter/ 前缀"""
    if model.startswith('openrouter/'):
        model = model[len('openrouter/'):]
    return model


def load_buy_and_hold(config_file: str, price_file: str,
                      date_range: Optional[Tuple[str, str]] = None) -> Optional[List[float]]:
    """
    计算 buy-and-hold 策略的累积收益曲线。
    返回: 从1.0开始的每日累积收益列表
    """
    if not config_file or not price_file:
        return None

    config_path = Path(config_file)
    price_path = Path(price_file)

    if not config_path.exists() or not price_path.exists():
        return None

    # 日期范围：优先使用 date_range 参数，否则从 config 读取
    if date_range:
        start_date = pd.to_datetime(date_range[0]).date()
        end_date = pd.to_datetime(date_range[1]).date()
    else:
        with open(config_path, 'r') as f:
            config = json.load(f)
        start_ts = config.get('backtest', {}).get('start_ts', '2021-01-01')
        end_ts = config.get('backtest', {}).get('end_ts', '2026-01-01')
        start_date = pd.to_datetime(start_ts).date()
        end_date = pd.to_datetime(end_ts).date()

    # 读取价格数据
    prices = []
    with open(price_path, 'r') as f:
        for line in f:
            record = json.loads(line)
            ts = pd.to_datetime(record['timestamp']).date()
            if start_date <= ts < end_date:
                prices.append(record['close'])

    if not prices:
        return None

    # 计算累积收益 (从1.0开始)
    initial_price = prices[0]
    cumulative = [p / initial_price for p in prices]

    return cumulative


def get_level_from_query_id(query_id: str) -> Optional[str]:
    """从 query_id 提取 level，如 L1_easy_0 -> L1_easy"""
    match = re.match(r'(L\d+_\w+)_\d+', query_id)
    if match:
        return match.group(1)
    return None


def load_data(path: str) -> List[dict]:
    """加载 backtest_results.json"""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def group_data(data: List[dict]) -> Dict[str, Dict[str, Dict[str, List[dict]]]]:
    """
    按 model -> level -> query_id 分组数据
    返回: {model: {level: {query_id: [records]}}}
    """
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for record in data:
        model = normalize_model_name(record.get('model', ''))
        query_id = record.get('query_id', '')
        level = get_level_from_query_id(query_id)

        if model and level and query_id:
            grouped[model][level][query_id].append(record)

    return grouped


def calculate_query_avg_sharpe(records: List[dict], symbol: str = 'BTCUSDT') -> float:
    """计算一个 query 的所有 sample 在指定资产上的平均 sharpe"""
    sharpes = []
    for record in records:
        symbol_metrics = record.get('symbol_metrics') or {}
        if symbol_metrics and symbol in symbol_metrics:
            sr = symbol_metrics[symbol].get('sr') or symbol_metrics[symbol].get('sharpe')
            if sr is not None:
                sharpes.append(sr)

    return np.mean(sharpes) if sharpes else float('-inf')


def select_best_query(level_data: Dict[str, List[dict]], symbol: str = 'BTCUSDT') -> Tuple[str, List[dict]]:
    """
    选择该 level 下平均 sharpe 最高的 query
    返回: (query_id, records)
    """
    best_query_id = None
    best_sharpe = float('-inf')
    best_records = []

    for query_id, records in level_data.items():
        avg_sharpe = calculate_query_avg_sharpe(records, symbol)
        if avg_sharpe > best_sharpe:
            best_sharpe = avg_sharpe
            best_query_id = query_id
            best_records = records

    return best_query_id, best_records


def select_quantile_queries(
    level_data: Dict[str, List[dict]],
    symbol: str = 'BTCUSDT'
) -> Dict[str, Tuple[str, List[dict], float]]:
    """
    选择该 level 下不同分位数的 query
    返回: {quantile_name: (query_id, records, sharpe)}
    """
    # 计算所有 query 的 sharpe
    query_sharpes = []
    for query_id, records in level_data.items():
        avg_sharpe = calculate_query_avg_sharpe(records, symbol)
        if avg_sharpe > float('-inf'):
            query_sharpes.append((query_id, records, avg_sharpe))

    if not query_sharpes:
        return {}

    # 按 sharpe 排序
    query_sharpes.sort(key=lambda x: x[2])
    n = len(query_sharpes)

    result = {}
    # 最佳 (最大)
    result['best'] = query_sharpes[-1]
    # 上四分位 (75%)
    idx_75 = min(int(n * 0.75), n - 1)
    result['q75'] = query_sharpes[idx_75]
    # 中位数 (50%)
    idx_50 = n // 2
    result['q50'] = query_sharpes[idx_50]
    # 下四分位 (25%)
    idx_25 = max(int(n * 0.25), 0)
    result['q25'] = query_sharpes[idx_25]

    return result


def extract_cumulative_returns(
    record: dict,
    symbol: str = 'BTCUSDT',
    date_range: Optional[Tuple[str, str]] = None
) -> Tuple[List, List]:
    """
    从 record 中提取指定资产的累积收益曲线
    返回: (timestamps, values)
    """
    symbol_metrics = record.get('symbol_metrics') or {}
    if not symbol_metrics or symbol not in symbol_metrics:
        return [], []

    yearly_metrics = symbol_metrics[symbol].get('yearly_metrics', [])
    if not yearly_metrics:
        return [], []

    # 按年份排序
    yearly_metrics = sorted(yearly_metrics, key=lambda x: x.get('year', 0))

    all_values = []
    all_timestamps = []

    for ym in yearly_metrics:
        daily_values = ym.get('daily_values', [])
        daily_timestamps = ym.get('daily_timestamps', [])

        if daily_values:
            if not all_values:
                all_values = daily_values.copy()
                all_timestamps = daily_timestamps.copy() if daily_timestamps else []
            else:
                last_value = all_values[-1]
                for i, v in enumerate(daily_values[1:], 1):
                    all_values.append(last_value * v)
                    if daily_timestamps and i < len(daily_timestamps):
                        all_timestamps.append(daily_timestamps[i])

    # 日期范围筛选
    if date_range and all_timestamps:
        start_date = pd.to_datetime(date_range[0])
        end_date = pd.to_datetime(date_range[1])
        filtered_ts = []
        filtered_vals = []
        base_val = None
        for ts, val in zip(all_timestamps, all_values):
            ts_dt = pd.to_datetime(ts)
            if start_date <= ts_dt < end_date:
                if base_val is None:
                    base_val = val
                filtered_ts.append(ts)
                filtered_vals.append(val / base_val if base_val else val)
        return filtered_ts, filtered_vals

    return all_timestamps, all_values


def _extract_num_trades(record: dict, symbol: str = 'BTCUSDT',
                        date_range: Optional[Tuple[str, str]] = None) -> Optional[int]:
    """提取指定资产在日期范围内的交易数"""
    symbol_metrics = record.get('symbol_metrics') or {}
    if not symbol_metrics or symbol not in symbol_metrics:
        return None

    sm = symbol_metrics[symbol]

    if not date_range:
        return sm.get('num_trades')

    # 按年份筛选
    yearly_metrics = sm.get('yearly_metrics', [])
    if not yearly_metrics:
        return sm.get('num_trades')

    start_year = int(date_range[0][:4])
    end_year = int(date_range[1][:4])
    total = 0
    for ym in yearly_metrics:
        y = ym.get('year', 0)
        if start_year <= y < end_year:
            total += ym.get('num_trades', 0)
    return total if total > 0 else None


def _plot_single_query(
    ax,
    level: str,
    quantile_label: str,
    query_id: str,
    records: List[dict],
    sharpe: float,
    symbol: str,
    buy_and_hold: Optional[List[float]],
    date_range: Optional[Tuple[str, str]]
):
    """绘制单个 query 的多 sample 曲线到指定 ax"""
    has_data = False
    trade_counts = []
    for i, record in enumerate(sorted(records, key=lambda x: x.get('sample_id', 0))):
        sample_id = record.get('sample_id', i)
        timestamps, values = extract_cumulative_returns(record, symbol, date_range)

        if not values:
            continue

        has_data = True
        color = SAMPLE_COLORS[i % len(SAMPLE_COLORS)]
        days = list(range(len(values)))

        ax.plot(days, values, color=color, alpha=0.85, linewidth=1.5,
                label=f'S{sample_id}')

        nt = _extract_num_trades(record, symbol, date_range)
        if nt is not None:
            trade_counts.append(nt)

    if has_data:
        if buy_and_hold is not None:
            bh_days = list(range(len(buy_and_hold)))
            ax.plot(bh_days, buy_and_hold, color='gray', alpha=0.8,
                    linewidth=2.0, linestyle='--', label='B&H')

        # 标注交易数
        trades_str = ''
        if trade_counts:
            avg_trades = int(np.mean(trade_counts))
            trades_str = f', Trades={avg_trades}'

        ax.set_title(f'{level} {quantile_label} - {query_id} (SR={sharpe:.3f}{trades_str})', fontsize=10)
        ax.axhline(y=1.0, color='black', linestyle='-', alpha=0.3, linewidth=0.5)
        ax.set_xlabel('Day', fontsize=9)
        ax.set_ylabel('Cumulative Return', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc='upper left', ncol=3)
    else:
        ax.set_title(f'{level} {quantile_label} (No daily data)', fontsize=10)
        ax.text(0.5, 0.5, 'No daily data', ha='center', va='center', transform=ax.transAxes)


def plot_model_figure(
    model: str,
    model_data: Dict[str, Dict[str, List[dict]]],
    output_dir: Path,
    symbol: str = 'BTCUSDT',
    buy_and_hold: Optional[List[float]] = None,
    date_range: Optional[Tuple[str, str]] = None,
    show_quantiles: bool = False
):
    """绘制单个模型的大图"""
    display_name = get_model_display_name(model)

    # 创建 9 行 1 列子图 (show_quantiles 时每行4个子图)
    if show_quantiles:
        fig, axes = plt.subplots(9, 4, figsize=(28, 36))
        title_suffix = 'Quantile Query Returns'
    else:
        fig, axes = plt.subplots(9, 1, figsize=(14, 36))
        title_suffix = 'Best Query Returns'

    date_str = f' ({date_range[0]} to {date_range[1]})' if date_range else ''
    fig.suptitle(f'{display_name} - {title_suffix} by Level ({symbol}){date_str}',
                 fontsize=16, fontweight='bold')

    for idx, level in enumerate(LEVELS):
        if level not in model_data or not model_data[level]:
            if show_quantiles:
                for col in range(4):
                    axes[idx, col].set_title(f'{level} (No data)', fontsize=11)
                    axes[idx, col].text(0.5, 0.5, 'No data', ha='center', va='center',
                                        transform=axes[idx, col].transAxes)
            else:
                axes[idx].set_title(f'{level} (No data)', fontsize=11)
                axes[idx].text(0.5, 0.5, 'No data', ha='center', va='center',
                               transform=axes[idx].transAxes)
            continue

        if show_quantiles:
            # 分位数模式：绘制 best, q75, q50, q25
            quantile_data = select_quantile_queries(model_data[level], symbol)
            quantile_names = ['best', 'q75', 'q50', 'q25']
            quantile_labels = ['Best', 'Q75', 'Median', 'Q25']

            for col, (qname, qlabel) in enumerate(zip(quantile_names, quantile_labels)):
                ax = axes[idx, col]
                if qname not in quantile_data:
                    ax.set_title(f'{level} {qlabel} (No data)', fontsize=10)
                    ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
                    continue

                query_id, records, sharpe = quantile_data[qname]
                _plot_single_query(ax, level, qlabel, query_id, records, sharpe,
                                   symbol, buy_and_hold, date_range)
        else:
            # 原有模式：只绘制最佳 query
            ax = axes[idx]
            best_query_id, best_records = select_best_query(model_data[level], symbol)

            if not best_records:
                ax.set_title(f'{level} (No valid data)', fontsize=11)
                ax.text(0.5, 0.5, 'No valid data', ha='center', va='center', transform=ax.transAxes)
                continue

            avg_sharpe = calculate_query_avg_sharpe(best_records, symbol)
            _plot_single_query(ax, level, 'Best', best_query_id, best_records, avg_sharpe,
                               symbol, buy_and_hold, date_range)

    plt.tight_layout()

    # 保存
    output_file = output_dir / f'{model.replace("/", "_")}.png'
    plt.savefig(output_file, bbox_inches='tight')
    plt.close()
    print(f'保存: {output_file}')


def _reconstruct_records(flat_df, sm_df, ds_df):
    """从 DataFrames 重建 list[dict] 格式（含 symbol_metrics.yearly_metrics）"""
    # 预建 daily_series 索引
    ds_index = {}
    if ds_df is not None:
        for _, row in ds_df.iterrows():
            key = (row["query_id"], row["model"], row["sample_id"], row["symbol"])
            if key not in ds_index:
                ds_index[key] = []
            dv = row.get("daily_values")
            dt = row.get("daily_timestamps")
            # Parquet 返回 numpy.ndarray，需转回 list 以兼容原有代码
            if hasattr(dv, "tolist"):
                dv = dv.tolist()
            if hasattr(dt, "tolist"):
                dt = dt.tolist()
            ds_index[key].append({
                "year": row.get("year"),
                "daily_values": dv,
                "daily_timestamps": dt,
            })

    # 预建 symbol_metrics 索引
    sm_index = {}
    for _, row in sm_df.iterrows():
        key = (row["query_id"], row["model"], row["sample_id"])
        if key not in sm_index:
            sm_index[key] = {}
        sym_dict = {}
        for col in sm_df.columns:
            if col not in ("query_id", "model", "sample_id", "symbol"):
                sym_dict[col] = row[col]
        ds_key = (row["query_id"], row["model"], row["sample_id"], row["symbol"])
        sym_dict["yearly_metrics"] = ds_index.get(ds_key, [])
        sm_index[key][row["symbol"]] = sym_dict

    records = []
    for _, frow in flat_df.iterrows():
        key = (frow["query_id"], frow["model"], frow["sample_id"])
        rec = {
            "query_id": frow["query_id"],
            "model": frow["model"],
            "sample_id": frow["sample_id"],
            "symbol_metrics": sm_index.get(key, {}),
        }
        records.append(rec)
    return records


def run(data: "BacktestData", output_dir: str,
        config_file: str = None, price_file: str = None,
        date_range=None, show_quantiles: bool = False):
    """供 run_analysis.py 直接调用的入口。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not price_file:
        price_file = 'datasets/crypto/crypto_binance_price_1day/BTCUSDT.jsonl'

    buy_and_hold = None
    if config_file and Path(price_file).exists():
        print(f'加载 Buy & Hold 基准: {config_file}')
        buy_and_hold = load_buy_and_hold(config_file, price_file, date_range)
        if buy_and_hold:
            print(f'  Buy & Hold 数据点: {len(buy_and_hold)}')

    print("重建记录列表...")
    records = _reconstruct_records(data.flat, data.symbol_metrics, data.daily_series)
    print(f'共 {len(records)} 条记录')

    print('按 model -> level -> query 分组...')
    grouped = group_data(records)
    print(f'找到 {len(grouped)} 个模型')

    print(f'绘制图表到: {output_dir}')
    for model in grouped:
        plot_model_figure(
            model, grouped[model], output_dir,
            buy_and_hold=buy_and_hold,
            date_range=date_range,
            show_quantiles=show_quantiles
        )

    print('完成!')


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 自动推断 config 和 price 文件路径
    result_file = Path(args.result_file)
    config_file = args.config_file
    price_file = args.price_file

    if not config_file:
        # 从 result_file 路径推断 benchmark_config.json
        # 路径格式: .../bench_xxx/result_pass_xxx/backtest_results.json
        bench_dir = result_file.parent.parent
        config_path = bench_dir / 'benchmark_config.json'
        if config_path.exists():
            config_file = str(config_path)

    if not price_file:
        price_file = 'datasets/crypto/crypto_binance_price_1day/BTCUSDT.jsonl'

    # 加载 buy-and-hold 数据
    date_range = tuple(args.date_range) if args.date_range else None
    buy_and_hold = None
    if config_file and Path(price_file).exists():
        print(f'加载 Buy & Hold 基准: {config_file}')
        buy_and_hold = load_buy_and_hold(config_file, price_file, date_range)
        if buy_and_hold:
            print(f'  Buy & Hold 数据点: {len(buy_and_hold)}')

    print(f'加载数据: {args.result_file}')
    data = load_data(args.result_file)
    print(f'共 {len(data)} 条记录')

    print('按 model -> level -> query 分组...')
    grouped = group_data(data)
    print(f'找到 {len(grouped)} 个模型')

    print(f'绘制图表到: {output_dir}')
    for model in grouped:
        plot_model_figure(
            model, grouped[model], output_dir,
            buy_and_hold=buy_and_hold,
            date_range=date_range,
            show_quantiles=args.show_quantiles
        )

    print('完成!')


if __name__ == '__main__':
    main()
