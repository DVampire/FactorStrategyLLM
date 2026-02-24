#!/usr/bin/env python3
"""
分析流程整合脚本

整合多个分析脚本，依次运行并将结果存储到 result 目录下的 analysis 子目录。

优化：通过 Parquet 缓存 + 函数直接调用，避免每个脚本重复读取 7GB JSON。

步骤：
1. generate_query_metrics_table — 生成 query 级别的指标表
2. plot_samples_aligned — 生成对齐的样本折线图
3. plot_model_comparison — 模型整体比较（雷达图+柱状图）
4. plot_level_comparison — 按难度级别比较（分组柱状图+热力图）
5. plot_symbol_comparison — 按资产比较（分组柱状图+箱线图）
6. plot_best_returns_by_query — 按模型绘制最佳 Query 的多 Sample 收益对比图
7. analyze_core_metrics — 核心金融指标分析（含按模型分别绘制的柱状图）
"""

import argparse
import sys
import traceback
from pathlib import Path

from scripts.analysis.data_loader import load_backtest_data
from scripts.analysis import (
    generate_query_metrics_table,
    plot_samples_aligned,
    plot_model_comparison,
    plot_level_comparison,
    plot_symbol_comparison,
    plot_best_returns_by_query,
    analyze_core_metrics,
)


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='运行所有分析脚本')
    parser.add_argument('--result-dir', '-r', type=str, required=True,
                        help='result_pass_xxx 目录路径')
    return parser.parse_args()


def run_step(name: str, func, *args, **kwargs) -> bool:
    """运行单个分析步骤并捕获异常"""
    print(f"\n{'='*60}")
    print(f"运行: {name}")
    print('='*60)
    try:
        func(*args, **kwargs)
        return True
    except Exception:
        traceback.print_exc()
        print(f"错误: {name} 失败")
        return False


def main():
    args = parse_args()

    result_dir = Path(args.result_dir)
    if not result_dir.exists():
        print(f"错误: 目录不存在: {result_dir}")
        sys.exit(1)

    backtest_file = result_dir / 'backtest_results.json'
    if not backtest_file.exists():
        print(f"错误: 找不到 backtest_results.json: {backtest_file}")
        sys.exit(1)

    # 创建 analysis 输出目录
    analysis_dir = result_dir / 'analysis'
    analysis_dir.mkdir(exist_ok=True)

    print(f"结果目录: {result_dir}")
    print(f"分析输出目录: {analysis_dir}")

    # 一次性加载数据（优先 Parquet，不存在则自动从 JSON 转换）
    print(f"\n加载数据: {backtest_file}")
    data = load_backtest_data(str(backtest_file), need_daily=True)
    print(f"数据加载完成: flat={len(data.flat)} 行, "
          f"symbol_metrics={len(data.symbol_metrics)} 行, "
          f"daily_series={len(data.daily_series) if data.daily_series is not None else 0} 行")

    # 获取 result_name（用于文件命名）
    result_name = result_dir.name

    success_count = 0
    total_count = 7
    summary = None

    # 1. generate_query_metrics_table
    def step1():
        nonlocal summary
        summary = generate_query_metrics_table.run(data, str(analysis_dir), result_name)
    if run_step('generate_query_metrics_table', step1):
        success_count += 1

    # 2. plot_samples_aligned
    if run_step('plot_samples_aligned',
                plot_samples_aligned.run, data, str(analysis_dir), prefix='aligned',
                sort_by_sharpe=True):
        success_count += 1

    # 3/4/5 使用 summary dict（小数据）
    if summary is None:
        print("警告: summary 为空，跳过模型/级别/资产比较图表")
    else:
        # 3. plot_model_comparison
        if run_step('plot_model_comparison',
                    plot_model_comparison.run, summary, str(analysis_dir)):
            success_count += 1

        # 4. plot_level_comparison
        if run_step('plot_level_comparison',
                    plot_level_comparison.run, summary, str(analysis_dir)):
            success_count += 1

        # 5. plot_symbol_comparison
        if run_step('plot_symbol_comparison',
                    plot_symbol_comparison.run, summary, str(analysis_dir)):
            success_count += 1

    # 6. plot_best_returns_by_query
    best_returns_dir = analysis_dir / 'best_returns'
    # 自动推断 config 文件路径
    bench_dir = result_dir.parent
    config_file = bench_dir / 'benchmark_config.json'
    config_str = str(config_file) if config_file.exists() else None
    if run_step('plot_best_returns_by_query',
                plot_best_returns_by_query.run,
                data, str(best_returns_dir), config_file=config_str):
        success_count += 1

    # 7. analyze_core_metrics
    if run_step('analyze_core_metrics',
                analyze_core_metrics.run, data, str(analysis_dir), prefix='core_metrics'):
        success_count += 1

    # 总结
    print(f"\n{'='*60}")
    print("分析完成!")
    print('='*60)
    print(f"成功: {success_count}/{total_count}")
    print(f"输出目录: {analysis_dir}")

    # 列出生成的文件
    print("\n生成的文件:")
    for f in sorted(analysis_dir.iterdir()):
        print(f"  - {f.name}")

    if success_count < total_count:
        sys.exit(1)


if __name__ == '__main__':
    main()
