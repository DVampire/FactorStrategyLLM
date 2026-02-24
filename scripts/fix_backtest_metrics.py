"""修复回测结果中的年化收益率和 Calmar 比率计算问题。

问题：旧版本对每年独立计算年化收益率后算术平均，导致短期高收益被放大。
修复：使用复合收益 + 实际交易天数重新计算年化收益率。

用法：
    uv run python scripts/fix_backtest_metrics.py <backtest_results.json>
    uv run python scripts/fix_backtest_metrics.py <backtest_results.json> --dry-run
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


# 每年的交易天数（加密货币 365 天，传统市场 252 天）
TRADING_DAYS_PER_YEAR = 252


def estimate_num_days(year: int, start_ts: str, end_ts: str) -> int:
    """根据年份和回测时间范围估算交易天数。

    由于旧数据没有 num_days，我们假设每年都是完整的 252 天。
    如果是首尾年份，可能会有偏差，但影响不大。
    """
    return TRADING_DAYS_PER_YEAR


def fix_yearly_aggregation(yearly_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """使用新方法重新聚合年度指标。"""
    if not yearly_results:
        return {}

    # 可以直接平均的指标
    avg_keys = ['sharpe', 'sr', 'sortino', 'sor', 'win_rate', 'volatility', 'vol', 'max_drawdown', 'mdd', 'dd']

    result = {}

    # 1. 直接平均的指标
    for key in avg_keys:
        values = [r.get(key) for r in yearly_results if r.get(key) is not None]
        if values:
            result[key] = float(np.mean(values))

    # 2. 总收益率：复合计算
    total_returns = [r.get('total_return') for r in yearly_results if r.get('total_return') is not None]
    if total_returns:
        compound_return = np.prod([1 + r for r in total_returns]) - 1
        result['total_return'] = float(compound_return)

    # 3. 年化收益率：基于复合总收益和实际交易天数
    if total_returns:
        total_days = sum(r.get('num_days', TRADING_DAYS_PER_YEAR) for r in yearly_results)
        if total_days > 0:
            compound_return = result.get('total_return', 0)
            annual_return = (1 + compound_return) ** (TRADING_DAYS_PER_YEAR / total_days) - 1
            result['arr'] = float(annual_return)
            result['annual_return'] = float(annual_return)

    # 4. Calmar：重新计算
    arr_val = result.get('arr', 0)
    mdd_val = result.get('mdd', 0)
    if mdd_val != 0:
        calmar = arr_val / abs(mdd_val)
        result['cr'] = float(calmar)
        result['calmar'] = float(calmar)

    return result


def fix_symbol_aggregation(symbol_data_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """使用新方法重新聚合跨币种指标。

    每个币种已经有正确的 total_return 和 arr，这里只需要取平均。
    """
    if not symbol_data_list:
        return {}

    result = {}

    # 可以直接平均的指标（包括已修复的 arr）
    avg_keys = ['sharpe', 'sr', 'sortino', 'sor', 'win_rate', 'volatility', 'vol',
                'total_return', 'arr', 'annual_return']
    for key in avg_keys:
        values = [d.get(key) for d in symbol_data_list if d.get(key) is not None]
        if values:
            result[key] = float(np.mean(values))

    # 最大回撤：平均
    mdd_values = [d.get('mdd') or d.get('max_drawdown') for d in symbol_data_list
                  if (d.get('mdd') or d.get('max_drawdown')) is not None]
    if mdd_values:
        result['mdd'] = float(np.mean(mdd_values))
        result['max_drawdown'] = result['mdd']

    # Calmar：基于平均后的 arr 和 mdd 重新计算
    arr_val = result.get('arr', 0)
    mdd_val = result.get('mdd', 0)
    if mdd_val != 0:
        result['cr'] = float(arr_val / abs(mdd_val))
        result['calmar'] = result['cr']

    # num_trades
    trades = [d.get('num_trades') for d in symbol_data_list if d.get('num_trades') is not None]
    if trades:
        result['num_trades'] = int(np.sum(trades))

    return result


def fix_single_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """修复单个回测结果。"""
    if not result.get('backtest_valid'):
        return result

    symbol_metrics = result.get('symbol_metrics', {})
    if not symbol_metrics:
        return result

    # 1. 修复每个币种的聚合指标
    fixed_symbol_data = []
    for symbol, data in symbol_metrics.items():
        yearly_metrics = data.get('yearly_metrics', [])
        if yearly_metrics:
            # 重新聚合年度指标
            fixed_agg = fix_yearly_aggregation(yearly_metrics)
            # 更新币种数据
            data.update(fixed_agg)
            # 保留 num_trades
            if 'num_trades' not in fixed_agg:
                trades = [y.get('num_trades', 0) for y in yearly_metrics]
                data['num_trades'] = int(np.mean(trades)) if trades else 0

        fixed_symbol_data.append(data)

    # 2. 修复跨币种聚合
    final_agg = fix_symbol_aggregation(fixed_symbol_data)

    # 3. 更新顶层指标
    result.update(final_agg)

    return result


def fix_backtest_results(input_path: Path, dry_run: bool = False) -> None:
    """修复回测结果文件。"""
    print(f"读取文件: {input_path}")

    with open(input_path, 'r') as f:
        results = json.load(f)

    if not results:
        print("文件为空，跳过")
        return

    print(f"共 {len(results)} 条结果")

    fixed_count = 0
    for i, result in enumerate(results):
        if not result.get('backtest_valid'):
            continue

        old_arr = result.get('arr')
        old_cr = result.get('cr')

        fixed = fix_single_result(result)
        results[i] = fixed

        new_arr = fixed.get('arr')
        new_cr = fixed.get('cr')

        if old_arr != new_arr:
            fixed_count += 1
            query_id = result.get('query_id', 'unknown')
            print(f"  [{query_id}] arr: {old_arr:.2%} -> {new_arr:.2%}, cr: {old_cr:.2f} -> {new_cr:.2f}")

    print(f"\n修复了 {fixed_count} 条结果")

    if dry_run:
        print("\n[DRY RUN] 未保存更改")
    else:
        # 备份原文件
        backup_path = input_path.with_suffix('.json.bak')
        if not backup_path.exists():
            import shutil
            shutil.copy(input_path, backup_path)
            print(f"已备份原文件到: {backup_path}")

        # 保存修复后的结果
        with open(input_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"已保存修复后的结果到: {input_path}")


def main():
    parser = argparse.ArgumentParser(description='修复回测结果中的年化收益率计算')
    parser.add_argument('input', type=Path, help='回测结果 JSON 文件路径')
    parser.add_argument('--dry-run', action='store_true', help='只显示修改，不保存')

    args = parser.parse_args()

    if not args.input.exists():
        print(f"错误: 文件不存在 {args.input}")
        return

    fix_backtest_results(args.input, args.dry_run)


if __name__ == '__main__':
    main()
