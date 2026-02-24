#!/usr/bin/env python3
"""
统一的回测数据加载模块。

优先读取 Parquet 文件，不存在则 fallback 到 JSON 并自动转换。
"""

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class BacktestData:
    """回测数据容器"""
    flat: pd.DataFrame                          # 顶层标量
    symbol_metrics: pd.DataFrame                # symbol 级标量
    daily_series: pd.DataFrame | None = None    # 时序数据（按需加载）
    raw_data: list[dict] | None = None          # 原始数据（兼容，默认 None）


def load_backtest_data(json_path: str, need_daily: bool = False) -> BacktestData:
    """
    加载回测数据。优先读 Parquet，不存在则 fallback 到 JSON 并自动转换。

    Args:
        json_path: backtest_results.json 的路径
        need_daily: 是否加载 daily_series（时序数据较大，按需加载）
    """
    json_path = Path(json_path)
    parquet_dir = json_path.parent

    flat_path = parquet_dir / "backtest_flat.parquet"
    sm_path = parquet_dir / "backtest_symbol_metrics.parquet"
    ds_path = parquet_dir / "backtest_daily_series.parquet"

    # 检查 parquet 是否存在
    has_parquet = flat_path.exists() and sm_path.exists()
    if need_daily:
        has_parquet = has_parquet and ds_path.exists()

    if not has_parquet:
        print("Parquet 文件不存在，从 JSON 自动转换...")
        from scripts.analysis.convert_to_parquet import convert
        convert(str(json_path))

    # 读取 parquet
    print(f"读取 {flat_path} ...")
    flat = pd.read_parquet(flat_path)

    print(f"读取 {sm_path} ...")
    symbol_metrics = pd.read_parquet(sm_path)

    daily_series = None
    if need_daily:
        print(f"读取 {ds_path} ...")
        daily_series = pd.read_parquet(ds_path)

    return BacktestData(
        flat=flat,
        symbol_metrics=symbol_metrics,
        daily_series=daily_series,
    )
