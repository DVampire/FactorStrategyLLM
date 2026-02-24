#!/usr/bin/env python3
"""
将 backtest_results.json 转换为 3 个 Parquet 文件，存放在 JSON 同目录下：

1. backtest_flat.parquet — 顶层标量字段 + strategy_code, query_text
2. backtest_symbol_metrics.parquet — 展平的 symbol 级标量指标
3. backtest_daily_series.parquet — daily_values/daily_timestamps 时序数据

用法:
    python -m scripts.analysis.convert_to_parquet --data <backtest_results.json 路径>
"""

import argparse
import json
from pathlib import Path

import pandas as pd


# 顶层标量字段（不含 symbol_metrics / yearly_metrics 等嵌套结构）
FLAT_SCALAR_FIELDS = [
    "query_id", "model", "sample_id",
    "syntax_valid", "backtest_valid", "passed",
    "sharpe", "total_return", "annual_return", "max_drawdown",
    "win_rate", "sortino", "calmar", "volatility", "num_trades",
    "sr", "sor", "cr", "arr", "mdd", "vol", "dd",
    "execution_time_ms", "error", "error_type",
]

FLAT_TEXT_FIELDS = ["strategy_code", "query_text", "factor_codes"]

# symbol 级标量指标
SYMBOL_SCALAR_FIELDS = [
    "sharpe", "sr", "sortino", "sor",
    "win_rate", "volatility", "vol",
    "max_drawdown", "mdd", "total_return",
    "arr", "annual_return", "cr", "calmar", "num_trades",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="将 backtest_results.json 转换为 Parquet 文件"
    )
    parser.add_argument(
        "--data", "-d", type=str, required=True,
        help="backtest_results.json 文件路径",
    )
    return parser.parse_args()


def load_json(path: str) -> list[dict]:
    print(f"加载 JSON: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"  共 {len(data)} 条记录")
    return data


def build_flat_df(data: list[dict]) -> pd.DataFrame:
    """提取顶层标量字段 + 文本字段"""
    rows = []
    for rec in data:
        row = {}
        for field in FLAT_SCALAR_FIELDS:
            row[field] = rec.get(field)
        for field in FLAT_TEXT_FIELDS:
            val = rec.get(field)
            if isinstance(val, list):
                val = json.dumps(val, ensure_ascii=False)
            row[field] = val
        rows.append(row)
    return pd.DataFrame(rows)


def build_symbol_metrics_df(data: list[dict]) -> pd.DataFrame:
    """展平 symbol 级标量指标: 每条记录 x 每个 symbol = 一行"""
    rows = []
    for rec in data:
        qid = rec.get("query_id")
        model = rec.get("model")
        sid = rec.get("sample_id")
        sm = rec.get("symbol_metrics") or {}
        for symbol, metrics in sm.items():
            row = {"query_id": qid, "model": model, "sample_id": sid, "symbol": symbol}
            for field in SYMBOL_SCALAR_FIELDS:
                row[field] = metrics.get(field)
            rows.append(row)
    return pd.DataFrame(rows)


def build_daily_series_df(data: list[dict]) -> pd.DataFrame:
    """展平时序数据: 每条记录 x 每个 symbol x 每年 = 一行"""
    rows = []
    for rec in data:
        qid = rec.get("query_id")
        model = rec.get("model")
        sid = rec.get("sample_id")
        sm = rec.get("symbol_metrics") or {}
        for symbol, metrics in sm.items():
            yearly = metrics.get("yearly_metrics") or []
            for ym in yearly:
                row = {
                    "query_id": qid,
                    "model": model,
                    "sample_id": sid,
                    "symbol": symbol,
                    "year": ym.get("year"),
                    "daily_values": ym.get("daily_values"),
                    "daily_timestamps": ym.get("daily_timestamps"),
                }
                rows.append(row)
    return pd.DataFrame(rows)


def convert(json_path: str) -> Path:
    """执行转换，返回输出目录"""
    json_path = Path(json_path)
    output_dir = json_path.parent

    data = load_json(str(json_path))

    # 1. flat
    print("构建 backtest_flat ...")
    df_flat = build_flat_df(data)
    flat_path = output_dir / "backtest_flat.parquet"
    df_flat.to_parquet(flat_path, index=False)
    print(f"  保存: {flat_path}  ({len(df_flat)} 行)")

    # 2. symbol_metrics
    print("构建 backtest_symbol_metrics ...")
    df_sm = build_symbol_metrics_df(data)
    sm_path = output_dir / "backtest_symbol_metrics.parquet"
    df_sm.to_parquet(sm_path, index=False)
    print(f"  保存: {sm_path}  ({len(df_sm)} 行)")

    # 3. daily_series
    print("构建 backtest_daily_series ...")
    df_ds = build_daily_series_df(data)
    ds_path = output_dir / "backtest_daily_series.parquet"
    df_ds.to_parquet(ds_path, index=False)
    print(f"  保存: {ds_path}  ({len(df_ds)} 行)")

    return output_dir


def main():
    args = parse_args()
    convert(args.data)
    print("转换完成!")


if __name__ == "__main__":
    main()
