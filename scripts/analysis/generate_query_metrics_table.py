#!/usr/bin/env python3
"""
Generate multi-dimensional metrics table for each query.

For each query, generates a table showing backtest performance across models and assets,
with mean±std from 5 runs.

Also generates a summary file with aggregated metrics by:
- Fine-grained level (e.g., L1_easy, L1_medium, L1_hard)
- Level (L1, L2, L3)
- Overall average
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


# Constants
METRICS = ["arr", "sr", "mdd", "cr", "sor", "vol"]
LEVELS = ["L1", "L2", "L3"]
DIFFICULTIES = ["easy", "medium", "hard"]
SYMBOLS = ["BTCUSDT", "ETHUSDT", "AAPL", "GOOGL", "MSFT", "NVDA", "TSLA"]
MODELS = [
    "openrouter/claude-sonnet-4.5",
    "openrouter/deepseek-v3.2",
    "openrouter/gemini-3-flash-preview",
    "openrouter/gemini-3-pro-preview",
    "openrouter/gpt-5.2",
    "openrouter/grok-4.1-fast",
]
MODEL_DISPLAY_NAMES = {
    "openrouter/claude-sonnet-4.5": "claude-sonnet-4.5",
    "openrouter/deepseek-v3.2": "deepseek-v3.2",
    "openrouter/gemini-3-flash-preview": "gemini-3-flash-preview",
    "openrouter/gemini-3-pro-preview": "gemini-3-pro-preview",
    "openrouter/gpt-5.2": "gpt-5.2",
    "openrouter/grok-4.1-fast": "grok-4.1-fast",
}


def parse_query_id(query_id: str) -> tuple[str, str, int] | None:
    """Parse query_id into (level, difficulty, index)."""
    match = re.match(r"(L\d+)_(\w+)_(\d+)", query_id)
    if match:
        return match.group(1), match.group(2), int(match.group(3))
    return None


def get_result_name(result_file: str) -> str:
    """Extract result name from file path."""
    path = Path(result_file)
    parent = path.parent.name
    if parent and parent != ".":
        return parent
    return path.stem


def load_data(result_file: str) -> list[dict]:
    """Load backtest results from JSON file."""
    with open(result_file, "r") as f:
        return json.load(f)


def group_by_query(data: list[dict]) -> dict[str, list[dict]]:
    """Group records by query_id."""
    grouped = defaultdict(list)
    for record in data:
        grouped[record["query_id"]].append(record)
    return grouped


def compute_stats(values: list[float]) -> dict[str, float]:
    """Compute mean and std for a list of values."""
    arr = np.array(values)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),  # population std for consistency
    }


def compute_pooled_std(stds: list[float]) -> float:
    """
    Compute pooled standard deviation.
    For equal sample sizes: pooled_std = sqrt(mean(std_i^2))
    """
    return float(np.sqrt(np.mean([s**2 for s in stds])))


def process_query(records: list[dict]) -> dict:
    """
    Process all records for a single query.
    Returns metrics organized by model -> symbol -> metric -> {mean, std}
    """
    # Group by model
    by_model = defaultdict(list)
    for record in records:
        by_model[record["model"]].append(record)

    result = {}

    for model in MODELS:
        model_records = by_model.get(model, [])
        if not model_records:
            continue

        display_name = MODEL_DISPLAY_NAMES[model]
        result[display_name] = {}

        # Group by symbol within this model
        symbol_values = defaultdict(lambda: defaultdict(list))

        for record in model_records:
            symbol_metrics = record.get("symbol_metrics")
            if not symbol_metrics:
                continue
            for symbol in SYMBOLS:
                if symbol in symbol_metrics:
                    sm = symbol_metrics[symbol]
                    for metric in METRICS:
                        if metric in sm and sm[metric] is not None:
                            symbol_values[symbol][metric].append(sm[metric])

        # Compute stats for each symbol
        symbol_stats = {}
        for symbol in SYMBOLS:
            if symbol in symbol_values:
                symbol_stats[symbol] = {}
                for metric in METRICS:
                    values = symbol_values[symbol][metric]
                    if values:
                        symbol_stats[symbol][metric] = compute_stats(values)

        result[display_name].update(symbol_stats)

        # Compute AVG across all symbols
        avg_stats = {}
        for metric in METRICS:
            means = []
            stds = []
            for symbol in SYMBOLS:
                if symbol in symbol_stats and metric in symbol_stats[symbol]:
                    means.append(symbol_stats[symbol][metric]["mean"])
                    stds.append(symbol_stats[symbol][metric]["std"])

            if means:
                avg_stats[metric] = {
                    "mean": float(np.mean(means)),
                    "std_pooled": compute_pooled_std(stds),
                }

        result[display_name]["AVG"] = avg_stats

    return result


def aggregate_query_metrics(query_metrics: dict) -> dict:
    """
    Aggregate metrics across queries by different groupings.

    Returns dict with keys:
    - by_fine_grained: L1_easy, L1_medium, L1_hard, L2_easy, ...
    - by_level: L1, L2, L3
    - overall: all queries
    """
    # Group query_ids by fine-grained level and by level
    fine_grained_groups = defaultdict(list)
    level_groups = defaultdict(list)
    all_queries = []

    for query_id in query_metrics.keys():
        parsed = parse_query_id(query_id)
        if parsed:
            level, difficulty, _ = parsed
            fine_grained_key = f"{level}_{difficulty}"
            fine_grained_groups[fine_grained_key].append(query_id)
            level_groups[level].append(query_id)
            all_queries.append(query_id)

    result = {
        "by_fine_grained": {},
        "by_level": {},
        "overall": {},
    }

    # Aggregate by fine-grained level
    for fg_key in sorted(fine_grained_groups.keys()):
        query_ids = fine_grained_groups[fg_key]
        result["by_fine_grained"][fg_key] = _aggregate_queries(
            query_metrics, query_ids
        )

    # Aggregate by level
    for level in LEVELS:
        if level in level_groups:
            result["by_level"][level] = _aggregate_queries(
                query_metrics, level_groups[level]
            )

    # Overall aggregate
    if all_queries:
        result["overall"] = _aggregate_queries(query_metrics, all_queries)

    return result


def _aggregate_queries(query_metrics: dict, query_ids: list[str]) -> dict:
    """
    Aggregate metrics for a list of query_ids.

    For each model and symbol, compute mean of means and pooled std across queries.
    """
    # Collect all values: model -> symbol -> metric -> list of (mean, std)
    collected = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for qid in query_ids:
        if qid not in query_metrics:
            continue
        qdata = query_metrics[qid]
        for model, model_data in qdata.items():
            for symbol, symbol_data in model_data.items():
                if isinstance(symbol_data, dict):
                    for metric in METRICS:
                        if metric in symbol_data:
                            val = symbol_data[metric]
                            if isinstance(val, dict) and "mean" in val:
                                collected[model][symbol][metric].append(val)

    result = {}
    for model in collected:
        result[model] = {}
        for symbol in collected[model]:
            result[model][symbol] = {}
            for metric in METRICS:
                vals = collected[model][symbol][metric]
                if vals:
                    means = [v["mean"] for v in vals]
                    # Use std or std_pooled depending on what's available
                    stds = [v.get("std", v.get("std_pooled", 0)) for v in vals]
                    result[model][symbol][metric] = {
                        "mean": float(np.mean(means)),
                        "std": float(np.std(means, ddof=0)),
                        "n_queries": len(vals),
                    }

    return result


def process_query_from_df(df_query: "pd.DataFrame") -> dict:
    """
    DataFrame 版本的 process_query。
    df_query: symbol_metrics DataFrame 中属于某个 query_id 的子集，
              列包含 model, symbol, sample_id 以及各指标。
    """
    result = {}

    for model in MODELS:
        df_model = df_query[df_query["model"] == model]
        if df_model.empty:
            continue

        display_name = MODEL_DISPLAY_NAMES[model]
        result[display_name] = {}

        symbol_stats = {}
        for symbol in SYMBOLS:
            df_sym = df_model[df_model["symbol"] == symbol]
            if df_sym.empty:
                continue
            symbol_stats[symbol] = {}
            for metric in METRICS:
                values = df_sym[metric].dropna().tolist()
                if values:
                    symbol_stats[symbol][metric] = compute_stats(values)

        result[display_name].update(symbol_stats)

        # Compute AVG across all symbols
        avg_stats = {}
        for metric in METRICS:
            means = []
            stds = []
            for symbol in SYMBOLS:
                if symbol in symbol_stats and metric in symbol_stats[symbol]:
                    means.append(symbol_stats[symbol][metric]["mean"])
                    stds.append(symbol_stats[symbol][metric]["std"])
            if means:
                avg_stats[metric] = {
                    "mean": float(np.mean(means)),
                    "std_pooled": compute_pooled_std(stds),
                }
        result[display_name]["AVG"] = avg_stats

    return result


def _run_core(df_sm: "pd.DataFrame", output_dir: str, result_name: str) -> dict:
    """核心逻辑：从 symbol_metrics DataFrame 生成 query metrics 和 summary。"""
    import pandas as pd

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    query_ids = sorted(df_sm["query_id"].unique())
    print(f"Found {len(query_ids)} unique queries")

    print("Processing queries...")
    output = {}
    for qid in query_ids:
        output[qid] = process_query_from_df(df_sm[df_sm["query_id"] == qid])

    # Write per-query metrics
    query_file = output_dir / f"query_metrics_{result_name}.json"
    print(f"Writing per-query metrics to {query_file}...")
    with open(query_file, "w") as f:
        json.dump(output, f, indent=2)

    # Generate and write summary
    print("Generating summary...")
    summary = aggregate_query_metrics(output)
    summary_file = output_dir / f"summary_metrics_{result_name}.json"
    print(f"Writing summary to {summary_file}...")
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    print("Done!")
    return summary


def run(data: "BacktestData", output_dir: str, result_name: str) -> dict:
    """供 run_analysis.py 直接调用的入口。返回 summary dict。"""
    return _run_core(data.symbol_metrics, output_dir, result_name)


def main():
    parser = argparse.ArgumentParser(
        description="Generate multi-dimensional metrics table for each query"
    )
    parser.add_argument(
        "--result-file",
        type=str,
        required=True,
        help="Path to backtest_results.json",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Path to output directory",
    )
    args = parser.parse_args()

    # Get result name for file naming
    result_name = get_result_name(args.result_file)
    print(f"Result name: {result_name}")

    print(f"Loading data from {args.result_file}...")
    data = load_data(args.result_file)
    print(f"Loaded {len(data)} records")

    print("Grouping by query...")
    by_query = group_by_query(data)
    print(f"Found {len(by_query)} unique queries")

    print("Processing queries...")
    output = {}
    for query_id in sorted(by_query.keys()):
        records = by_query[query_id]
        output[query_id] = process_query(records)

    # Ensure output directory exists
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Write per-query metrics
    query_file = output_dir / f"query_metrics_{result_name}.json"
    print(f"Writing per-query metrics to {query_file}...")
    with open(query_file, "w") as f:
        json.dump(output, f, indent=2)

    # Generate and write summary
    print("Generating summary...")
    summary = aggregate_query_metrics(output)
    summary_file = output_dir / f"summary_metrics_{result_name}.json"
    print(f"Writing summary to {summary_file}...")
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    print("Done!")


if __name__ == "__main__":
    main()
