#!/usr/bin/env python3
"""
Filter queries by backtest performance.

Usage:
    python scripts/filter_queries_by_performance.py \
        --result-dir .mingxuan/benchmark_results/bench_xxx/result_pass_1_xxx/ \
        --top-n 30

Filtering logic:
1. Remove zero-trade queries (all models produce 0 trades)
2. Calculate average metrics per query across all models
3. Compute composite score: 0.4*norm(sharpe) + 0.3*norm(return) + 0.3*norm(drawdown)
4. Select top N queries per level
"""

import argparse
import json
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any, Tuple


def load_backtest_results(result_dir: Path) -> List[Dict[str, Any]]:
    """Load backtest results from JSON file."""
    results_file = result_dir / "backtest_results.json"
    if not results_file.exists():
        raise FileNotFoundError(f"Backtest results not found: {results_file}")

    with open(results_file, "r", encoding="utf-8") as f:
        return json.load(f)


def get_query_file_path(result_dir: Path) -> Path:
    """Get original query file path from benchmark config."""
    # Try result_dir/../benchmark_config.json first
    config_file = result_dir.parent / "benchmark_config.json"
    if not config_file.exists():
        raise FileNotFoundError(f"Benchmark config not found: {config_file}")

    with open(config_file, "r", encoding="utf-8") as f:
        config = json.load(f)

    query_file = config.get("query_file")
    if not query_file:
        raise ValueError("query_file not found in benchmark config")

    # Handle relative path
    query_path = Path(query_file)
    if not query_path.is_absolute():
        # Relative to project root (find it by looking for .git or pyproject.toml)
        current = result_dir.resolve()
        while current != current.parent:
            if (current / ".git").exists() or (current / "pyproject.toml").exists():
                break
            current = current.parent
        project_root = current
        query_path = project_root / query_file

    if not query_path.exists():
        raise FileNotFoundError(f"Query file not found: {query_path}")

    return query_path


def parse_query_id(query_id: str) -> Tuple[str, int]:
    """Parse query_id into level and index."""
    # Format: L1_easy_0, L1_medium_10, etc.
    parts = query_id.rsplit("_", 1)
    if len(parts) != 2:
        raise ValueError(f"Invalid query_id format: {query_id}")

    level = parts[0]  # e.g., "L1_easy"
    idx = int(parts[1])
    return level, idx


def calculate_query_metrics(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Calculate average metrics per query across all models."""
    # Group by query_id
    query_groups: Dict[str, List[Dict]] = defaultdict(list)
    for item in results:
        query_groups[item["query_id"]].append(item)

    query_metrics = []
    for qid, items in query_groups.items():
        level, idx = parse_query_id(qid)

        # Extract metrics (handle None values)
        sharpes = [item.get("sharpe", 0) or 0 for item in items]
        returns = [item.get("annual_return", 0) or 0 for item in items]
        drawdowns = [item.get("max_drawdown", 0) or 0 for item in items]
        trades = [item.get("num_trades", 0) or 0 for item in items]

        # Calculate averages
        avg_sharpe = sum(sharpes) / len(sharpes)
        avg_return = sum(returns) / len(returns)
        avg_drawdown = sum(drawdowns) / len(drawdowns)
        avg_trades = sum(trades) / len(trades)

        query_metrics.append({
            "query_id": qid,
            "level": level,
            "idx": idx,
            "avg_sharpe": avg_sharpe,
            "avg_return": avg_return,
            "avg_drawdown": avg_drawdown,
            "avg_trades": avg_trades,
            "all_zero_trades": all(t == 0 for t in trades),
            "num_models": len(items),
        })

    return query_metrics


def filter_zero_trade_queries(metrics: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Remove queries where all models produce zero trades."""
    valid = [m for m in metrics if not m["all_zero_trades"]]
    removed = len(metrics) - len(valid)
    if removed > 0:
        print(f"Removed {removed} zero-trade queries")
    return valid


def normalize(val: float, min_val: float, max_val: float) -> float:
    """Normalize value to [0, 1] range."""
    if max_val == min_val:
        return 0.5
    return (val - min_val) / (max_val - min_val)


def compute_composite_scores(metrics: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compute composite score for each query."""
    if not metrics:
        return metrics

    # Get global min/max for normalization
    all_sharpe = [m["avg_sharpe"] for m in metrics]
    all_return = [m["avg_return"] for m in metrics]
    all_drawdown = [m["avg_drawdown"] for m in metrics]

    min_s, max_s = min(all_sharpe), max(all_sharpe)
    min_r, max_r = min(all_return), max(all_return)
    min_d, max_d = min(all_drawdown), max(all_drawdown)

    for m in metrics:
        norm_s = normalize(m["avg_sharpe"], min_s, max_s)
        norm_r = normalize(m["avg_return"], min_r, max_r)
        # Drawdown is negative, higher (closer to 0) is better
        norm_d = normalize(m["avg_drawdown"], min_d, max_d)

        # Composite score: 40% Sharpe + 30% Return + 30% Drawdown
        m["composite_score"] = 0.4 * norm_s + 0.3 * norm_r + 0.3 * norm_d

    return metrics


def select_top_n_per_level(
    metrics: List[Dict[str, Any]],
    n: int
) -> Dict[str, List[Dict[str, Any]]]:
    """Select top N queries per level based on composite score."""
    # Group by level
    level_groups: Dict[str, List[Dict]] = defaultdict(list)
    for m in metrics:
        level_groups[m["level"]].append(m)

    # Sort and select top N per level
    selected = {}
    for level, items in level_groups.items():
        sorted_items = sorted(items, key=lambda x: x["composite_score"], reverse=True)
        selected[level] = sorted_items[:n]

    return selected


def load_original_queries(query_file: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Load original query file."""
    with open(query_file, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_filtered_queries(
    original_queries: Dict[str, List[Dict[str, Any]]],
    selected: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Generate filtered query file with selected queries."""
    filtered = {}

    for level, selected_metrics in selected.items():
        if level not in original_queries:
            print(f"Warning: Level {level} not found in original queries")
            continue

        # Get indices of selected queries
        selected_indices = {m["idx"] for m in selected_metrics}

        # Filter original queries
        filtered[level] = [
            q for i, q in enumerate(original_queries[level])
            if i in selected_indices
        ]

    return filtered


def main():
    parser = argparse.ArgumentParser(
        description="Filter queries by backtest performance"
    )
    parser.add_argument(
        "--result-dir",
        type=str,
        required=True,
        help="Path to benchmark result directory",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=30,
        help="Number of top queries to select per level (default: 30)",
    )
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    top_n = args.top_n

    print(f"Result directory: {result_dir}")
    print(f"Top N per level: {top_n}")
    print()

    # Load data
    print("Loading backtest results...")
    results = load_backtest_results(result_dir)
    print(f"  Loaded {len(results)} backtest records")

    print("Getting query file path...")
    query_file = get_query_file_path(result_dir)
    print(f"  Query file: {query_file}")

    # Calculate metrics
    print("\nCalculating query metrics...")
    metrics = calculate_query_metrics(results)
    print(f"  Calculated metrics for {len(metrics)} queries")

    # Filter zero-trade queries
    print("\nFiltering zero-trade queries...")
    metrics = filter_zero_trade_queries(metrics)
    print(f"  Remaining: {len(metrics)} queries")

    # Compute composite scores
    print("\nComputing composite scores...")
    metrics = compute_composite_scores(metrics)

    # Select top N per level
    print(f"\nSelecting top {top_n} per level...")
    selected = select_top_n_per_level(metrics, top_n)

    # Print summary
    print("\nSelection summary:")
    levels = sorted(selected.keys())
    for level in levels:
        items = selected[level]
        if items:
            avg_score = sum(m["composite_score"] for m in items) / len(items)
            print(f"  {level}: {len(items)} queries (avg score: {avg_score:.3f})")

    # Generate filtered queries
    print("\nGenerating filtered query file...")
    original_queries = load_original_queries(query_file)
    filtered_queries = generate_filtered_queries(original_queries, selected)

    # Save output
    output_file = query_file.parent / f"generated_queries_filtered_top{top_n}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(filtered_queries, f, ensure_ascii=False, indent=2)

    print(f"\nOutput saved to: {output_file}")

    # Final statistics
    total_selected = sum(len(v) for v in filtered_queries.values())
    print(f"Total queries selected: {total_selected}")


if __name__ == "__main__":
    main()
