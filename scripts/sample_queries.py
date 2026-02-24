#!/usr/bin/env python3
"""
从 generated_queries.json 中每个子类别随机选择指定数量的 query。

Usage:
    python scripts/sample_queries.py \
        --input .mingxuan/generated_queries/openai-gpt-5.2_20260131_175518/generated_queries.json \
        --n 30
"""

import argparse
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Sample N queries per level from generated_queries.json"
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="Path to generated_queries.json",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=30,
        help="Number of queries to sample per level (default: 30)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output file path (default: input_sampled_N.json)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    n = args.n

    # Set random seed
    random.seed(args.seed)

    # Load queries
    print(f"Loading: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        queries = json.load(f)

    # Sample from each level
    sampled = {}
    print(f"\nSampling {n} queries per level:")

    for level in sorted(queries.keys()):
        level_queries = queries[level]
        original_count = len(level_queries)

        if original_count <= n:
            sampled[level] = level_queries
            print(f"  {level}: {original_count} (all kept)")
        else:
            sampled[level] = random.sample(level_queries, n)
            print(f"  {level}: {original_count} -> {n}")

    # Output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.parent / f"generated_queries_sampled_{n}.json"

    # Save
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(sampled, f, ensure_ascii=False, indent=2)

    total = sum(len(v) for v in sampled.values())
    print(f"\nSaved to: {output_path}")
    print(f"Total queries: {total}")


if __name__ == "__main__":
    main()
