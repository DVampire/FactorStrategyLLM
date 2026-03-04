"""
Factor analysis report generator — CLI entry point.

Usage:
  python examples/run_factor_analysis.py \\
      -s adaptive_trend_fusion \\
      --symbol BTCUSDT \\
      --start 2026-02-16T00:00 --end 2026-02-27T00:00

  python examples/run_factor_analysis.py \\
      -s momentum_breakout --symbol ETHUSDT

  python examples/run_factor_analysis.py --list-strategies
"""

import argparse
import asyncio
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import ANALYSIS_STRATEGIES, get_analysis_func


def parse_args():
    p = argparse.ArgumentParser(
        description="Generate a detailed factor-analysis report for a strategy "
                    "(no trading — purely statistical analysis of historical data).",
    )
    p.add_argument(
        "--strategy", "-s",
        default="adaptive_trend_fusion",
        choices=list(ANALYSIS_STRATEGIES.keys()),
        help="Strategy whose factors to analyse",
    )
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--start", default="2026-03-01T00:00:00")
    p.add_argument("--end",   default="2026-03-04T00:00:00")
    p.add_argument(
        "--interval", default="1m",
        choices=["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h"],
    )
    p.add_argument("--window", type=int, default=400,
                   help="Rolling window size for factor warm-up (bars)")
    p.add_argument("--data-source", default="binance",
                   choices=["binance", "sqlite"])
    p.add_argument("--db-path", default="",
                   help="SQLite DB path (only when --data-source sqlite)")
    p.add_argument("--model", default="openrouter/gpt-5.2",
                   help="LLM model for generating Chinese analysis commentary "
                        "(default: openrouter/gpt-5.2)")
    p.add_argument("--no-llm", action="store_true",
                   help="Skip LLM analysis (faster, cheaper — tables and charts only)")
    # Save CSV by default for easier offline diagnosis
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--save-csv",
        dest="save_csv",
        action="store_true",
        help="Save factors + scores into CSV in the report directory (default: on).",
    )
    g.add_argument(
        "--no-save-csv",
        dest="save_csv",
        action="store_false",
        help="Disable saving factors + scores CSV.",
    )
    p.set_defaults(save_csv=True)
    p.add_argument("--list-strategies", action="store_true",
                   help="List available analysis strategies and exit")
    return p.parse_args()


def main():
    args = parse_args()

    if args.list_strategies:
        print("\nAvailable factor-analysis strategies:\n")
        for name, desc in ANALYSIS_STRATEGIES.items():
            print(f"  {name:35s} {desc}")
        print()
        return

    print(f"\n{'='*60}")
    print(f"  Factor Analysis: {args.strategy}")
    print(f"  {args.symbol}  {args.start} → {args.end}  ({args.interval})")
    print(f"{'='*60}\n")

    analysis_fn = get_analysis_func(args.strategy)

    loop = asyncio.new_event_loop()
    try:
        report_dir = loop.run_until_complete(analysis_fn(args))
        print(f"\n{'='*60}")
        print(f"  DONE — report at: {report_dir}")
        print(f"{'='*60}\n")
    except KeyboardInterrupt:
        print("\n  Interrupted.")
    except Exception:
        traceback.print_exc()
        sys.exit(1)
    finally:
        loop.close()


if __name__ == "__main__":
    main()
