import os
import sys
import json
from dotenv import load_dotenv
load_dotenv(verbose=True)

from pathlib import Path
import argparse
from mmengine import DictAction
import asyncio

root = str(Path(__file__).resolve().parents[1])
sys.path.append(root)

from src.config import config
from src.logger import logger
from src.model import model_manager
from src.version import version_manager
from src.factor import factor_manager
from src.strategy import strategy_manager
from src.tool import tool_manager
from src.registry import DATASET
from src.registry import ENVIRONMENT
from src.registry import METRIC
from src.registry import BACKTEST

def parse_args():
    parser = argparse.ArgumentParser(description='Run multi-trading backtest')
    parser.add_argument("--config", default=os.path.join(root, "configs", "multi_trading_backtest.py"), help="config file path")

    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    args = parser.parse_args()
    return args

async def main():
    args = parse_args()

    config.initialize(config_path = args.config, args = args)
    logger.initialize(config = config)
    logger.info(f"| Config: {config.pretty_text}")

    # Initialize model manager
    logger.info("| 🧠 Initializing model manager...")
    await model_manager.initialize()
    logger.info(f"| ✅ Model manager initialized: {await model_manager.list()}")

    # Initialize factor manager
    logger.info("| 🧠 Initializing factor manager...")
    await factor_manager.initialize(factor_names = config.factors)
    logger.info(f"| ✅ Factor manager initialized: {await factor_manager.list()}")

    # Initialize tool manager
    logger.info("| 🧠 Initializing tool manager...")
    await tool_manager.initialize(tool_names = config.tools)
    logger.info(f"| ✅ Tool manager initialized: {await tool_manager.list()}")

    # Initialize strategy manager
    logger.info("| 🧠 Initializing strategy manager...")
    await strategy_manager.initialize(strategy_names = config.strategies)
    logger.info(f"| ✅ Strategy manager initialized: {await strategy_manager.list()}")

    # Initialize version manager
    logger.info("| 🧠 Initializing version manager...")
    await version_manager.initialize()
    logger.info(f"| ✅ Version manager initialized: {await version_manager.list()}")

    # Initialize dataset
    logger.info("| 🧠 Initializing multi-asset dataset...")
    dataset = DATASET.build(config.dataset)
    logger.info(f"| ✅ Dataset initialized: {dataset}")
    logger.info(f"| 📊 Symbols: {dataset.symbols}")

    # Initialize environment
    config.environment["dataset"] = dataset
    logger.info("| 🧠 Initializing multi-trading environment...")
    environment = ENVIRONMENT.build(config.environment)
    logger.info(f"| ✅ Environment initialized: {environment}")

    # Build metrics
    metric_configs = config.metric
    metrics = {}
    # Use first symbol's info as reference for metrics
    first_symbol = environment.symbols[0]
    symbol_info = environment.assets_info[first_symbol]

    for metric_name, metric_config in metric_configs.items():
        metric_config.update(
            {
                "level": environment.level,
                "symbol_info": symbol_info,
            }
        )
        metrics[metric_name] = METRIC.build(metric_config)
    logger.info(f"| ✅ Metrics initialized: \n{metrics}")

    # Initialize backtest
    logger.info("| 🧠 Initializing multi-trading backtest...")
    config.backtest.update(
        {
            "environment": environment,
            "metric_functions": metrics
        }
    )
    backtest = BACKTEST.build(config.backtest)
    logger.info(f"| ✅ Backtest initialized: {backtest}")

    # Run backtest with strategy name
    logger.info("| 🧠 Running multi-trading backtest...")
    result = await backtest.run(name="multi_ema")
    logger.info(f"| ✅ Backtest result: {result}")

    # Get backtest summary
    logger.info("| 🧠 Getting backtest summary...")
    summary = await backtest.get_summary(result)
    logger.info(f"| ✅ Backtest summary:\n{summary}")


if __name__ == "__main__":
    asyncio.run(main())
