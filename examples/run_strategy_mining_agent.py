import os
import sys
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
from src.registry import AGENT

def parse_args():
    parser = argparse.ArgumentParser(description='main')
    parser.add_argument("--config", default=os.path.join(root, "configs", "strategy_mining_agent.py"), help="config file path")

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
    
    # Initialize factor manager (required for strategy mining to get available factors)
    logger.info("| 🧠 Initializing factor manager...")
    await factor_manager.initialize(factor_names = config.factors)
    logger.info(f"| ✅ Factor manager initialized: {await factor_manager.list()}")
    
    # Initialize strategy manager (required for strategy registration in backtest)
    logger.info("| 🧠 Initializing strategy manager...")
    await strategy_manager.initialize(strategy_names = None)
    logger.info(f"| ✅ Strategy manager initialized: {await strategy_manager.list()}")
    
    # Initialize tool manager
    logger.info("| 🧠 Initializing tool manager...")
    await tool_manager.initialize(tool_names = config.tools)
    logger.info(f"| ✅ Tool manager initialized: {await tool_manager.list()}")
    
    # Initialize version manager
    logger.info("| 🧠 Initializing version manager...")
    await version_manager.initialize()
    logger.info(f"| ✅ Version manager initialized: {await version_manager.list()}")
    
    # Initialize dataset
    logger.info("| 🧠 Initializing dataset...")
    dataset = DATASET.build(config.dataset)
    logger.info(f"| ✅ Dataset initialized: {dataset}")
    
    # Initialize environment
    config.environment["dataset"] = dataset
    logger.info("| 🧠 Initializing environment...")
    environment = ENVIRONMENT.build(config.environment)
    logger.info(f"| ✅ Environment initialized: {environment}")
    
    # Build metrics
    metric_configs = config.metric
    metrics = {}
    for metric_name, metric_config in metric_configs.items():
        metric_config.update(
            {
                "level": environment.level,
                "symbol_info": environment.symbol_info,
            }
        )
        metrics[metric_name] = METRIC.build(metric_config)
    logger.info(f"| ✅ Metrics initialized: \n{metrics}")
    
    # Initialize backtest
    logger.info("| 🧠 Initializing backtest...")
    backtest_config = config.backtest
    backtest_config.update(dict(environment=environment, metric_functions=metrics))
    backtest = BACKTEST.build(backtest_config)
    logger.info(f"| ✅ Backtest initialized: {backtest}")
    
    # Initialize agent
    logger.info("| 🧠 Initializing agent...")
    agent_config = config.agent
    agent_config.update(dict(backtest=backtest))
    agent = AGENT.build(agent_config)
    logger.info(f"| ✅ Agent initialized: {agent}")
    
    # Run agent
    task = "Generate a multi stage analysis, aggressive, minute-level cryptocurrency trading strategy that must maximize profits."
    logger.info("| 🧠 Running agent...")
    result = await agent.run(task=task)
    logger.info(f"| ✅ Agent result: {result}")
    
    # Print final code
    if result.get("final_code"):
        logger.info("\n" + "="*60)
        logger.info("| 📝 Final Strategy Code:")
        logger.info("="*60)
        logger.info(result["final_code"])
        logger.info("="*60)
    
    
if __name__ == "__main__":
    asyncio.run(main())

