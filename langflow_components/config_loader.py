"""
Config Loader Component for Langflow

This component loads and initializes the FactorStrategyLLM configuration,
providing a clean entry point for the factor mining workflow.
"""

import os
import sys
from pathlib import Path

# Get project root from environment variable or fallback to relative path
ROOT_PATH = os.environ.get(
    "FACTOR_STRATEGY_LLM_ROOT",
    str(Path(__file__).resolve().parents[1])
)

# Add the project root to path BEFORE any other imports
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

# Now import the rest
from typing import Any, Dict, Optional

from langflow.custom import Component
from langflow.io import (
    StrInput,
    IntInput,
    FloatInput,
    DropdownInput,
    Output,
)
from langflow.schema import Data


class ConfigLoaderComponent(Component):
    """
    Configuration Loader Component

    Loads and validates the FactorStrategyLLM configuration.
    This is the starting point of the factor mining workflow.
    """

    display_name = "Config Loader"
    description = "Load and configure FactorStrategyLLM settings"
    icon = "settings"
    name = "ConfigLoader"

    inputs = [
        StrInput(
            name="config_path",
            display_name="Config Path",
            info="Path to the configuration file",
            value="configs/factor_mining_agent.py",
        ),
        StrInput(
            name="symbol",
            display_name="Symbol",
            info="Trading symbol (e.g., BTCUSDT)",
            value="BTCUSDT",
        ),
        DropdownInput(
            name="model_name",
            display_name="LLM Model",
            options=[
                "openrouter/gemini-3-flash-preview",
                "openrouter/claude-3.5-sonnet",
                "openrouter/gpt-4o",
                "openrouter/deepseek-chat",
            ],
            value="openrouter/gemini-3-flash-preview",
        ),
        IntInput(
            name="max_iterations",
            display_name="Max Iterations",
            value=5,
        ),
        StrInput(
            name="start_timestamp",
            display_name="Start Date",
            value="2025-06-01",
        ),
        StrInput(
            name="end_timestamp",
            display_name="End Date",
            value="2026-01-01",
        ),
        DropdownInput(
            name="level",
            display_name="Time Level",
            options=["1min", "5min", "15min", "1hour", "4hour", "1day"],
            value="1day",
        ),
    ]

    outputs = [
        Output(display_name="Config", name="config", method="load_config"),
    ]

    def load_config(self) -> Data:
        """Load and return configuration."""
        config_data = {
            "root_path": ROOT_PATH,
            "config_path": os.path.join(ROOT_PATH, self.config_path),
            "symbol": self.symbol,
            "model_name": self.model_name,
            "max_iterations": self.max_iterations,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "level": self.level,
        }
        return Data(data=config_data)
