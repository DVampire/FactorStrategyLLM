#!/bin/bash

# FactorStrategyLLM Langflow Launcher
# This script starts Langflow with the custom FactorStrategyLLM components

# Get the directory of this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  FactorStrategyLLM Langflow Launcher   ${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# # Check if langflow is installed
# if ! command -v langflow &> /dev/null; then
#     echo "Langflow not found. Installing..."
#     pip install langflow -U
# fi

echo -e "${GREEN}Starting Langflow with custom components...${NC}"
echo ""
echo "Components path: ${SCRIPT_DIR}/langflow_components"
echo ""
echo -e "${GREEN}Access Langflow at: http://localhost:7860${NC}"
echo ""

# Set PYTHONPATH to include the project root so 'src' module can be found
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

# Set FACTOR_STRATEGY_LLM_ROOT for components to find config files
export FACTOR_STRATEGY_LLM_ROOT="${SCRIPT_DIR}"

echo "PYTHONPATH: ${PYTHONPATH}"
echo "FACTOR_STRATEGY_LLM_ROOT: ${FACTOR_STRATEGY_LLM_ROOT}"
echo ""

# Start Langflow with custom components
cd "$SCRIPT_DIR"
uv run langflow run --components-path ./langflow_components
