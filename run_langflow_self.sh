#!/bin/bash

# Langflow Launcher
# This script builds the frontend, deploys it, and starts Langflow

# Get the directory of this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRONTEND_DIR="${SCRIPT_DIR}/libs/langflow/src/frontend"
LANGFLOW_STATIC_DIR="$(python -c "import langflow, pathlib; print(pathlib.Path(langflow.__file__).parent / 'frontend')")"

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[0;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  Langflow Launcher   ${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Step 1: Build frontend ──────────────────────────────
echo -e "${YELLOW}[1/3] Building frontend...${NC}"
cd "$FRONTEND_DIR"
npm run build
if [ $? -ne 0 ]; then
    echo -e "${RED}Frontend build failed! Aborting.${NC}"
    exit 1
fi
echo -e "${GREEN}Frontend build complete.${NC}"
echo ""

# Step 2: Deploy to langflow package ──────────────────
echo -e "${YELLOW}[2/3] Deploying frontend to langflow package...${NC}"
echo "  Source: ${FRONTEND_DIR}/build/"
echo "  Target: ${LANGFLOW_STATIC_DIR}/"
mkdir -p "${LANGFLOW_STATIC_DIR}"
cp -r "${FRONTEND_DIR}/build/"* "${LANGFLOW_STATIC_DIR}/"
if [ $? -ne 0 ]; then
    echo -e "${RED}Failed to copy frontend build files! Aborting.${NC}"
    exit 1
fi
echo -e "${GREEN}Frontend deployed.${NC}"
echo ""

# Step 3: Start Langflow ──────────────────────────────
echo -e "${YELLOW}[3/3] Starting Langflow...${NC}"

# Kill any existing langflow processes to prevent multi-process conflicts
EXISTING=$(pgrep -f "langflow run" 2>/dev/null)
if [ -n "$EXISTING" ]; then
    echo -e "${YELLOW}  Found existing Langflow process(es): ${EXISTING}, stopping...${NC}"
    pkill -f "langflow run" 2>/dev/null
    sleep 2
    echo -e "${GREEN}  Old processes stopped.${NC}"
fi
echo ""
echo "Components path: ${SCRIPT_DIR}/langflow_components"
echo ""

# Set PYTHONPATH to include the project root so 'src' module can be found
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

# Set FACTOR_STRATEGY_LLM_ROOT for components to find config files
export FACTOR_STRATEGY_LLM_ROOT="${SCRIPT_DIR}"

echo "PYTHONPATH: ${PYTHONPATH}"
echo "FACTOR_STRATEGY_LLM_ROOT: ${FACTOR_STRATEGY_LLM_ROOT}"
echo ""
echo -e "${GREEN}Access Langflow at: http://localhost:7860${NC}"
echo ""

# Get secret key
# python -m langflow api-key

cd "$SCRIPT_DIR"
python -m langflow run --env-file "${SCRIPT_DIR}/.env" --components-path ./livetrading_components
