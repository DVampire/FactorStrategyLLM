# FactorStrategyLLM Langflow Components

Custom Langflow components for the FactorStrategyLLM backend, enabling visual workflow design for quantitative factor mining and optimization.

## Installation

### 1. Start Langflow with Custom Components

```bash
# Install the langflow package in conda environment (along with 2 packages which should be upgraded)
uv pip install langflow -U
pip install --upgrade firecrawl-py
pip install asyncio-atexit

cd /Users/you/Documents/Stablecoin-AI/sun_p/lf/FactorStrategyLLM

# Start Langflow with the custom components directory
uv run langflow run --components-path ./langflow_components
```

### 2. Alternative: Copy Components to Langflow Directory

```bash
# Find Langflow's components directory
python -c "import langflow; print(langflow.__path__)"

# Copy components (adjust path as needed)
cp -r ./langflow_components/* ~/.langflow/components/
```

## Available Components

### Option A: All-in-One Component

| Component | Description | Icon |
|-----------|-------------|------|
| **Factor Mining Agent** | Complete factor mining pipeline in a single component | trending-up |

### Option B: Modular Components (Recommended for Beautiful Workflows)

| Component | Description | Icon |
|-----------|-------------|------|
| **Config Loader** | Load and configure settings | settings |
| **Factor Generator** | Generate factor code using LLM | code |
| **Factor Backtester** | Run backtest and calculate metrics | bar-chart-2 |
| **Factor Analyzer** | Analyze results and suggest improvements | search |
| **Factor Optimizer** | Optimize factor code based on analysis | zap |

## Workflow Designs

### Design 1: Simple All-in-One Workflow

```
┌─────────────────────────────────────────────────────────┐
│                                                          │
│  ┌──────────────────┐      ┌──────────────────┐         │
│  │   Text Input     │──────│  Factor Mining   │         │
│  │   (Task)         │      │     Agent        │         │
│  └──────────────────┘      └────────┬─────────┘         │
│                                     │                    │
│                        ┌────────────┼────────────┐      │
│                        │            │            │      │
│                        ▼            ▼            ▼      │
│                   ┌────────┐  ┌────────┐  ┌──────────┐  │
│                   │ Code   │  │Metrics │  │ History  │  │
│                   │Output  │  │Output  │  │ Output   │  │
│                   └────────┘  └────────┘  └──────────┘  │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

### Design 2: Beautiful Modular Workflow (Recommended)

```
┌────────────────────────────────────────────────────────────────────────────┐
│                                                                             │
│   ┌──────────────┐                                                         │
│   │ Config       │────────────────────────────────────┐                    │
│   │ Loader       │                                    │                    │
│   └──────┬───────┘                                    │                    │
│          │                                            │                    │
│          │      ┌──────────────┐                      │                    │
│          ├──────│    Task      │                      │                    │
│          │      │   Input      │                      │                    │
│          │      └──────┬───────┘                      │                    │
│          │             │                              │                    │
│          ▼             ▼                              │                    │
│   ┌──────────────────────────┐                        │                    │
│   │    Factor Generator      │                        │                    │
│   │    (LLM Code Gen)        │                        │                    │
│   └──────────┬───────────────┘                        │                    │
│              │                                        │                    │
│              ▼                                        ▼                    │
│   ┌──────────────────────────┐              ┌────────────────┐            │
│   │   Factor Backtester      │◄─────────────│   Config       │            │
│   │   (IC, RankIC, etc.)     │              │   (shared)     │            │
│   └──────────┬───────────────┘              └────────────────┘            │
│              │                                        │                    │
│              ▼                                        │                    │
│   ┌──────────────────────────┐                        │                    │
│   │   Factor Analyzer        │◄───────────────────────┤                    │
│   │   (LLM Analysis)         │                        │                    │
│   └──────────┬───────────────┘                        │                    │
│              │                                        │                    │
│              ▼                                        │                    │
│   ┌──────────────────────────┐                        │                    │
│   │   Factor Optimizer       │◄───────────────────────┘                    │
│   │   (LLM Optimization)     │                                             │
│   └──────────┬───────────────┘                                             │
│              │                                                             │
│              ▼                                                             │
│   ┌──────────────────────────┐                                             │
│   │   Output / Display       │                                             │
│   │   (Final Code + Metrics) │                                             │
│   └──────────────────────────┘                                             │
│                                                                             │
└────────────────────────────────────────────────────────────────────────────┘
```

### Design 3: Iterative Optimization Loop

For multiple optimization iterations, connect the Factor Optimizer output back to the Factor Backtester:

```
                    ┌────────────────────────────────────┐
                    │                                    │
                    ▼                                    │
┌──────────────┐   ┌──────────────┐   ┌──────────────┐  │
│   Factor     │──▶│   Factor     │──▶│   Factor     │──┘
│   Backtester │   │   Analyzer   │   │   Optimizer  │
└──────────────┘   └──────────────┘   └──────────────┘
```

## Step-by-Step Usage Guide

### Step 1: Launch Langflow

```bash
# Activate your conda environment
conda activate your_env

# Navigate to project directory
cd /Users/you/Documents/Stablecoin-AI/sun_p/lf/FactorStrategyLLM

# Launch Langflow with custom components
langflow run --components-path ./langflow_components
```

### Step 2: Access Langflow UI

Open your browser and go to: `http://localhost:7860`

### Step 3: Create a New Flow

1. Click "New Flow" or "+" button
2. Give your flow a name like "Factor Mining Workflow"

### Step 4: Add Components (Modular Approach)

1. **Add Config Loader**
   - Search for "Config Loader" in the components panel
   - Drag it to the canvas
   - Configure:
     - Symbol: `BTCUSDT`
     - Model: `openrouter/gemini-3-flash-preview`
     - Max Iterations: `5`
     - Start Date: `2025-06-01`
     - End Date: `2026-01-01`

2. **Add Text Input**
   - Add a "Text Input" component
   - Set the value: "Please generate a momentum-based factor"

3. **Add Factor Generator**
   - Connect Config Loader → Factor Generator (config input)
   - Connect Text Input → Factor Generator (task input)

4. **Add Factor Backtester**
   - Connect Config Loader → Factor Backtester (config input)
   - Connect Factor Generator (factor_code) → Factor Backtester (factor_code input)

5. **Add Factor Analyzer**
   - Connect Config Loader → Factor Analyzer (config input)
   - Connect Factor Backtester (result) → Factor Analyzer (backtest_result input)

6. **Add Factor Optimizer**
   - Connect Config Loader → Factor Optimizer (config input)
   - Connect Factor Generator (factor_code) → Factor Optimizer (factor_code input)
   - Connect Factor Analyzer (analysis) → Factor Optimizer (analysis input)

7. **Add Output Components**
   - Add "Text Output" or "Chat Output" components
   - Connect the message outputs for visualization

### Step 5: Run the Flow

1. Click the "Run" button (play icon)
2. Watch the execution progress through each component
3. View results in the output components

## Tips for Beautiful Workflows

### Visual Organization

1. **Color Coding**: Use consistent colors for related components
   - Config: Blue
   - LLM Operations: Purple
   - Data Processing: Green
   - Output: Orange

2. **Alignment**: Keep components aligned in a logical flow (top-to-bottom or left-to-right)

3. **Spacing**: Maintain consistent spacing between components

4. **Labels**: Add text annotations to explain complex sections

### Performance Tips

1. **Caching**: Langflow caches results - rerun only what changed
2. **Logging**: Check Langflow logs for detailed execution info
3. **Error Handling**: Each component has built-in error handling

## Environment Variables

Ensure your `.env` file contains the required API keys:

```bash
# OpenRouter API (for LLM access)
OPENROUTER_API_KEY=your_api_key_here

# Or direct API keys
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key
```

## Troubleshooting

### Components Not Appearing

```bash
# Restart Langflow with explicit path
langflow run --components-path /full/path/to/langflow_components
```

### Import Errors

```bash
# Ensure FactorStrategyLLM dependencies are installed
pip install -r requirements.txt
```

### API Errors

- Check your `.env` file for correct API keys
- Verify network connectivity
- Check API rate limits

## Component Reference

### Config Loader Outputs

| Output | Type | Description |
|--------|------|-------------|
| config | Data | Configuration dictionary |

### Factor Generator Outputs

| Output | Type | Description |
|--------|------|-------------|
| factor_code | Data | Generated code and reason |
| info | Message | Generation summary |

### Factor Backtester Outputs

| Output | Type | Description |
|--------|------|-------------|
| result | Data | Full backtest result |
| metrics | Message | Formatted metrics summary |

### Factor Analyzer Outputs

| Output | Type | Description |
|--------|------|-------------|
| analysis | Data | Defects, improvements, analysis |
| report | Message | Formatted analysis report |

### Factor Optimizer Outputs

| Output | Type | Description |
|--------|------|-------------|
| optimized_code | Data | Optimized code and reason |
| info | Message | Optimization summary |
