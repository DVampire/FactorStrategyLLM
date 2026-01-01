from mmengine.config import read_base
with read_base():
    from .base import window_size, max_tokens

symbol = "BTCUSDT"
tag = "factor_mining_agent"
workdir = f"workdir/{tag}"
log_path = "factor_mining_agent.log"
level = "1day"
start_timestamp = "2025-06-01"
end_timestamp = "2026-01-01"
history_timestamps = 16
step_timestamps = 1
model_name = "openrouter/gemini-3-flash-preview"
max_iterations = 5

# Environment
initial_amount = 1e3
transaction_cost_pct = 1e-3


factors = [
    'atr',
    'bb',
    'cci',
    'ema',
    'kdj',
    'macd',
    'mfi',
    'obv',
    'rsi',
    'sma',
]

tools = [
    'bash',
    'todo',
    'done'
]

dataset = dict(
    type="SingleAssetDataset",
    symbol=symbol,
    data_path="datasets/crypto",
    enabled_data_configs = [
        {
            "asset_name": "crypto",
            "source": "binance",
            "data_type": "price",
            "level": "1day",
        },
        {
            "asset_name": "crypto",
            "source": "binance",
            "data_type": "feature",
            "level": "1day",
        }
    ],
    history_timestamps = history_timestamps,
    start_timestamp=start_timestamp,
    end_timestamp=end_timestamp,
    level=level,
)

environment = dict(
    type="FactorEnvironment",
    dataset=None,
    start_timestamp=start_timestamp,
    end_timestamp=end_timestamp,
    return_periods=[1, 5, 10],
)

metric = dict(
    ic = dict(
        type="IC",
    ),
    rankic=dict(
        type="RANKIC",
    ),
    rankicir = dict(
        type="RANKICIR",
    ),
)

backtest = dict(
    type="FactorBacktest",
    environment=None,
    metric_functions=None,
)

agent = dict(
    type="FactorMiningAgent",
    backtest=None,
    model_name=model_name,
    max_iterations=max_iterations,
)