from mmengine.config import read_base
with read_base():
    from .base import window_size, max_tokens

# Multi-asset trading configuration
# Support any number of symbols (2, 3, 5, 10, etc.)
symbols = ["BTCUSDT", "ETHUSDT"]  # Configurable list of symbols
tag = "multi_trading_backtest"
workdir = f"workdir/{tag}"
log_path = "multi_trading_backtest.log"
level = "1day"
start_timestamp = "2025-06-01"
end_timestamp = "2025-12-31"
history_timestamps = 32  # Increased to support EMA long_window=30
step_timestamps = 1

# Environment
initial_amount = 1e3
transaction_cost_pct = 1e-3
max_position_pct = 0.5  # Max 50% position per symbol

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

strategies = [
    'multi_ema',
    'multi_buy_and_hold',
]

tools = [
    'bash',
    'todo',
    'done'
]

dataset = dict(
    type="MultiAssetDataset",
    assets_name="crypto",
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
    exclude_assets=[],  # Can exclude specific symbols if needed
    history_timestamps = history_timestamps,
    start_timestamp=start_timestamp,
    end_timestamp=end_timestamp,
    level=level,
    if_use_future=False,  # Backtest doesn't need future data
    future_timestamps=1,   # Minimal future timestamps to avoid blocking
)

environment = dict(
    type="MultiTradingEnvironment",
    dataset=None,
    initial_amount=initial_amount,
    transaction_cost_pct=transaction_cost_pct,
    max_position_pct=max_position_pct,
    history_timestamps=history_timestamps,
    step_timestamps=step_timestamps,
    start_timestamp=start_timestamp,
    end_timestamp=end_timestamp,
)

metric = dict(
    arr = dict(
        type="ARR",
        level=level,
        symbol_info=None,
    ),
    sr=dict(
        type="SR",
        level=level,
        symbol_info=None,
    ),
    mdd = dict(
        type="MDD",
        level=level,
        symbol_info=None,
    ),
    cr = dict(
        type="CR",
        level=level,
        symbol_info=None,
    ),
    sor = dict(
        type="SOR",
        level=level,
        symbol_info=None,
    ),
    vol = dict(
        type="VOL",
        level=level,
        symbol_info=None,
    )
)

backtest = dict(
    type="MultiTradingBacktest",
    environment=None,
    metric_functions=None,
)
