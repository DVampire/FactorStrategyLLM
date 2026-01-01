from mmengine.config import read_base
with read_base():
    from .base import window_size, max_tokens

symbol = "BTCUSDT"
tag = "strategy_backtest"
workdir = f"workdir/{tag}"
log_path = "strategy_backtest.log"
level = "1day"
start_timestamp = "2025-11-22"
end_timestamp = "2025-12-22"
history_timestamps = 16
step_timestamps = 1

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

strategies = [
    'ema',
    'buy_and_hold',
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
    type="TradingEnvironment",
    dataset=None,
    initial_amount=initial_amount,
    transaction_cost_pct=transaction_cost_pct,
    history_timestamps=history_timestamps,
    step_timestamps=step_timestamps,
    start_timestamp=start_timestamp,
    end_timestamp=end_timestamp,
    level=level,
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
    type="TradingBacktest",
    environment=None,
    metric_functions=None,
)