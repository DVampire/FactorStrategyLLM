from mmengine.config import read_base
with read_base():
    from .base import window_size, max_tokens

symbol = "BTCUSDT"
tag = "agent_trading_backtest"
workdir = f"workdir/{tag}"
log_path = "agent_trading_backtest.log"
level = "1day"
start_timestamp = "2025-01-01"
end_timestamp = "2026-01-01"
history_timestamps = 16
step_timestamps = 1

# Environment
initial_amount = 1e6
transaction_cost_pct = 1e-3

# Agent specific config
record_max_len = 32
valid_action_max_len = 8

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
    'agent_trading_strategy',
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
            "level": level,
        },
        {
            "asset_name": "crypto",
            "source": "binance",
            "data_type": "feature",
            "level": level,
        }
    ],
    history_timestamps = history_timestamps,
    start_timestamp=start_timestamp,
    end_timestamp=end_timestamp,
    level=level,
)

environment = dict(
    type="AgentTradingEnvironment",
    dataset=None,
    initial_amount=initial_amount,
    transaction_cost_pct=transaction_cost_pct,
    history_timestamps=history_timestamps,
    step_timestamps=step_timestamps,
    start_timestamp=start_timestamp,
    end_timestamp=end_timestamp,
    record_max_len=record_max_len,
    valid_action_max_len=valid_action_max_len,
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

