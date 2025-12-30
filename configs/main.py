from mmengine.config import read_base
with read_base():
    from .base import window_size, max_tokens

symbol = "BTCUSDT"
tag = "main"
workdir = f"workdir/{tag}"
log_path = "main.log"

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
    history_timestamps = 64,
    start_timestamp="2025-11-22",
    end_timestamp="2025-12-22",
    level="1day",
)