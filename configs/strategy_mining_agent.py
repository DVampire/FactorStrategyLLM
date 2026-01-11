from mmengine.config import read_base
with read_base():
    from .base import window_size, max_tokens

symbol = "BTCUSDT"
tag = "strategy_mining_agent"
workdir = f"workdir/{tag}"
log_path = "strategy_mining_agent.log"
level = "1day"
start_timestamp = "2026-01-01"
end_timestamp = "2026-01-12"
history_timestamps = 16
step_timestamps = 1
model_name = "openrouter/gemini-3-flash-preview"
max_iterations = 5

# Environment
initial_amount = 1e3
transaction_cost_pct = 1e-3

# Factors to initialize (required for strategy mining to know available factors)
factors = [
    'atr',
    'bb',
    'beta',
    'cci',
    'cnt',
    'cord',
    'corr',
    'ema',
    'imax',
    'imin',
    'imxd',
    'kdj',
    'klen',
    'klow',
    'kmid',
    'kup',
    'ksft',
    'logvol',
    'ma',
    'macd',
    'max',
    'mfi',
    'min',
    'obv',
    'qtld',
    'qtlu',
    'rank',
    'roc',
    'rsi',
    'rsv',
    'sma',
    'std',
    'sum',
    'vsum',
    'vma',
    'vstd',
    'wvma',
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
            "level": "1min",
        },
        {
            "asset_name": "crypto",
            "source": "binance",
            "data_type": "feature",
            "level": "1min",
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
    start_timestamp=start_timestamp,
    end_timestamp=end_timestamp,
)

metric = dict(
    arr = dict(
        type="ARR",
        level=None,
        symbol_info=None,
    ),
    sr = dict(
        type="SR",
        level=None,
        symbol_info=None,
        risk_free_rate=0.0,
    ),
    sor = dict(
        type="SOR",
        level=None,
        symbol_info=None,
        risk_free_rate=0.0,
    ),
    mdd = dict(
        type="MDD",
        level=None,
        symbol_info=None,
    ),
    cr = dict(
        type="CR",
        level=None,
        symbol_info=None,
    ),
)

backtest = dict(
    type="TradingBacktest",
    environment=None,
    metric_functions=None,
)

agent = dict(
    type="StrategyMiningAgent",
    backtest=None,
    model_name=model_name,
    max_iterations=max_iterations,
)

