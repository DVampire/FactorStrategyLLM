from mmengine.config import read_base
with read_base():
    from .base import window_size, max_tokens

# Portfolio backtest configuration
# Factor-driven portfolio management with periodic rebalancing
symbols = ["BTCUSDT", "ETHUSDT"]  # Configurable list of symbols
tag = "portfolio_backtest"
workdir = f"workdir/{tag}"
log_path = "portfolio_backtest.log"
level = "1day"
start_timestamp = "2025-06-01"
end_timestamp = "2025-12-31"
history_timestamps = 32  # History window for factor calculation
step_timestamps = 1

# Portfolio Environment
initial_amount = 1e3
transaction_cost_pct = 1e-3
max_position_pct = 1.0  # Allow up to 100% in single asset for portfolio
rebalance_frequency = 5  # Rebalance every 5 days

factors = [
    # You can add factors here if needed for strategies
]

tools = [
    # Tools configuration
]

strategies = [
    'factor_equal_weight',
    'factor_momentum',
]

# Dataset configuration
dataset = dict(
    type="MultiAssetDataset",  # Reuse MultiAssetDataset
    assets_name="crypto",
    data_path="datasets/crypto",
    enabled_data_configs=[
        dict(
            asset_name="crypto",
            source="binance",
            data_type="price",
            level="1day",
        ),
        dict(
            asset_name="crypto",
            source="binance",
            data_type="feature",
            level="1day",
        )
    ],
    exclude_assets=[],
    history_timestamps=history_timestamps,
    start_timestamp=start_timestamp,
    end_timestamp=end_timestamp,
    level=level,
    if_use_future=False,  # Backtest doesn't need future data
    future_timestamps=1,   # Minimal future timestamps to avoid blocking
)

environment = dict(
    type="PortfolioEnvironment",
    dataset=None,  # Will be filled by run script
    initial_amount=initial_amount,
    transaction_cost_pct=transaction_cost_pct,
    max_position_pct=max_position_pct,
    history_timestamps=history_timestamps,
    step_timestamps=step_timestamps,
    start_timestamp=start_timestamp,
    end_timestamp=end_timestamp,
    rebalance_frequency=rebalance_frequency,
)

backtest = dict(
    type="PortfolioBacktest",
    environment=None,  # Will be filled by run script
    metric_functions=None,  # Will be filled by run script
)

# Metrics configuration
metric = dict(
    arr=dict(
        type="ARR",
        level="1day",
    ),
    sharpe=dict(
        type="SR",  # Sharpe Ratio
        level="1day",
    ),
    mdd=dict(
        type="MDD",
        level="1day",
    ),
    vol=dict(
        type="VOL",
        level="1day",
    ),
)
