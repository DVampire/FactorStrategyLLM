from mmengine.config import read_base
with read_base():
    from .base import window_size, max_tokens
    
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