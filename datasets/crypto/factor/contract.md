0001
Type: atr
Expression: atr = ts_mean(max(high - low, abs(high - delay(close, 1)), abs(low - delay(close, 1))), period)
Description: Average True Range (ATR) indicator
Names: atr
---
0002
Type: bb
Expression: bb_upper = add(ts_mean(close, period), multiply(ts_stddev(close, period), nbdev)), bb_middle = ts_mean(close, period), bb_lower = add(ts_mean(close, period), multiply(ts_stddev(close, period), -nbdev))
Description: Bollinger Bands (BB) indicator
Names: bb_upper, bb_middle, bb_lower
---
0003
Type: cci
Expression: cci = divide(typical_price - ts_mean(typical_price, period), multiply(ts_stddev(typical_price, period), 0.015)), typical_price = divide(add(add(high, low), close), 3)
Description: Commodity Channel Index (CCI) indicator
Names: cci
---
0004
Type: ema
Expression: ema = ema(close, period)
Description: Exponential Moving Average (EMA) indicator
Names: ema_20, ema_50
---
0005
Type: kdj
Expression: stoch_k = ts_mean(rsv, slowk_period), stoch_d = ts_mean(stoch_k, slowd_period), rsv = multiply(divide(close - ts_min(low, period), ts_max(high, period) - ts_min(low, period)), 100)
Description: KDJ (Stochastic Oscillator) indicator
Names: stoch_k, stoch_d
---
0006
Type: macd
Expression: macd = ema(close, fastperiod) - ema(close, slowperiod), macd_signal = ema(ema(close, fastperiod) - ema(close, slowperiod), signalperiod), macd_hist = (ema(close, fastperiod) - ema(close, slowperiod)) - ema(ema(close, fastperiod) - ema(close, slowperiod), signalperiod)
Description: Moving Average Convergence Divergence (MACD) indicator
Names: macd, macd_signal, macd_hist
---
0007
Type: mfi
Expression: mfi = 100 - 100 / (1 + money_flow_ratio), money_flow_ratio = ts_mean(positive_money_flow, period) / ts_mean(negative_money_flow, period)
Description: Money Flow Index (MFI) indicator
Names: mfi
---
0008
Type: obv
Expression: obv = cumsum(volume * sign(close - delay(close, 1)))
Description: On-Balance Volume (OBV) indicator
Names: obv
---
0009
Type: rsi
Expression: rsi = 100 - 100 / (1 + rs), rs = ts_mean(gain, period) / ts_mean(loss, period)
Description: Relative Strength Index (RSI) indicator
Names: rsi
---
0010
Type: sma
Expression: sma = ts_mean(close, period)
Description: Simple Moving Average (SMA) indicator
Names: sma_20, sma_50
