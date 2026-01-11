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
Type: beta
Expression: beta_w = (close.shift(w) - close) / (w * close)
Description: BETA indicator from Alpha158
Names: 
---
0004
Type: cci
Expression: cci = divide(typical_price - ts_mean(typical_price, period), multiply(ts_stddev(typical_price, period), 0.015)), typical_price = divide(add(add(high, low), close), 3)
Description: Commodity Channel Index (CCI) indicator
Names: cci
---
0005
Type: cnt
Expression: cntp_w = count(ret > 0, w)/w, cntn_w = count(ret < 0, w)/w, cntd_w = cntp_w - cntn_w
Description: Count of positive/negative returns indicators from Alpha158
Names: 
---
0006
Type: cord
Expression: cord_w = ts_corr(close/close.shift(1), log(volume/volume.shift(1)+1), w)
Description: Rolling Correlation between Close Change and Volume Change from Alpha158
Names: 
---
0007
Type: corr
Expression: corr_w = ts_corr(close, log(volume + 1), w)
Description: Rolling Correlation between Close and Log Volume from Alpha158
Names: 
---
0008
Type: ema
Expression: ema = ema(close, period)
Description: Exponential Moving Average (EMA) indicator
Names: ema_20, ema_50
---
0009
Type: imax
Expression: imax_w = argmax(high, w) / w
Description: Rolling Argmax of High indicator from Alpha158
Names: 
---
0010
Type: imin
Expression: imin_w = argmin(low, w) / w
Description: Rolling Argmin of Low indicator from Alpha158
Names: 
---
0011
Type: imxd
Expression: imxd_w = (argmax(high, w) - argmin(low, w)) / w
Description: Rolling Argmax/Argmin difference indicator from Alpha158
Names: 
---
0012
Type: kdj
Expression: stoch_k = ts_mean(rsv, slowk_period), stoch_d = ts_mean(stoch_k, slowd_period), rsv = multiply(divide(close - ts_min(low, period), ts_max(high, period) - ts_min(low, period)), 100)
Description: KDJ (Stochastic Oscillator) indicator
Names: stoch_k, stoch_d
---
0013
Type: klen
Expression: klen = (high - low) / open
Description: K-Length price factor: measures the relative range of the candle
Names: klen
---
0014
Type: klow
Expression: klow = (min(open, close) - low) / open, klow2 = (min(open, close) - low) / (high - low)
Description: K-Low price factor: measures the lower shadow of the candle
Names: klow, klow2
---
0015
Type: kmid
Expression: kmid = (close - open) / close, kmid2 = (close - open) / (high - low)
Description: K-Mid price factor: measures the relative position of close price within the candle
Names: kmid, kmid2
---
0016
Type: kup
Expression: kup = (high - max(open, close)) / open, kup2 = (high - max(open, close)) / (high - low)
Description: K-Up price factor: measures the upper shadow of the candle
Names: kup, kup2
---
0017
Type: ksft
Expression: ksft = (2 * close - high - low) / open, ksft2 = (2 * close - high - low) / (high - low)
Description: K-Shift price factor: measures the shift of close price relative to the candle range
Names: ksft, ksft2
---
0018
Type: logvol
Expression: logvol = log(volume + 1)
Description: Logarithm of Volume indicator from Alpha158
Names: logvol
---
0019
Type: ma
Expression: ma_w = ts_mean(close, w) / close
Description: Normalized Moving Average (MA) indicator from Alpha158
Names: 
---
0020
Type: macd
Expression: macd = ema(close, fastperiod) - ema(close, slowperiod), macd_signal = ema(ema(close, fastperiod) - ema(close, slowperiod), signalperiod), macd_hist = (ema(close, fastperiod) - ema(close, slowperiod)) - ema(ema(close, fastperiod) - ema(close, slowperiod), signalperiod)
Description: Moving Average Convergence Divergence (MACD) indicator
Names: macd, macd_signal, macd_hist
---
0021
Type: max
Expression: max_w = ts_max(close, w) / close
Description: Normalized Maximum (MAX) indicator from Alpha158
Names: 
---
0022
Type: mfi
Expression: mfi = 100 - 100 / (1 + money_flow_ratio), money_flow_ratio = ts_mean(positive_money_flow, period) / ts_mean(negative_money_flow, period)
Description: Money Flow Index (MFI) indicator
Names: mfi
---
0023
Type: min
Expression: min_w = ts_min(close, w) / close
Description: Normalized Minimum (MIN) indicator from Alpha158
Names: 
---
0024
Type: obv
Expression: obv = cumsum(volume * sign(close - delay(close, 1)))
Description: On-Balance Volume (OBV) indicator
Names: obv
---
0025
Type: qtld
Expression: qtld_w = (close - close.rolling(w).quantile(0.2)) / close
Description: Lower Quantile (20%) indicator from Alpha158
Names: 
---
0026
Type: qtlu
Expression: qtlu_w = (close - close.rolling(w).quantile(0.8)) / close
Description: Upper Quantile (80%) indicator from Alpha158
Names: 
---
0027
Type: rank
Expression: rank_w = ts_rank(close, w) / w
Description: Rolling Rank indicator from Alpha158
Names: 
---
0028
Type: roc
Expression: roc_w = close.shift(w) / close
Description: Rate of Change (ROC) indicator from Alpha158
Names: 
---
0029
Type: rsi
Expression: rsi = 100 - 100 / (1 + rs), rs = ts_mean(gain, period) / ts_mean(loss, period)
Description: Relative Strength Index (RSI) indicator
Names: rsi_14
---
0030
Type: rsv
Expression: rsv_w = (close - min(low, close.shift(w))) / (max(high, close.shift(w)) - min(low, close.shift(w)))
Description: Raw Stochastic Value (RSV) indicator from Alpha158
Names: 
---
0031
Type: sma
Expression: sma = ts_mean(close, period)
Description: Simple Moving Average (SMA) indicator
Names: sma_20, sma_50
---
0032
Type: std
Expression: std_w = ts_std_dev(close, w) / close
Description: Normalized Standard Deviation (STD) indicator from Alpha158
Names: 
---
0033
Type: sum
Expression: sump_w = ts_sum(pos_ret, w) / ts_sum(abs_ret, w), sumn_w = 1 - sump_w, sumd_w = 2 * sump_w - 1
Description: Sum of positive/absolute returns indicators from Alpha158
Names: 
---
0034
Type: vsum
Expression: vsump_w = ts_sum(pos_vol_chg, w) / ts_sum(abs_vol_chg, w), vsumn_w = 1 - vsump_w, vsumd_w = 2 * vsump_w - 1
Description: Volume Sum factors from Alpha158
Names: 
---
0035
Type: vma
Expression: vma_w = ts_mean(volume, w) / volume
Description: Normalized Volume Moving Average (VMA) indicator from Alpha158
Names: 
---
0036
Type: vstd
Expression: vstd_w = ts_std_dev(volume, w) / volume
Description: Normalized Volume Standard Deviation (VSTD) indicator from Alpha158
Names: 
---
0037
Type: wvma
Expression: wvma_w = ts_std_dev(abs(ret)*vol, w) / ts_mean(abs(ret)*vol, w)
Description: Weighted Volume Moving Average indicator from Alpha158
Names: 
