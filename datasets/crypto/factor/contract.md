0001
Type: atr
Expression: atr = ts_mean(max(high - low, abs(high - delay(close, 1)), abs(low - delay(close, 1))), period)
Description: Average True Range (ATR) indicator
Names: atr_14
---
0002
Type: bb
Expression: bb_upper = add(ts_mean(close, period), multiply(ts_stddev(close, period), nbdev)), bb_middle = ts_mean(close, period), bb_lower = add(ts_mean(close, period), multiply(ts_stddev(close, period), -nbdev))
Description: Bollinger Bands (BB) indicator
Names: bb_upper_20, bb_middle_20, bb_lower_20
---
0003
Type: beta
Expression: beta_w = (close.shift(w) - close) / (w * close)
Description: BETA indicator from Alpha158
Names: beta_5, beta_10, beta_20, beta_30, beta_60
---
0004
Type: cci
Expression: cci = divide(typical_price - ts_mean(typical_price, period), multiply(ts_stddev(typical_price, period), 0.015)), typical_price = divide(add(add(high, low), close), 3)
Description: Commodity Channel Index (CCI) indicator
Names: cci_14
---
0005
Type: cnt
Expression: cntp_w = count(ret > 0, w)/w, cntn_w = count(ret < 0, w)/w, cntd_w = cntp_w - cntn_w
Description: Count of positive/negative returns indicators from Alpha158
Names: cntp_5, cntn_5, cntd_5, cntp_10, cntn_10, cntd_10, cntp_20, cntn_20, cntd_20, cntp_30, cntn_30, cntd_30, cntp_60, cntn_60, cntd_60
---
0006
Type: cord
Expression: cord_w = ts_corr(close/close.shift(1), log(volume/volume.shift(1)+1), w)
Description: Rolling Correlation between Close Change and Volume Change from Alpha158
Names: cord_5, cord_10, cord_20, cord_30, cord_60
---
0007
Type: corr
Expression: corr_w = ts_corr(close, log(volume + 1), w)
Description: Rolling Correlation between Close and Log Volume from Alpha158
Names: corr_5, corr_10, corr_20, corr_30, corr_60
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
Names: imax_5, imax_10, imax_20, imax_30, imax_60
---
0010
Type: imin
Expression: imin_w = argmin(low, w) / w
Description: Rolling Argmin of Low indicator from Alpha158
Names: imin_5, imin_10, imin_20, imin_30, imin_60
---
0011
Type: imxd
Expression: imxd_w = (argmax(high, w) - argmin(low, w)) / w
Description: Rolling Argmax/Argmin difference indicator from Alpha158
Names: imxd_5, imxd_10, imxd_20, imxd_30, imxd_60
---
0012
Type: kdj
Expression: stoch_k = ts_mean(rsv, slowk_period), stoch_d = ts_mean(stoch_k, slowd_period), rsv = multiply(divide(close - ts_min(low, period), ts_max(high, period) - ts_min(low, period)), 100)
Description: KDJ (Stochastic Oscillator) indicator
Names: stoch_k_14, stoch_d_14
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
Names: ma_5, ma_10, ma_20, ma_30, ma_60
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
Names: max_5, max_10, max_20, max_30, max_60
---
0022
Type: mfi
Expression: mfi = 100 - 100 / (1 + money_flow_ratio), money_flow_ratio = ts_mean(positive_money_flow, period) / ts_mean(negative_money_flow, period)
Description: Money Flow Index (MFI) indicator
Names: mfi_14
---
0023
Type: min
Expression: min_w = ts_min(close, w) / close
Description: Normalized Minimum (MIN) indicator from Alpha158
Names: min_5, min_10, min_20, min_30, min_60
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
Names: qtld_5, qtld_10, qtld_20, qtld_30, qtld_60
---
0026
Type: qtlu
Expression: qtlu_w = (close - close.rolling(w).quantile(0.8)) / close
Description: Upper Quantile (80%) indicator from Alpha158
Names: qtlu_5, qtlu_10, qtlu_20, qtlu_30, qtlu_60
---
0027
Type: rank
Expression: rank_w = ts_rank(close, w) / w
Description: Rolling Rank indicator from Alpha158
Names: rank_5, rank_10, rank_20, rank_30, rank_60
---
0028
Type: roc
Expression: roc_w = close.shift(w) / close
Description: Rate of Change (ROC) indicator from Alpha158
Names: roc_5, roc_10, roc_20, roc_30, roc_60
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
Names: rsv_5, rsv_10, rsv_20, rsv_30, rsv_60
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
Names: std_5, std_10, std_20, std_30, std_60
---
0033
Type: sum
Expression: sump_w = ts_sum(pos_ret, w) / ts_sum(abs_ret, w), sumn_w = 1 - sump_w, sumd_w = 2 * sump_w - 1
Description: Sum of positive/absolute returns indicators from Alpha158
Names: sump_5, sumn_5, sumd_5, sump_10, sumn_10, sumd_10, sump_20, sumn_20, sumd_20, sump_30, sumn_30, sumd_30, sump_60, sumn_60, sumd_60
---
0034
Type: vsum
Expression: vsump_w = ts_sum(pos_vol_chg, w) / ts_sum(abs_vol_chg, w), vsumn_w = 1 - vsump_w, vsumd_w = 2 * vsump_w - 1
Description: Volume Sum factors from Alpha158
Names: vsump_5, vsumn_5, vsumd_5, vsump_10, vsumn_10, vsumd_10, vsump_20, vsumn_20, vsumd_20, vsump_30, vsumn_30, vsumd_30, vsump_60, vsumn_60, vsumd_60
---
0035
Type: vma
Expression: vma_w = ts_mean(volume, w) / volume
Description: Normalized Volume Moving Average (VMA) indicator from Alpha158
Names: vma_5, vma_10, vma_20, vma_30, vma_60
---
0036
Type: vstd
Expression: vstd_w = ts_std_dev(volume, w) / volume
Description: Normalized Volume Standard Deviation (VSTD) indicator from Alpha158
Names: vstd_5, vstd_10, vstd_20, vstd_30, vstd_60
---
0037
Type: wvma
Expression: wvma_w = ts_std_dev(abs(ret)*vol, w) / ts_mean(abs(ret)*vol, w)
Description: Weighted Volume Moving Average indicator from Alpha158
Names: wvma_5, wvma_10, wvma_20, wvma_30, wvma_60
