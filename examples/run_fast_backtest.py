"""
快速回测脚本 — 使用 FastSimClient 全内存环境

用法:
  python examples/run_fast_backtest.py \\
      --strategy adaptive_trend_fusion \\
      --start 2026-02-16T00:00 --end 2026-02-24T00:00

  python examples/run_fast_backtest.py \\
      --strategy momentum_breakout --symbol ETHUSDT --balance 5000

  python examples/run_fast_backtest.py --list-strategies
"""

import argparse
import asyncio
import csv
import json
import math
import os
import sys
import time
import traceback
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.logger import logger
from src.api.binance.fast_simulated_client import (
    FastSimClient,
    download_bars,
    download_funding_rates,
    load_bars_from_sqlite,
)

# ---------------------------------------------------------------------------
STRATEGIES = {
    "adaptive_trend_fusion":       "保守多因子趋势跟踪 (ADX>20, 5-10x)",
    "adaptive_trend_fusion_light": "轻量趋势融合 (SMA200+EMA, 5x)",
    "mean_reversion":              "均值回归 (ADX<22, 震荡, 3-5x)",
    "funding_rate_arbitrage":      "资金费率套利 (极端费率, 2-3x)",
    "momentum_breakout":           "动量突破 (波动率压缩, 5-8x)",
    "volatility_grid":             "波动率网格 (ADX<25, 2-3x)",
    "multi_timeframe_confluence":  "多时间框架共振 (5-7x)",
    "liquidation_cascade":         "清算瀑布猎杀 (5-8x)",
    "agent_futures":               "LLM Agent 元策略",
}

FACTOR_NAMES = [
    'adx', 'atr', 'atr_percentile', 'bb', 'bb_width', 'beta', 'candle_shape',
    'cci', 'chop', 'cnt', 'cord', 'corr', 'ema', 'er', 'funding_percentile',
    'funding_volatility', 'hurst', 'imax', 'imin', 'imxd', 'kc', 'kdj',
    'klen', 'klow', 'kmid', 'ksft', 'kup', 'logvol', 'ma', 'macd', 'max',
    'mfi', 'min', 'obv', 'price_acceleration', 'qtld', 'qtlu', 'rank', 'roc',
    'rsi', 'rsv', 'sma', 'std', 'stoch_rsi', 'sum', 'ttm_squeeze', 'vma',
    'vstd', 'vsum', 'vwap', 'wvma', 'zscore_price', 'kama', 'hma', 'supertrend',
]

_FUNDING_STRATEGIES = {"funding_rate_arbitrage", "agent_futures"}


# ---------------------------------------------------------------------------
# Strategy init
# ---------------------------------------------------------------------------

async def init_strategy(name: str):
    from src.factor import factor_manager
    from src.strategy import strategy_manager
    from src.model import model_manager

    log_dir = ROOT / "workdir" / "fast_backtest_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.initialize(config=Namespace(log_path=str(log_dir / "backtest.log")))

    await model_manager.initialize()
    await factor_manager.initialize(factor_names=FACTOR_NAMES)
    await strategy_manager.initialize(strategy_names=[name])

    strategy = await strategy_manager.get(name)
    if strategy is None:
        raise ValueError(f"Strategy '{name}' not found")
    return strategy


# ---------------------------------------------------------------------------
# Backtest loop
# ---------------------------------------------------------------------------

async def run_backtest(
    client: FastSimClient,
    strategy_name: str,
    symbol: str,
    all_bars: List[dict],
    ohlcv_window: int = 400,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """逐 bar 回测, 返回统计结果。"""

    strategy = await init_strategy(strategy_name)
    sym = symbol.upper()
    needs_funding = strategy_name in _FUNDING_STRATEGIES
    initial_equity = client._initial_balance

    total_bars = len(all_bars)
    total_orders = 0
    errors = 0
    decisions: List[dict] = []
    bar_records: List[dict] = []

    logger.info(f"\n{'='*55}")
    logger.info(f"  {strategy_name}  {sym}  ({total_bars} bars)")
    logger.info(f"  {all_bars[0]['timestamp']} → {all_bars[-1]['timestamp']}")
    logger.info(f"  Balance: {initial_equity} USDT")
    logger.info(f"{'='*55}\n")

    t0 = time.perf_counter()

    for i, bar in enumerate(all_bars):
        ts = bar["timestamp"]

        # 1. 喂 bar + 处理 TP/SL/强平
        client.set_current_bar(sym, bar)
        client.set_current_timestamp(ts)
        filled = client.process_bar(sym, bar)

        last_exit_price: Optional[float] = None
        for fo in filled:
            if fo.get("type") != "LIQUIDATION":
                avg = fo.get("avgPrice")
                if avg:
                    last_exit_price = float(avg)

        # 2. 构建策略窗口
        w0 = max(0, i - ohlcv_window + 1)
        window_bars = all_bars[w0:i + 1]
        if len(window_bars) < 30:
            continue

        df = pd.DataFrame(window_bars)
        for col in ("open", "high", "low", "close", "volume"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # 3. 读取仓位 & 权益
        current_pos = 0.0
        for p in client.get_positions():
            if p.get("symbol", "").upper() == sym:
                current_pos = float(p.get("positionAmt", 0))
                break

        stats = client.get_simulated_stats()
        equity = float(stats.get("equity", initial_equity))

        # 4. 调用策略
        call_kw: Dict[str, Any] = {
            "current_pos": current_pos,
            "equity": equity,
            "last_exit_price": last_exit_price,
        }
        if needs_funding:
            rows = client.get_market_data(sym, window=1)
            fr = 0.0001
            if rows and rows[-1].get("funding_rate") is not None:
                fr = float(rows[-1]["funding_rate"])
            call_kw["funding_rate"] = fr

        try:
            result = await strategy(df, **call_kw)
        except Exception as e:
            errors += 1
            if errors <= 5:
                logger.info(f"  [{ts}] STRATEGY ERROR: {e}")
            continue

        signal = result.get("signal", "HOLD")
        order = result.get("order")
        leverage = result.get("leverage", 1)
        factors_json = result.get("factors_json") or ""

        # 5. 下单
        if order and signal != "HOLD" and not dry_run:
            try:
                from src.api.binance.types import FuturesOrderWithTPSLRequest, OrderSide
                req = FuturesOrderWithTPSLRequest(
                    symbol=order["symbol"],
                    side=OrderSide(order["side"]),
                    quantity=order["quantity"],
                    signal=signal,
                    leverage=leverage if leverage > 0 else None,
                    take_profit=order.get("take_profit"),
                    stop_loss=order.get("stop_loss"),
                    tp_sl_mode=order.get("tp_sl_mode", "PRICE"),
                    reduce_only=order.get("reduce_only"),
                )
                ores = client.place_order_with_tpsl(req)
                main_o = ores.get("main_order", {})

                if main_o.get("status") != "REJECTED":
                    total_orders += 1
                    fill_price = float(main_o.get("avgPrice", 0))

                    if hasattr(strategy, "_trade_state") and not order.get("reduce_only"):
                        strategy._trade_state.update_from_fill(fill_price, leverage)

                    pos_after = 0.0
                    for p in client.get_positions():
                        if p.get("symbol", "").upper() == sym:
                            pos_after = float(p.get("positionAmt", 0) or 0)
                            break

                    logger.info(
                        f"  {signal:5s} @ {fill_price:.2f}, "
                        f"qty={order['quantity']}, lev={leverage}x, "
                        f"pos={current_pos:+.4f}→{pos_after:+.4f}"
                    )
            except Exception as e:
                errors += 1
                if errors <= 10:
                    logger.info(f"  ORDER ERROR: {e}")

        # 6. 追踪止损
        trailing = result.get("trailing_stop", {})
        if (trailing.get("should_update") and trailing.get("sl_price")
                and not dry_run and current_pos != 0):
            try:
                close_side = "SELL" if current_pos > 0 else "BUY"
                client._cancel_existing_tpsl(sym, close_side)
                client.place_conditional_order(
                    symbol=sym, side=close_side,
                    order_type="STOP_MARKET",
                    stop_price=trailing["sl_price"],
                    close_position=True,
                )
            except Exception:
                pass

        # 7. 逐 bar 记录
        bst = client.get_simulated_stats()
        bar_eq = float(bst.get("equity", equity))
        cum_ret = (bar_eq / initial_equity - 1.0) * 100 if initial_equity > 0 else 0
        br: Dict[str, Any] = {
            "timestamp": ts,
            "open": bar["open"], "high": bar["high"],
            "low": bar["low"], "close": bar["close"],
            "volume": bar.get("volume"),
            "signal": signal, "equity": round(bar_eq, 4),
            "cumulative_return_pct": round(cum_ret, 4),
        }
        if factors_json:
            try:
                fd = json.loads(factors_json)
                if isinstance(fd, dict):
                    br.update(fd)
            except Exception:
                pass
        bar_records.append(br)

        # Progress
        if (i + 1) % 500 == 0 or i == total_bars - 1:
            elapsed = time.perf_counter() - t0
            bps = (i + 1) / elapsed if elapsed > 0 else 0
            pnl = bar_eq - initial_equity
            pnl_pct = pnl / initial_equity * 100 if initial_equity > 0 else 0
            logger.info(
                f"  {i+1}/{total_bars} "
                f"({(i+1)/total_bars*100:.1f}%)  "
                f"Eq:{bar_eq:.2f} ({pnl:+.1f} {pnl_pct:+.1f}%)  "
                f"{bps:.0f} bars/s"
            )

    elapsed = time.perf_counter() - t0
    st = client.get_simulated_stats()
    final_eq = st.get("equity", 0)
    total_pnl = final_eq - initial_equity

    # ── Stats ──
    pnl_vals = [float(t.get("realized_pnl", 0)) for t in client.trade_history
                if t.get("realized_pnl") is not None and float(t.get("realized_pnl", 0)) != 0]
    wins = [p for p in pnl_vals if p > 0]
    losses = [p for p in pnl_vals if p < 0]
    win_rate = len(wins) / len(pnl_vals) * 100 if pnl_vals else 0

    # Sharpe
    daily: Dict[str, float] = {}
    for r in bar_records:
        day = str(r.get("timestamp", ""))[:10]
        eq = r.get("equity")
        if eq is not None:
            daily[day] = float(eq)
    rets = []
    days = sorted(daily)
    for j in range(1, len(days)):
        prev, curr = daily[days[j - 1]], daily[days[j]]
        if prev > 0:
            rets.append((curr - prev) / prev)
    sharpe = 0.0
    if len(rets) > 1:
        mr = sum(rets) / len(rets)
        sr = math.sqrt(sum((r - mr) ** 2 for r in rets) / (len(rets) - 1))
        if sr > 0:
            sharpe = (mr / sr) * math.sqrt(365)

    # Max DD
    max_dd = 0.0
    if bar_records:
        peak = float(bar_records[0].get("equity", initial_equity))
        for r in bar_records:
            eq = float(r.get("equity", 0))
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak if peak > 0 else 0
            max_dd = max(max_dd, dd)

    summary = {
        "strategy": strategy_name, "symbol": sym,
        "total_bars": total_bars, "total_orders": total_orders,
        "initial_balance": initial_equity,
        "final_equity": round(final_eq, 4),
        "total_pnl": round(total_pnl, 4),
        "total_pnl_pct": round(total_pnl / initial_equity * 100, 4) if initial_equity else 0,
        "total_fee": round(st.get("total_fee", 0), 4),
        "liquidations": st.get("liquidation_count", 0),
        "sharpe": round(sharpe, 4),
        "max_dd_pct": round(max_dd * 100, 4),
        "win_rate": round(win_rate, 2),
        "elapsed": round(elapsed, 2),
        "bars_per_sec": round(total_bars / elapsed) if elapsed > 0 else 0,
        "bar_records": bar_records,
    }

    logger.info(f"\n{'='*55}")
    logger.info(f"  DONE  {elapsed:.1f}s  ({total_bars/elapsed:.0f} bars/s)")
    logger.info(f"  {initial_equity:.2f} → {final_eq:.2f}  ({total_pnl:+.2f}, {summary['total_pnl_pct']:+.2f}%)")
    logger.info(f"  Orders: {total_orders}  Fee: {st.get('total_fee',0):.4f}  Liqs: {st.get('liquidation_count',0)}")
    logger.info(f"  Sharpe: {sharpe:.4f}  MaxDD: {max_dd*100:.2f}%  WinRate: {win_rate:.1f}%")
    logger.info(f"{'='*55}\n")

    return summary


# ---------------------------------------------------------------------------
# CSV export helper
# ---------------------------------------------------------------------------

def _write_csv(path, records: List[dict]):
    if not records:
        return
    keys: List[str] = []
    seen: set = set()
    for rec in records:
        for k in rec:
            if k not in seen:
                keys.append(k)
                seen.add(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)


# ---------------------------------------------------------------------------
# Report (charts + CSV + Markdown) — 与 run_binance_sim_backtest 同款画图
# ---------------------------------------------------------------------------

def generate_report(
    args,
    result: Dict[str, Any],
    trades_rows: List[dict],
    all_bars: List[dict],
) -> str:
    """生成回测报告: CSV + 图表 + Markdown, 数据全部来自内存。"""

    ts_str = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    report_dir = (
        ROOT / "workdir" / "fast_backtest_reports"
        / f"{args.strategy}_{args.symbol}_{ts_str}"
    )
    report_dir.mkdir(parents=True, exist_ok=True)

    bar_records: List[dict] = result.get("bar_records", [])
    initial_equity = result.get("initial_balance", args.balance)
    final_equity = result.get("final_equity", initial_equity)
    total_return_pct = (
        (final_equity - initial_equity) / initial_equity * 100
        if initial_equity > 0 else 0.0
    )

    # ── 1. CSV ─────────────────────────────────────────────────────────
    if trades_rows:
        _write_csv(str(report_dir / "trades.csv"), trades_rows)
    if bar_records:
        _write_csv(str(report_dir / "trading_log.csv"), bar_records)

    # ── 2. Metrics ─────────────────────────────────────────────────────

    def _f(x, d=0.0):
        try:
            return float(x) if x is not None else d
        except Exception:
            return d

    eps = 1e-12

    # Duration
    duration_days = 0.0
    if all_bars:
        try:
            dt_s = datetime.strptime(all_bars[0]["timestamp"], "%Y-%m-%d %H:%M:%S")
            dt_e = datetime.strptime(all_bars[-1]["timestamp"], "%Y-%m-%d %H:%M:%S")
            duration_days = (dt_e - dt_s).total_seconds() / 86400
        except Exception:
            duration_days = len(all_bars) / 1440
    annualized_return = (
        total_return_pct / 100 * 365 / duration_days * 100
        if duration_days > 0 else 0.0
    )

    # Trade classification
    open_events: List[dict] = []
    close_events: List[dict] = []
    pnl_trades: List[dict] = []
    for t in trades_rows:
        pb = _f(t.get("position_before", 0))
        pa = _f(t.get("position_after", 0))
        rp = t.get("realized_pnl")
        if abs(pb) < eps and abs(pa) > eps:
            open_events.append(t)
        if abs(pb) > eps and abs(pa) < eps:
            close_events.append(t)
        if rp is not None:
            try:
                if float(rp) != 0:
                    pnl_trades.append(t)
            except Exception:
                pass

    pnl_values = [float(t["realized_pnl"]) for t in pnl_trades]
    wins = [p for p in pnl_values if p > 0]
    losses = [p for p in pnl_values if p < 0]
    n_pnl = len(pnl_values)
    win_rate = len(wins) / n_pnl * 100 if n_pnl > 0 else 0.0
    total_pnl = sum(pnl_values)
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
    total_fee = sum(_f(t.get("fee", 0)) for t in trades_rows)

    # Sharpe
    daily_returns: List[float] = []
    if bar_records:
        daily_eq: Dict[str, float] = {}
        for r in bar_records:
            day = str(r.get("timestamp", ""))[:10]
            eq_val = r.get("equity")
            if eq_val is not None:
                daily_eq[day] = float(eq_val)
        sorted_days = sorted(daily_eq)
        for j in range(1, len(sorted_days)):
            prev = daily_eq[sorted_days[j - 1]]
            curr = daily_eq[sorted_days[j]]
            if prev > 0:
                daily_returns.append((curr - prev) / prev)
    sharpe = 0.0
    if len(daily_returns) > 1:
        mr = sum(daily_returns) / len(daily_returns)
        sr = math.sqrt(sum((r - mr) ** 2 for r in daily_returns) / (len(daily_returns) - 1))
        if sr > 0:
            sharpe = (mr / sr) * math.sqrt(365)

    # Max drawdown
    max_dd = 0.0
    max_dd_start = max_dd_end = ""
    if bar_records:
        peak_eq = float(bar_records[0].get("equity", initial_equity))
        peak_ts = str(bar_records[0].get("timestamp", ""))
        for r in bar_records:
            eq = float(r.get("equity", 0))
            ts_r = str(r.get("timestamp", ""))
            if eq > peak_eq:
                peak_eq = eq
                peak_ts = ts_r
            else:
                dd = (peak_eq - eq) / peak_eq if peak_eq > 0 else 0.0
                if dd > max_dd:
                    max_dd = dd
                    max_dd_start = peak_ts
                    max_dd_end = ts_r

    # Consecutive streaks
    max_cw = max_cl = cur_cw = cur_cl = 0
    for p in pnl_values:
        if p > 0:
            cur_cw += 1; cur_cl = 0
            max_cw = max(max_cw, cur_cw)
        elif p < 0:
            cur_cl += 1; cur_cw = 0
            max_cl = max(max_cl, cur_cl)

    # Daily PnL
    daily_pnl: Dict[str, float] = {}
    for t in pnl_trades:
        day = t["timestamp"][:10]
        daily_pnl[day] = daily_pnl.get(day, 0.0) + float(t["realized_pnl"])

    long_opens = sum(1 for t in open_events if _f(t.get("position_after", 0)) > 0)
    short_opens = sum(1 for t in open_events if _f(t.get("position_after", 0)) < 0)

    # Trade pairs
    trade_pairs: List[dict] = []
    current_entry: Optional[dict] = None
    for t in sorted(trades_rows, key=lambda x: x["timestamp"]):
        pb = _f(t.get("position_before", 0))
        pa = _f(t.get("position_after", 0))
        if abs(pb) < eps and abs(pa) > eps:
            current_entry = {
                "entry_ts": t["timestamp"],
                "side": "LONG" if pa > 0 else "SHORT",
                "entry_price": _f(t.get("entry_price"), _f(t.get("price", 0))),
            }
        rp = t.get("realized_pnl")
        if current_entry is not None and rp is not None:
            try:
                pnl_v = float(rp)
            except Exception:
                pnl_v = 0.0
            if pnl_v != 0.0:
                try:
                    dt_in = datetime.strptime(current_entry["entry_ts"], "%Y-%m-%d %H:%M:%S")
                    dt_out = datetime.strptime(t["timestamp"], "%Y-%m-%d %H:%M:%S")
                    trade_pairs.append({
                        "entry_ts": current_entry["entry_ts"],
                        "exit_ts": t["timestamp"],
                        "side": current_entry["side"],
                        "entry_price": float(current_entry["entry_price"] or 0),
                        "exit_price": _f(t.get("exit_price"), _f(t.get("price", 0))),
                        "pnl": pnl_v,
                        "hold_mins": (dt_out - dt_in).total_seconds() / 60,
                        "exit_type": t.get("order_type", ""),
                    })
                except Exception:
                    pass
        if abs(pb) > eps and abs(pa) < eps:
            current_entry = None

    # ── 3. Charts ──────────────────────────────────────────────────────
    price_png = report_dir / "price_trades.png"
    equity_png = report_dir / "equity_curve.png"
    charts_ok = {"price": False, "equity": False}

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import matplotlib.gridspec as gridspec

        C = dict(
            bg="#0d1117", panel="#161b22", grid="#21262d", border="#30363d",
            text="#e6edf3", subtext="#8b949e", price="#c9d1d9",
            long_mk="#3fb950", short_mk="#f85149", close_mk="#d29922",
            fill_l="#238636", fill_s="#da3633",
            eq_line="#58a6ff", eq_pos="#1f6feb", eq_neg="#da3633",
            pnl_pos="#3fb950", pnl_neg="#f85149", init_ln="#6e7681",
        )

        def _style_ax(ax):
            ax.set_facecolor(C["panel"])
            ax.tick_params(colors=C["subtext"], labelsize=8, length=3)
            ax.xaxis.label.set_color(C["subtext"])
            ax.yaxis.label.set_color(C["subtext"])
            for spine in ax.spines.values():
                spine.set_edgecolor(C["border"])
                spine.set_linewidth(0.6)
            ax.grid(True, color=C["grid"], linewidth=0.5, linestyle="-", alpha=1.0)
            ax.set_axisbelow(True)

        log_df = pd.DataFrame(bar_records) if bar_records else pd.DataFrame()
        if not log_df.empty and "timestamp" in log_df.columns:
            log_df["timestamp"] = pd.to_datetime(log_df["timestamp"], errors="coerce")
            log_df = log_df.dropna(subset=["timestamp"]).sort_values("timestamp")
            log_df["close"] = pd.to_numeric(log_df["close"], errors="coerce")

        def _shade_position(ax, df):
            if "position" not in df.columns:
                return
            pos = df["position"].astype(float).fillna(0)
            ts_arr = df["timestamp"].values
            seg_start = seg_side = None
            for idx, (t_val, p_val) in enumerate(zip(ts_arr, pos)):
                side = 1 if p_val > 0 else (-1 if p_val < 0 else 0)
                if side != seg_side:
                    if seg_side and seg_start is not None:
                        clr = C["fill_l"] if seg_side == 1 else C["fill_s"]
                        ax.axvspan(seg_start, ts_arr[idx - 1], color=clr, alpha=0.08, linewidth=0)
                    seg_start, seg_side = t_val, side
            if seg_side and seg_start is not None:
                clr = C["fill_l"] if seg_side == 1 else C["fill_s"]
                ax.axvspan(seg_start, ts_arr[-1], color=clr, alpha=0.08, linewidth=0)

        # ── CHART 1: price + equity ───────────────────────────────
        if not log_df.empty:
            has_eq = "equity" in log_df.columns
            fig = plt.figure(figsize=(16, 9), facecolor=C["bg"])
            gs = gridspec.GridSpec(
                2 if has_eq else 1, 1, figure=fig,
                hspace=0.04, height_ratios=[3, 1] if has_eq else [1],
            )
            ax_p = fig.add_subplot(gs[0])
            _style_ax(ax_p)
            ax_p.plot(log_df["timestamp"], log_df["close"],
                      linewidth=1.0, color=C["price"], alpha=0.95, zorder=2)
            _shade_position(ax_p, log_df)

            MARKER_CFG = {
                "LONG": ("^", C["long_mk"], 120),
                "SHORT": ("v", C["short_mk"], 120),
                "CLOSE": ("o", C["close_mk"], 60),
            }
            decision_counter = 0
            for sig, (mk, clr, sz) in MARKER_CFG.items():
                sub = log_df[log_df["signal"] == sig]
                if sub.empty:
                    continue
                ax_p.scatter(sub["timestamp"], sub["close"],
                             marker=mk, color=clr, s=sz, zorder=5,
                             edgecolors="white", linewidths=0.5, alpha=1.0)
                for _, row in sub.iterrows():
                    above = sig != "SHORT"
                    ax_p.annotate(
                        f"{row['close']:,.0f}",
                        xy=(row["timestamp"], row["close"]),
                        xytext=(0, 7 if above else -7),
                        textcoords="offset points",
                        fontsize=7.5, color=clr, fontweight="bold",
                        ha="center", va="bottom" if above else "top", zorder=6,
                    )

            all_decisions = log_df[log_df["signal"].isin(["LONG", "SHORT", "CLOSE"])].copy()
            all_decisions = all_decisions.sort_values("timestamp").reset_index(drop=True)
            for seq, (_, row) in enumerate(all_decisions.iterrows(), 1):
                sig = row["signal"]
                clr = MARKER_CFG[sig][1]
                above = sig != "SHORT"
                y_off = 20 if above else -20
                ax_p.annotate(
                    f"#{seq}",
                    xy=(row["timestamp"], row["close"]),
                    xytext=(0, y_off),
                    textcoords="offset points",
                    fontsize=6.5, color=clr, fontweight="bold",
                    ha="center", va="bottom" if above else "top", zorder=7,
                )

            date_range = (
                f"{log_df['timestamp'].iloc[0].strftime('%Y-%m-%d')} "
                f"→ {log_df['timestamp'].iloc[-1].strftime('%Y-%m-%d')}"
            )
            ax_p.set_title(f"{args.strategy}   {args.symbol}   {date_range}",
                           color=C["text"], fontsize=11, fontweight="bold",
                           loc="left", pad=10)
            ax_p.set_ylabel("Price (USDT)", color=C["subtext"], fontsize=9)
            ax_p.xaxis.set_visible(False)

            legend_items = [
                mpatches.Patch(color=C["price"], label="Price"),
                plt.Line2D([], [], marker="^", color=C["long_mk"],
                           markerfacecolor=C["long_mk"], markersize=7,
                           linestyle="None", label="LONG"),
                plt.Line2D([], [], marker="v", color=C["short_mk"],
                           markerfacecolor=C["short_mk"], markersize=7,
                           linestyle="None", label="SHORT"),
                plt.Line2D([], [], marker="o", color=C["close_mk"],
                           markerfacecolor=C["close_mk"], markersize=5,
                           linestyle="None", label="CLOSE"),
                mpatches.Patch(color=C["fill_l"], alpha=0.4, label="Long held"),
                mpatches.Patch(color=C["fill_s"], alpha=0.4, label="Short held"),
            ]
            ax_p.legend(handles=legend_items, loc="upper right",
                        fontsize=7.5, framealpha=0.5,
                        facecolor=C["panel"], edgecolor=C["border"],
                        labelcolor=C["text"], ncol=3,
                        handlelength=1.2, handletextpad=0.5, columnspacing=1.0)

            if has_eq:
                ax_e = fig.add_subplot(gs[1], sharex=ax_p)
                _style_ax(ax_e)
                eq_s = log_df["equity"].astype(float)
                base = float(initial_equity)
                ax_e.plot(log_df["timestamp"], eq_s, color=C["eq_line"], linewidth=1.0, zorder=3)
                ax_e.fill_between(log_df["timestamp"], eq_s, base,
                                  where=(eq_s >= base), color=C["eq_pos"], alpha=0.25)
                ax_e.fill_between(log_df["timestamp"], eq_s, base,
                                  where=(eq_s < base), color=C["eq_neg"], alpha=0.25)
                ax_e.axhline(base, color=C["init_ln"], linewidth=0.7, linestyle="--", alpha=0.8)
                ax_e.set_ylabel("Equity", color=C["subtext"], fontsize=8)
                ax_e.tick_params(axis="x", labelsize=8, colors=C["subtext"])
                final_eq_v = float(eq_s.iloc[-1])
                pnl_pct_v = (final_eq_v / base - 1) * 100 if base else 0
                pnl_clr = C["pnl_pos"] if pnl_pct_v >= 0 else C["pnl_neg"]
                ax_e.annotate(
                    f"{pnl_pct_v:+.2f}%  ({final_eq_v:,.2f})",
                    xy=(log_df["timestamp"].iloc[-1], final_eq_v),
                    xytext=(-6, 6 if pnl_pct_v >= 0 else -6),
                    textcoords="offset points",
                    fontsize=8, color=pnl_clr, fontweight="bold", ha="right",
                    va="bottom" if pnl_pct_v >= 0 else "top",
                )
                fig.autofmt_xdate(rotation=0, ha="center")

            fig.patch.set_facecolor(C["bg"])
            fig.savefig(price_png, dpi=180, bbox_inches="tight",
                        facecolor=C["bg"], edgecolor="none")
            plt.close(fig)
            charts_ok["price"] = True

        # ── CHART 2: equity curve + per-trade PnL bars ────────────
        if not log_df.empty and "equity" in log_df.columns:
            eq_s = log_df["equity"].astype(float)
            cum_ret = log_df.get("cumulative_return_pct")
            if cum_ret is None:
                cum_ret = (eq_s / float(initial_equity) - 1.0) * 100.0 if initial_equity > 0 else eq_s * 0.0
            cum_ret = pd.to_numeric(cum_ret, errors="coerce")

            trade_pnl = [float(t.get("realized_pnl", 0) or 0)
                         for t in trades_rows
                         if float(t.get("realized_pnl", 0) or 0) != 0]
            has_trades = len(trade_pnl) > 0

            fig2 = plt.figure(figsize=(16, 7 if has_trades else 5), facecolor=C["bg"])
            gs2 = gridspec.GridSpec(
                2 if has_trades else 1, 1, figure=fig2, hspace=0.08,
                height_ratios=[3, 1] if has_trades else [1],
            )
            ax_eq = fig2.add_subplot(gs2[0])
            _style_ax(ax_eq)
            base = float(initial_equity)
            ax_eq.plot(log_df["timestamp"], eq_s,
                       color=C["eq_line"], linewidth=1.2, zorder=3, label="Equity")
            ax_eq.fill_between(log_df["timestamp"], eq_s, base,
                               where=(eq_s >= base), color=C["eq_pos"], alpha=0.20)
            ax_eq.fill_between(log_df["timestamp"], eq_s, base,
                               where=(eq_s < base), color=C["eq_neg"], alpha=0.25)
            ax_eq.axhline(base, color=C["init_ln"], linewidth=0.8, linestyle="--",
                          alpha=0.8, label=f"Initial ({base:,.0f})")

            ax_r = ax_eq.twinx()
            ax_r.plot(log_df["timestamp"], cum_ret,
                      color="#7c3aed", linewidth=0.8, alpha=0.6, linestyle="-", label="Return %")
            ax_r.axhline(0, color=C["grid"], linewidth=0.4)
            ax_r.set_ylabel("Return (%)", color=C["subtext"], fontsize=8)
            ax_r.tick_params(colors=C["subtext"], labelsize=7)
            for s in ax_r.spines.values():
                s.set_edgecolor(C["border"])
            ax_r.set_facecolor(C["panel"])

            ax_eq.set_title(f"{args.strategy}   {args.symbol}   Equity Curve",
                            color=C["text"], fontsize=11, fontweight="bold",
                            loc="left", pad=10)
            ax_eq.set_ylabel("Equity (USDT)", color=C["subtext"], fontsize=9)
            ax_eq.xaxis.set_visible(False)
            h1, l1 = ax_eq.get_legend_handles_labels()
            h2, l2 = ax_r.get_legend_handles_labels()
            ax_eq.legend(h1 + h2, l1 + l2, loc="upper left",
                         fontsize=7.5, framealpha=0.4,
                         facecolor=C["panel"], edgecolor=C["border"],
                         labelcolor=C["text"])

            if has_trades:
                ax_bar = fig2.add_subplot(gs2[1])
                _style_ax(ax_bar)
                bar_clrs = [C["pnl_pos"] if p >= 0 else C["pnl_neg"] for p in trade_pnl]
                xs = range(len(trade_pnl))
                ax_bar.bar(xs, trade_pnl, color=bar_clrs, alpha=0.9, width=0.6)
                ax_bar.axhline(0, color=C["init_ln"], linewidth=0.6)
                ax_bar.set_ylabel("Trade PnL", color=C["subtext"], fontsize=8)
                ax_bar.set_xlabel(f"Trades (n={len(trade_pnl)})", color=C["subtext"], fontsize=8)
                ax_bar.set_xticks(list(xs))
                ax_bar.set_xticklabels([str(k + 1) for k in xs], fontsize=7, color=C["subtext"])
                for k, pv in enumerate(trade_pnl):
                    ax_bar.text(k, pv + (0.04 if pv >= 0 else -0.04),
                                f"{pv:+.2f}",
                                ha="center", va="bottom" if pv >= 0 else "top",
                                fontsize=6.5,
                                color=C["pnl_pos"] if pv >= 0 else C["pnl_neg"],
                                fontweight="bold")

            fig2.patch.set_facecolor(C["bg"])
            fig2.autofmt_xdate(rotation=0, ha="center")
            fig2.savefig(equity_png, dpi=180, bbox_inches="tight",
                         facecolor=C["bg"], edgecolor="none")
            plt.close(fig2)
            charts_ok["equity"] = True

    except Exception:
        traceback.print_exc()

    # ── 4. Markdown report ─────────────────────────────────────────────
    md: List[str] = []
    md.append("## Fast Backtest Report")
    md.append("")
    md.append(f"- **Strategy**: `{args.strategy}`")
    md.append(f"- **Symbol**: `{args.symbol}`")
    md.append(f"- **Interval**: `{args.interval}`")
    md.append(f"- **Period**: `{args.start}` → `{args.end}`")
    md.append("")

    def _md_table(headers, rows):
        out = ["| " + " | ".join(headers) + " |"]
        out.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for r in rows:
            out.append("| " + " | ".join(r) + " |")
        return out

    md.append("## Summary")
    md.extend(_md_table(["Metric", "Value"], [
        ["Initial equity", f"{initial_equity:.4f}"],
        ["Final equity", f"{final_equity:.4f}"],
        ["Total return (%)", f"{total_return_pct:+.4f}"],
        ["Annualized return (%)", f"{annualized_return:+.4f}"],
        ["Sharpe (ann.)", f"{sharpe:.4f}"],
        ["Max drawdown (%)", f"{max_dd * 100:.4f}"],
        ["Profit factor", f"{profit_factor:.4f}" if profit_factor < 9999 else "∞"],
        ["Win rate (%)", f"{win_rate:.2f}"],
        ["Trades", f"{n_pnl}"],
        ["Fees", f"{total_fee:.4f}"],
        ["Max consec. wins", str(max_cw)],
        ["Max consec. losses", str(max_cl)],
        ["Long opens", str(long_opens)],
        ["Short opens", str(short_opens)],
    ]))
    md.append("")

    if charts_ok["price"] or charts_ok["equity"]:
        md.append("## Charts")
        if charts_ok["price"]:
            md.append(f"![Price]({price_png.name})")
            md.append("")
        if charts_ok["equity"]:
            md.append(f"![Equity]({equity_png.name})")
            md.append("")

    if daily_pnl:
        md.append("## Daily PnL")
        md.extend(_md_table(["Date", "PnL", "Direction"], [
            [day, f"{p:+.4f}", "PROFIT" if p > 0 else ("LOSS" if p < 0 else "FLAT")]
            for day, p in sorted(daily_pnl.items())
        ]))
        md.append("")

    if trade_pairs:
        md.append("## Trade Pairs")
        md.extend(_md_table(
            ["#", "Entry", "Exit", "Dir", "EntryPx", "ExitPx", "Hold(min)", "PnL", "ExitType"],
            [[str(i+1), p["entry_ts"], p["exit_ts"], p["side"],
              f"{p['entry_price']:.2f}", f"{p['exit_price']:.2f}",
              f"{p['hold_mins']:.0f}", f"{p['pnl']:+.4f}", str(p.get("exit_type", ""))]
             for i, p in enumerate(trade_pairs)]
        ))
        md.append("")

    with open(report_dir / "report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    logger.info(f"\n{'='*60}")
    logger.info(f"  REPORT → {report_dir}")
    logger.info(f"    trades.csv       : {len(trades_rows)} rows")
    logger.info(f"    trading_log.csv  : {len(bar_records)} rows")
    if charts_ok["price"]:
        logger.info(f"    price_trades.png")
    if charts_ok["equity"]:
        logger.info(f"    equity_curve.png")
    logger.info(f"    report.md")
    logger.info(f"{'='*60}\n")

    return str(report_dir)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="快速回测 (FastSimClient, 全内存)")
    p.add_argument("--strategy", "-s", default="adaptive_trend_fusion",
                    choices=list(STRATEGIES.keys()))
    p.add_argument("--start", default="2026-02-16T00:00:00")
    p.add_argument("--end", default="2026-02-26T00:00:00")
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--interval", default="1m",
                    choices=["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h"])
    p.add_argument("--balance", type=float, default=1000.0)
    p.add_argument("--fee-rate", type=float, default=0.0004)
    p.add_argument("--default-funding-rate", type=float, default=0.0001)
    p.add_argument("--slippage-bps-market", type=float, default=0.0)
    p.add_argument("--slippage-bps-conditional", type=float, default=0.0)
    p.add_argument("--window", type=int, default=400)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-report", action="store_true")
    p.add_argument("--data-source", default="binance", choices=["binance", "sqlite"])
    p.add_argument("--db-path", default="")
    p.add_argument("--list-strategies", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    if args.list_strategies:
        print("\nAvailable strategies:\n")
        for name, desc in STRATEGIES.items():
            print(f"  {name:35s} {desc}")
        return

    start_dt = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
    end_dt = datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc)

    # ── 1. 创建环境 ──
    client = FastSimClient(
        initial_balance_usdt=args.balance,
        symbols=[args.symbol],
        fee_rate=args.fee_rate,
        default_funding_rate=args.default_funding_rate,
        slippage_bps_market=args.slippage_bps_market,
        slippage_bps_conditional=args.slippage_bps_conditional,
    )

    # ── 2. 加载数据 ──
    if args.data_source == "sqlite":
        db_path = args.db_path or str(
            ROOT / "workdir" / "binance_backtest_data" / "shared.db")
        bars = load_bars_from_sqlite(
            db_path, args.symbol,
            start_dt.strftime("%Y-%m-%d %H:%M:%S"),
            end_dt.strftime("%Y-%m-%d %H:%M:%S"),
        )
    else:
        bars = download_bars(args.symbol, start_dt, end_dt, args.interval)

    if not bars:
        logger.info("ERROR: No bars loaded.")
        sys.exit(1)

    client.load_bars(args.symbol, bars)

    if args.strategy in _FUNDING_STRATEGIES:
        rates = download_funding_rates(args.symbol, start_dt, end_dt)
        client.load_funding_rates(args.symbol, rates)

    # ── 3. 回测 ──
    loop = asyncio.new_event_loop()
    try:
        result = loop.run_until_complete(
            run_backtest(
                client=client,
                strategy_name=args.strategy,
                symbol=args.symbol,
                all_bars=bars,
                ohlcv_window=args.window,
                dry_run=args.dry_run,
            )
        )
    except KeyboardInterrupt:
        logger.info("\n  Interrupted.")
        result = None
    except Exception:
        traceback.print_exc()
        result = None
    finally:
        loop.close()

    # ── 4. 报告 (CSV + 图表 + Markdown) ──
    if result and not args.no_report:
        try:
            generate_report(args, result, client.trade_history, bars)
        except Exception as e:
            logger.info(f"  Report generation failed: {e}")
            traceback.print_exc()


if __name__ == "__main__":
    main()
