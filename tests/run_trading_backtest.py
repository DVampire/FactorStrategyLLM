#!/usr/bin/env python3
"""
BTCUSDT 永续合约 1m 回测脚本
加载 trading_history.csv 的买卖信号，在 btcusdt_perp_1m.csv 上逐Bar模拟，生成收益曲线。

用法:
    python run_trading_backtest.py
    python run_trading_backtest.py --start 2026-03-01 --end 2026-03-23
    python run_trading_backtest.py --capital 10000
"""

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent


# ─── 数据加载 ──────────────────────────────────────────────────────────────────

def parse_fee(fee_str: str) -> float:
    """把 '1.36526400USDT' 转为 float。"""
    return float(str(fee_str).replace("USDT", "").replace(" ", ""))


def load_klines(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "btcusdt_perp_1m.csv")
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True).dt.tz_localize(None)
    df = df[(df["open_time"] >= start) & (df["open_time"] <= end)].copy()
    return df.sort_values("open_time").reset_index(drop=True)


# 过滤指定时间点的交易，格式: ("YYYY-MM-DD HH:MM:SS", "BUY"|"SELL"|"ALL")
EXCLUDED_TRADES: list[tuple[str, str]] = []

def filter_trades(df: pd.DataFrame) -> pd.DataFrame:
    """过滤掉 EXCLUDED_TRADES 中指定的时间点+方向的交易记录。"""
    mask = pd.Series(True, index=df.index)
    for ts_str, direction in EXCLUDED_TRADES:
        ts = pd.Timestamp(ts_str)
        if direction == "ALL":
            mask &= ~(df["时间"] == ts)
        else:
            mask &= ~((df["时间"] == ts) & (df["方向"] == direction))
    return df[mask].reset_index(drop=True)


def load_trades(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "trading_history2.csv")
    df["时间"] = pd.to_datetime(df["时间"], format="%y-%m-%d %H:%M:%S")
    df["fee"] = df["手续费"].apply(parse_fee)
    df["已实现利润"] = pd.to_numeric(df["已实现利润"], errors="coerce").fillna(0.0)
    df = filter_trades(df)
    df = df[(df["时间"] >= start) & (df["时间"] <= end)].copy()
    return df.sort_values("时间").reset_index(drop=True)


# ─── 持仓追踪 ──────────────────────────────────────────────────────────────────

class PositionTracker:
    """
    使用币安 CSV 中的「已实现利润」字段作为已实现盈亏的权威来源，
    只需自行追踪净持仓数量和均价，用于计算浮动盈亏。
    net_qty > 0 = 多头；net_qty < 0 = 空头
    """

    def __init__(self):
        self.net_qty = 0.0
        self.avg_entry = 0.0
        self.cum_realized_pnl = 0.0  # 直接累加 CSV 已实现利润
        self.cum_fees = 0.0

    def process_trade(self, side: str, price: float, qty: float, fee: float, realized: float):
        self.cum_fees += fee
        self.cum_realized_pnl += realized

        if side == "BUY":
            if self.net_qty >= 0:
                new_qty = self.net_qty + qty
                if new_qty > 0:
                    self.avg_entry = (self.net_qty * self.avg_entry + qty * price) / new_qty
                self.net_qty = new_qty
            else:
                self.net_qty += qty
                if self.net_qty > 0:
                    self.avg_entry = price
                elif self.net_qty == 0:
                    self.avg_entry = 0.0
        else:  # SELL
            if self.net_qty <= 0:
                new_abs = abs(self.net_qty) + qty
                if new_abs > 0:
                    self.avg_entry = (abs(self.net_qty) * self.avg_entry + qty * price) / new_abs
                self.net_qty -= qty
            else:
                self.net_qty -= qty
                if self.net_qty < 0:
                    self.avg_entry = price
                elif self.net_qty == 0:
                    self.avg_entry = 0.0

    def unrealized_pnl(self, mark_price: float) -> float:
        if self.net_qty == 0 or self.avg_entry == 0:
            return 0.0
        return (mark_price - self.avg_entry) * self.net_qty

    def equity(self, initial_capital: float, mark_price: float) -> float:
        return (
            initial_capital
            + self.cum_realized_pnl
            - self.cum_fees
            + self.unrealized_pnl(mark_price)
        )


# ─── 回测主逻辑 ────────────────────────────────────────────────────────────────

def run_backtest(
    start: pd.Timestamp,
    end: pd.Timestamp,
    initial_capital: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    返回: (equity_df, buy_df, sell_df, klines_df)
    """
    klines = load_klines(start, end)

    if klines.empty:
        raise ValueError(f"指定区间内没有K线数据: {start} ~ {end}")

    all_trades = load_trades(pd.Timestamp("2000-01-01"), end)
    tracker = PositionTracker()

    # 消化 start 之前的交易以还原初始持仓（不计入盈亏基准）
    pre_trades = all_trades[all_trades["时间"] < start]
    for _, t in pre_trades.iterrows():
        tracker.process_trade(t["方向"], t["价格"], t["数量"], t["fee"], t["已实现利润"])
    tracker.cum_realized_pnl = 0.0
    tracker.cum_fees = 0.0

    in_trades = all_trades[all_trades["时间"] >= start].reset_index(drop=True)
    trade_idx = 0
    n_trades = len(in_trades)

    records = []
    buy_marks = []
    sell_marks = []

    for _, bar in klines.iterrows():
        bar_open_time = bar["open_time"]
        bar_close_time = bar_open_time + pd.Timedelta(minutes=1)
        close_price = float(bar["close"])

        while trade_idx < n_trades:
            t = in_trades.iloc[trade_idx]
            if t["时间"] >= bar_close_time:
                break
            tracker.process_trade(t["方向"], t["价格"], t["数量"], t["fee"], t["已实现利润"])
            mark = {
                "time": t["时间"],
                "price": t["价格"],
                "qty": t["数量"],
                "direction": t["方向"],
                "equity": tracker.equity(initial_capital, t["价格"]),
            }
            if t["方向"] == "BUY":
                buy_marks.append(mark)
            else:
                sell_marks.append(mark)
            trade_idx += 1

        eq = tracker.equity(initial_capital, close_price)
        records.append(
            {
                "time": bar_open_time,
                "close": close_price,
                "equity": eq,
                "net_qty": tracker.net_qty,
                "realized_pnl": tracker.cum_realized_pnl,
                "unrealized_pnl": tracker.unrealized_pnl(close_price),
                "cum_fees": tracker.cum_fees,
                "drawdown": 0.0,
            }
        )

    equity_df = pd.DataFrame(records)

    roll_max = equity_df["equity"].cummax()
    equity_df["drawdown"] = (equity_df["equity"] - roll_max) / roll_max * 100

    buy_df = pd.DataFrame(buy_marks) if buy_marks else pd.DataFrame(columns=["time", "price", "direction", "equity"])
    sell_df = pd.DataFrame(sell_marks) if sell_marks else pd.DataFrame(columns=["time", "price", "direction", "equity"])

    return equity_df, buy_df, sell_df, klines


# ─── 统计指标 ──────────────────────────────────────────────────────────────────

def compute_metrics(equity_df: pd.DataFrame, initial_capital: float, label: str = "Strategy") -> dict:
    eq = equity_df["equity"]
    returns = eq.pct_change().dropna()
    total_return = (eq.iloc[-1] / eq.iloc[0] - 1) * 100
    max_dd = equity_df["drawdown"].min()
    sharpe = (returns.mean() / returns.std() * np.sqrt(525600)) if returns.std() > 0 else 0
    return {
        "label": label,
        "Total Return": f"{total_return:+.2f}%",
        "Max Drawdown": f"{max_dd:.2f}%",
        "Sharpe (ann.)": f"{sharpe:.3f}",
        "Final Equity": f"{eq.iloc[-1]:,.2f} USDT",
        "Realized PnL": f"{equity_df['realized_pnl'].iloc[-1]:+.2f} USDT",
        "Total Fees": f"{equity_df['cum_fees'].iloc[-1]:.2f} USDT",
    }


# ─── 绘图 ──────────────────────────────────────────────────────────────────────

def plot_results(
    equity_df: pd.DataFrame,
    bnh_df: pd.DataFrame,
    klines: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
):
    plt.rcParams.update({"font.family": "DejaVu Sans"})

    GREEN     = "#26A69A"
    RED       = "#EF5350"
    STRAT_CLR = "#1565C0"
    BNH_CLR   = "#F57C00"
    GRID_CLR  = "#EEEEEE"
    BG        = "#FFFFFF"
    AX_BG     = "#FAFAFA"

    tf_label = "1m"
    ohlc = klines[["open_time", "open", "high", "low", "close"]].copy()

    fig, ax1 = plt.subplots(figsize=(16, 8), facecolor=BG)
    ax1.set_facecolor(AX_BG)
    ax2 = ax1.twinx()

    # ── Candlesticks ──
    t_nums = mdates.date2num(np.array(ohlc["open_time"].dt.to_pydatetime()))
    candle_w = (t_nums[1] - t_nums[0]) * 0.65 if len(t_nums) > 1 else 0.001

    for i, row in ohlc.iterrows():
        t   = t_nums[i]
        clr = GREEN if row["close"] >= row["open"] else RED
        # wick
        ax1.plot([t, t], [row["low"], row["high"]],
                 color=clr, linewidth=0.9, zorder=2, solid_capstyle="round")
        # body
        body_lo = min(row["open"], row["close"])
        body_hi = max(row["open"], row["close"])
        body_h  = max(body_hi - body_lo, (row["high"] - row["low"]) * 0.02)
        ax1.add_patch(plt.Rectangle(
            (t - candle_w / 2, body_lo), candle_w, body_h,
            facecolor=clr, edgecolor=clr, linewidth=0, zorder=3,
        ))

    ax1.set_xlim(t_nums[0] - candle_w, t_nums[-1] + candle_w)
    ax1.xaxis_date()
    ax1.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax1.set_ylabel("Price (USDT)", fontsize=11, color="#424242", labelpad=8)
    ax1.tick_params(axis="y", labelcolor="#424242", labelsize=9)
    ax1.tick_params(axis="x", labelcolor="#616161", labelsize=9)
    ax1.grid(True, color=GRID_CLR, linewidth=0.7, zorder=0)
    ax1.spines[["top"]].set_visible(False)
    ax1.spines[["left", "bottom", "right"]].set_color("#CCCCCC")

    # ── Return curves on right axis ──
    strat_ret = (equity_df["equity"] / equity_df["equity"].iloc[0] - 1) * 100
    bnh_ret   = (bnh_df["equity"]   / bnh_df["equity"].iloc[0]   - 1) * 100
    times     = equity_df["time"]

    ax2.plot(times, bnh_ret, color=BNH_CLR, linewidth=1.6,
             linestyle="--", alpha=0.85, label="Buy & Hold", zorder=4)
    ax2.fill_between(times, strat_ret, 0,
                     where=(strat_ret >= 0), color=STRAT_CLR, alpha=0.07, zorder=3)
    ax2.fill_between(times, strat_ret, 0,
                     where=(strat_ret < 0),  color=RED,       alpha=0.07, zorder=3)
    ax2.plot(times, strat_ret, color=STRAT_CLR, linewidth=2.2,
             label="Livetrading", zorder=5)
    ax2.axhline(0, color="#AAAAAA", linewidth=0.8, linestyle=":", zorder=1)

    # ── End-of-curve labels ──
    final_strat_ret = strat_ret.iloc[-1]
    final_bnh_ret   = bnh_ret.iloc[-1]
    final_strat_eq  = equity_df["equity"].iloc[-1]
    final_bnh_eq    = bnh_df["equity"].iloc[-1]
    last_time       = times.iloc[-1]

    ax2.annotate(
        f"{final_strat_eq:,.0f} USDT ({final_strat_ret:+.1f}%)",
        xy=(last_time, final_strat_ret),
        xytext=(8, 0), textcoords="offset points",
        fontsize=9, color=STRAT_CLR, fontweight="bold",
        va="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=STRAT_CLR, alpha=0.85),
    )
    ax2.annotate(
        f"{final_bnh_eq:,.0f} USDT ({final_bnh_ret:+.1f}%)",
        xy=(last_time, final_bnh_ret),
        xytext=(8, 0), textcoords="offset points",
        fontsize=9, color=BNH_CLR, fontweight="bold",
        va="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=BNH_CLR, alpha=0.85),
    )

    ax2.set_ylabel("Return (%)", fontsize=11, color="#424242", labelpad=8)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.1f}%"))
    ax2.tick_params(axis="y", labelcolor="#424242", labelsize=9)
    ax2.spines[["top"]].set_visible(False)
    ax2.spines[["right"]].set_color("#CCCCCC")

    # ── Legend ──
    handles1 = [
        plt.Line2D([0], [0], color=GREEN, linewidth=4, label="Up candle"),
        plt.Line2D([0], [0], color=RED,   linewidth=4, label="Down candle"),
    ]
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        handles=handles1 + handles2,
        labels=["Up", "Down"] + labels2,
        loc="upper left", fontsize=9.5,
        framealpha=0.92, edgecolor="#DDDDDD", facecolor="white",
        ncol=2, columnspacing=1.0,
    )

    # ── Title ──
    date_str = (
        f"{start.strftime('%Y-%m-%d')}  →  "
        f"{(end - pd.Timedelta(days=1)).strftime('%Y-%m-%d')}"
    )
    ax1.set_title(
        f"BTCUSDT Perpetual  ·  {tf_label} K-Line  ·  {date_str}",
        fontsize=12, color="#212121", fontweight="bold", pad=12,
    )

    fig.autofmt_xdate(rotation=0, ha="center")
    plt.tight_layout()

    out_path = DATA_DIR / "backtest_result.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"\nChart saved: {out_path}")
    plt.show()


# ─── 入口 ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="BTCUSDT Perpetual 1m Backtest")
    parser.add_argument("--start",   type=str,   default="2026-03-27", help="Start date YYYY-MM-DD")
    parser.add_argument("--end",     type=str,   default="2026-04-27", help="End date YYYY-MM-DD")
    parser.add_argument("--capital", type=float, default=1264,         help="Initial capital in USDT")
    args = parser.parse_args()

    start = pd.Timestamp(args.start)
    end   = pd.Timestamp(args.end) + pd.Timedelta(days=1)

    print(f"Backtest range : {start.date()} ~ {(end - pd.Timedelta(days=1)).date()}")
    print(f"Initial capital: {args.capital:,.2f} USDT\n")

    equity_df, _buy_df, _sell_df, klines = run_backtest(start, end, args.capital)

    # Buy & Hold: buy at first bar close, hold to end
    first_price = klines["close"].iloc[0]
    btc_held    = args.capital / first_price
    bnh_equity  = klines["close"] * btc_held
    bnh_df = pd.DataFrame({
        "time":         klines["open_time"],
        "equity":       bnh_equity,
        "drawdown":     (bnh_equity - bnh_equity.cummax()) / bnh_equity.cummax() * 100,
        "realized_pnl": bnh_equity - args.capital,
        "cum_fees":     0.0,
    })

    metrics_strat = compute_metrics(equity_df, args.capital, label="Strategy")
    metrics_bnh   = compute_metrics(bnh_df,    args.capital, label="Buy & Hold")

    print("Strategy")
    for k, v in metrics_strat.items():
        if k != "label":
            print(f"  {k:<18} {v}")
    print("\nBuy & Hold")
    for k, v in metrics_bnh.items():
        if k != "label":
            print(f"  {k:<18} {v}")

    plot_results(equity_df, bnh_df, klines, start, end)


if __name__ == "__main__":
    main()
