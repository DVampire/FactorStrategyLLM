"""
Test BinanceFuturesSimulatedClient — 使用真实 Binance 数据。

从 Binance 下载最近 1 小时的真实 BTCUSDT 1m K 线，
用真实 bar 驱动模拟 client 测试各项功能。
共用一个 MarketDatabaseManager + UserDatabaseManager + SimulatedClient 实例，
每个测试前 reset 重置状态。

运行:
  python tests/test_simulated_client.py
"""

import os
import sys
from argparse import Namespace
from datetime import datetime, timezone, timedelta
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.logger import logger
from src.api.binance.market.manager import MarketDatabaseManager
from src.api.binance.user.manager import UserDatabaseManager
from src.api.binance.simulated_client import BinanceFuturesSimulatedClient
from src.api.binance.types import (
    FuturesOrderWithTPSLRequest,
    OrderSide,
    OrderType,
    TPSLMode,
)

PASS = 0
FAIL = 0
SYM = "BTCUSDT"


def check(name: str, condition: bool, detail: str = ""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}  {detail}")


def open_long(c, qty, tp=None, sl=None, tp_sl_mode=TPSLMode.PRICE, leverage=None):
    req = FuturesOrderWithTPSLRequest(
        symbol=SYM, side=OrderSide.BUY, type=OrderType.MARKET,
        quantity=qty, leverage=leverage, tp_sl_mode=tp_sl_mode,
        take_profit=tp, stop_loss=sl,
    )
    return c.place_order_with_tpsl(req)


def open_short(c, qty, tp=None, sl=None, tp_sl_mode=TPSLMode.PRICE, leverage=None):
    req = FuturesOrderWithTPSLRequest(
        symbol=SYM, side=OrderSide.SELL, type=OrderType.MARKET,
        quantity=qty, leverage=leverage, tp_sl_mode=tp_sl_mode,
        take_profit=tp, stop_loss=sl,
    )
    return c.place_order_with_tpsl(req)


def close_long(c, qty):
    req = FuturesOrderWithTPSLRequest(
        symbol=SYM, side=OrderSide.SELL, type=OrderType.MARKET,
        quantity=qty, reduce_only=True, tp_sl_mode=TPSLMode.PRICE,
    )
    return c.place_order_with_tpsl(req)


def close_short(c, qty):
    req = FuturesOrderWithTPSLRequest(
        symbol=SYM, side=OrderSide.BUY, type=OrderType.MARKET,
        quantity=qty, reduce_only=True, tp_sl_mode=TPSLMode.PRICE,
    )
    return c.place_order_with_tpsl(req)


# ======================================================================
# Test 1: 开多 + 手动平仓 — PnL / fee / 余额一致性
# ======================================================================
def test_long_open_close(c, bars):
    print("\n=== Test 1: 开多 + 平仓 ===")
    c.reset()
    bar0, bar1 = bars[0], bars[-1]
    qty = 0.01

    c.set_current_bar(SYM, bar0)
    result = open_long(c, qty=qty)
    check("开多成交", result["main_order"]["status"] == "FILLED")

    entry = float(result["main_order"]["avgPrice"])
    print(f"  entry={entry} @ {bar0['timestamp']}")

    positions = c.get_positions()
    check("有持仓", len(positions) == 1)
    check(f"持仓量={qty}", abs(float(positions[0]["positionAmt"]) - qty) < 1e-9)

    c.set_current_bar(SYM, bar1)
    close_long(c, qty=qty)
    exit_price = bar1["close"]

    stats = c.get_simulated_stats()
    expected_pnl = (exit_price - entry) * qty
    expected_fee = qty * entry * c._fee_rate + qty * exit_price * c._fee_rate
    print(f"  exit={exit_price} @ {bar1['timestamp']}")
    print(f"  expected_pnl={expected_pnl:.4f}, actual={stats['realized_pnl']}")
    print(f"  expected_fee={expected_fee:.4f}, actual={stats['total_fee']}")

    check("PnL 正确", abs(stats["realized_pnl"] - expected_pnl) < 0.01,
          f"expected {expected_pnl:.4f}, got {stats['realized_pnl']}")
    check("Fee 正确", abs(stats["total_fee"] - expected_fee) < 0.01,
          f"expected {expected_fee:.4f}, got {stats['total_fee']}")
    expected_balance = c._initial_balance + expected_pnl - expected_fee
    check("余额一致", abs(stats["balance_usdt"] - expected_balance) < 0.01,
          f"expected {expected_balance:.4f}, got {stats['balance_usdt']}")
    check("无持仓", len(c.get_positions()) == 0)


# ======================================================================
# Test 2: 开空 + 手动平仓
# ======================================================================
def test_short_open_close(c, bars):
    print("\n=== Test 2: 开空 + 平仓 ===")
    c.reset()
    bar0, bar1 = bars[0], bars[-1]
    qty = 0.01

    c.set_current_bar(SYM, bar0)
    result = open_short(c, qty=qty)
    entry = float(result["main_order"]["avgPrice"])

    c.set_current_bar(SYM, bar1)
    close_short(c, qty=qty)
    exit_price = bar1["close"]

    stats = c.get_simulated_stats()
    expected_pnl = (entry - exit_price) * qty
    print(f"  entry={entry}, exit={exit_price}, pnl={expected_pnl:.4f}, actual={stats['realized_pnl']}")
    check("空头 PnL 正确", abs(stats["realized_pnl"] - expected_pnl) < 0.01,
          f"expected {expected_pnl:.4f}, got {stats['realized_pnl']}")


# ======================================================================
# Test 3: process_bar 逐 bar 回放 + TP/SL 触发
# ======================================================================
def test_tp_sl_with_real_bars(c, bars):
    print("\n=== Test 3: TP/SL 触发（真实 bar 回放）===")
    c.reset()
    qty = 0.01

    c.set_current_bar(SYM, bars[0])
    entry = bars[0]["close"]

    tp_price = round(entry + 500, 2)
    sl_price = round(entry - 500, 2)
    result = open_long(c, qty=qty, tp=tp_price, sl=sl_price)
    check("TP 订单已挂", result["tp_order"] is not None)
    check("SL 订单已挂", result["sl_order"] is not None)
    print(f"  entry={entry}, TP={tp_price}, SL={sl_price}")

    triggered = False
    for bar in bars[1:]:
        fills = c.process_bar(SYM, bar)
        if fills:
            fill = fills[0]
            triggered = True
            print(f"  触发 {fill['type']} @ bar {bar['timestamp']}, "
                  f"fill_price={fill['avgPrice']:.2f}, pnl={fill['realizedPnl']:.4f}")
            break

    if not triggered:
        c.set_current_bar(SYM, bars[-1])
        close_long(c, qty=qty)
        print(f"  TP/SL 未触发，手动平仓 @ {bars[-1]['close']}")

    stats = c.get_simulated_stats()
    check("无持仓", len(c.get_positions()) == 0)
    print(f"  最终: balance={stats['balance_usdt']:.4f}, "
          f"pnl={stats['realized_pnl']:.4f}, fee={stats['total_fee']:.4f}")


# ======================================================================
# Test 4: 加仓（同方向，均价入场）
# ======================================================================
def test_add_position(c, bars):
    print("\n=== Test 4: 加仓 ===")
    c.reset()
    qty = 0.01

    c.set_current_bar(SYM, bars[0])
    open_long(c, qty=qty)
    entry1 = bars[0]["close"]

    mid = len(bars) // 2
    c.set_current_bar(SYM, bars[mid])
    open_long(c, qty=qty)
    entry2 = bars[mid]["close"]

    positions = c.get_positions()
    check(f"持仓量={qty*2}", abs(float(positions[0]["positionAmt"]) - qty * 2) < 1e-9)

    expected_avg = (entry1 * qty + entry2 * qty) / (qty * 2)
    actual_avg = float(positions[0]["entryPrice"])
    print(f"  entry1={entry1}, entry2={entry2}, expected_avg={expected_avg:.2f}, actual={actual_avg:.2f}")
    check("均价正确", abs(actual_avg - expected_avg) < 0.01,
          f"expected {expected_avg:.2f}, got {actual_avg:.2f}")


# ======================================================================
# Test 5: 反向翻仓
# ======================================================================
def test_flip_position(c, bars):
    print("\n=== Test 5: 翻仓 ===")
    c.reset()
    qty = 0.01

    c.set_current_bar(SYM, bars[0])
    open_long(c, qty=qty)
    entry = bars[0]["close"]

    mid = len(bars) // 2
    c.set_current_bar(SYM, bars[mid])
    open_short(c, qty=qty * 2)
    flip_price = bars[mid]["close"]

    positions = c.get_positions()
    check("翻仓后有持仓", len(positions) == 1)
    check("持仓为空头", float(positions[0]["positionAmt"]) < 0)
    check(f"持仓量=-{qty}", abs(float(positions[0]["positionAmt"]) - (-qty)) < 1e-9)

    expected_pnl = (flip_price - entry) * qty
    stats = c.get_simulated_stats()
    print(f"  long_entry={entry}, flip@{flip_price}, realized_pnl={stats['realized_pnl']:.4f}")
    check("翻仓 PnL 正确", abs(stats["realized_pnl"] - expected_pnl) < 0.01,
          f"expected {expected_pnl:.4f}, got {stats['realized_pnl']}")


# ======================================================================
# Test 6: 保证金不足拒单
# ======================================================================
def test_insufficient_margin(c, bars):
    print("\n=== Test 6: 保证金不足 ===")
    c.reset(initial_balance_usdt=100.0)

    c.set_current_bar(SYM, bars[0])
    price = bars[0]["close"]
    result = open_long(c, qty=0.1)
    check("订单被拒", result["main_order"]["status"] == "REJECTED")
    check("无持仓", len(c.get_positions()) == 0)
    print(f"  price={price}, 需要保证金={0.1*price:.2f}, 余额=100")


# ======================================================================
# Test 7: 全 bar 回放（空仓）— 不报错 + 余额不变
# ======================================================================
def test_full_replay_empty(c, bars):
    print("\n=== Test 7: 全 bar 回放（空仓）===")
    c.reset()

    for bar in bars:
        fills = c.process_bar(SYM, bar)
        assert len(fills) == 0

    stats = c.get_simulated_stats()
    check("余额不变", stats["balance_usdt"] == c._initial_balance)
    check("无 PnL", stats["realized_pnl"] == 0.0)
    print(f"  回放 {len(bars)} 根 bar, 余额={stats['balance_usdt']}")


# ======================================================================
# Test 8: 资金费率结算（跨越 8h 边界）
# ======================================================================
def test_funding_settlement(c, bars):
    print("\n=== Test 8: 资金费率结算 ===")
    c.reset()

    funding_bars = [b for b in bars
                    if b["timestamp"].endswith(("00:00:00", "08:00:00", "16:00:00"))]
    if not funding_bars:
        print("  [SKIP] 当前 1h 数据未跨越资金费率结算时间点")
        return

    settle_ts = funding_bars[0]["timestamp"]
    pre_bars = [b for b in bars if b["timestamp"] < settle_ts]
    if not pre_bars:
        print("  [SKIP] 无结算前 bar")
        return

    c.set_current_bar(SYM, pre_bars[-1])
    open_long(c, qty=0.01)

    for bar in bars:
        if bar["timestamp"] >= pre_bars[-1]["timestamp"]:
            c.process_bar(SYM, bar)

    stats = c.get_simulated_stats()
    print(f"  settle_ts={settle_ts}, funding_pnl={stats['funding_pnl']:.6f}")
    check("funding 已结算", stats["funding_pnl"] != 0.0,
          f"funding_pnl={stats['funding_pnl']}")


# ======================================================================
# Test 9: get_market_data 通用接口
# ======================================================================
def test_get_market_data(c, bars):
    print("\n=== Test 9: get_market_data ===")
    c.reset()
    rows = c.get_market_data(SYM, window=60)
    check("返回 list", isinstance(rows, list))
    check("有数据", len(rows) > 0, f"got {len(rows)}")
    if rows:
        sample = rows[-1]
        for key in ["symbol", "timestamp", "open", "high", "low", "close",
                     "volume", "funding_rate"]:
            check(f"字段 {key}", key in sample, f"keys={list(sample.keys())}")
        print(f"  最新: ts={sample['timestamp']}, close={sample['close']}, "
              f"fr={sample.get('funding_rate')}")


# ======================================================================
# Test 10: 杠杆 + ROI 模式 TP/SL
# ======================================================================
def test_leverage_roi(c, bars):
    print("\n=== Test 10: 杠杆 + ROI TP/SL ===")
    c.reset()
    qty = 0.01

    c.set_current_bar(SYM, bars[0])
    entry = bars[0]["close"]

    result = open_long(c, qty=qty, tp=50.0, sl=30.0, tp_sl_mode=TPSLMode.ROI, leverage=10)

    expected_tp = round(entry * (1 + 0.5 / 10), 2)
    expected_sl = round(entry * (1 - 0.3 / 10), 2)
    actual_tp = result["tp_trigger_price"]
    actual_sl = result["sl_trigger_price"]
    print(f"  entry={entry}, 10x leverage")
    print(f"  TP: expected={expected_tp}, actual={actual_tp}")
    print(f"  SL: expected={expected_sl}, actual={actual_sl}")
    check("ROI TP 价格", abs(actual_tp - expected_tp) < 1.0,
          f"expected {expected_tp}, got {actual_tp}")
    check("ROI SL 价格", abs(actual_sl - expected_sl) < 1.0,
          f"expected {expected_sl}, got {actual_sl}")

    lev = c.get_leverage(SYM)
    check("杠杆=10", lev["leverage"] == 10)


# ======================================================================
# Test 11: 账户信息接口
# ======================================================================
def test_account_info(c, bars):
    print("\n=== Test 11: 账户信息 ===")
    c.reset()

    info = c.get_account_info()
    check("wallet=初始余额", float(info["totalWalletBalance"]) == c._initial_balance)
    check("available=初始余额", float(info["availableBalance"]) == c._initial_balance)
    check("unrealized=0", float(info["totalUnrealizedProfit"]) == 0.0)

    bal = c.get_balance()
    check("USDT balance", float(bal[0]["balance"]) == c._initial_balance)

    c.set_current_bar(SYM, bars[0])
    open_long(c, qty=0.01)
    c.set_current_bar(SYM, bars[-1])
    info2 = c.get_account_info()
    check("开仓后 margin>0", float(info2["totalInitialMargin"]) > 0)
    print(f"  wallet={info2['totalWalletBalance']}, margin={info2['totalInitialMargin']}, "
          f"unrealized={info2['totalUnrealizedProfit']}")


# ======================================================================
# Test 12: reset 重置
# ======================================================================
def test_reset(c, bars):
    print("\n=== Test 12: reset ===")
    c.reset()

    c.set_current_bar(SYM, bars[0])
    open_long(c, qty=0.01)
    c.set_current_bar(SYM, bars[-1])
    close_long(c, qty=0.01)

    stats_before = c.get_simulated_stats()
    print(f"  reset 前: balance={stats_before['balance_usdt']:.4f}, "
          f"pnl={stats_before['realized_pnl']:.4f}")

    c.reset()
    stats = c.get_simulated_stats()
    check("余额恢复", stats["balance_usdt"] == c._initial_balance)
    check("无持仓", len(c.get_positions()) == 0)
    check("PnL=0", stats["realized_pnl"] == 0.0)
    check("fee=0", stats["total_fee"] == 0.0)
    check("funding=0", stats["funding_pnl"] == 0.0)


# ======================================================================
# Test 13: 持仓回放 — unrealized PnL 变化
# ======================================================================
def test_replay_with_position(c, bars):
    print("\n=== Test 13: 持仓回放 ===")
    c.reset()
    qty = 0.01

    c.set_current_bar(SYM, bars[0])
    open_long(c, qty=qty)
    entry = bars[0]["close"]
    print(f"  entry={entry} @ {bars[0]['timestamp']}")

    pnl_series = []
    for bar in bars[1:]:
        c.process_bar(SYM, bar)
        info = c.get_account_info()
        pnl_series.append(float(info["totalUnrealizedProfit"]))

    if pnl_series:
        check("unrealized PnL 有变化", max(pnl_series) != min(pnl_series),
              f"range=[{min(pnl_series):.4f}, {max(pnl_series):.4f}]")
        print(f"  unrealized PnL range: [{min(pnl_series):.4f}, {max(pnl_series):.4f}]")

    c.set_current_bar(SYM, bars[-1])
    close_long(c, qty=qty)
    stats = c.get_simulated_stats()
    expected_pnl = (bars[-1]["close"] - entry) * qty
    check("平仓 PnL 一致", abs(stats["realized_pnl"] - expected_pnl) < 0.01,
          f"expected {expected_pnl:.4f}, got {stats['realized_pnl']}")


# ======================================================================
# Test 14: user_db 同步验证
# ======================================================================
def test_user_db_sync(c, user_db, bars):
    print("\n=== Test 14: user_db 同步 ===")
    c.reset()
    user_db.clear()
    qty = 0.01

    c.set_current_bar(SYM, bars[0])
    open_long(c, qty=qty)

    for bar in bars[1:10]:
        c.process_bar(SYM, bar)

    c.set_current_bar(SYM, bars[10])
    close_long(c, qty=qty)

    # 用统一 query_latest 接口验证
    rows = user_db.query_latest(SYM, window=60)
    check("query_latest 有数据", len(rows) > 0, f"got {len(rows)}")
    if rows:
        print(f"  enriched rows: {len(rows)}")
        sample = rows[-1]
        print(f"    最新: ts={sample.get('timestamp')}, "
              f"equity={sample.get('equity')}, balance={sample.get('balance_usdt')}")
        check("有 position 字段", "position" in sample)
        check("有 trades 字段", "trades" in sample)
        check("有 decision 字段", "decision" in sample)
        check("有 trade_logs 字段", "trade_logs" in sample)

        has_pos = any(r.get("position") is not None for r in rows)
        has_trades = any(len(r.get("trades", [])) > 0 for r in rows)
        check("positions 已同步", has_pos)
        check("trades 已同步", has_trades)

        # 打印成交详情
        for r in rows:
            for t in r.get("trades", []):
                print(f"    trade: {t.get('timestamp')} {t.get('side')} "
                      f"qty={t.get('quantity')} price={t.get('price')} "
                      f"pnl={t.get('realized_pnl')}")

    # 也验证各子表代理方法
    trades = user_db.query_trades(symbol=SYM, limit=50)
    equity = user_db.query_equity_curve(symbol=SYM)
    positions = user_db.query_positions(symbol=SYM, limit=50)
    print(f"  子表: trades={len(trades)}, equity={len(equity)}, positions={len(positions)}")


# ======================================================================
# main
# ======================================================================

def main():
    api_key = os.getenv("BINANCE_API_KEY", "")
    api_secret = os.getenv("BINANCE_API_SECRET", "")
    if not api_key or not api_secret:
        print("[SKIP] BINANCE_API_KEY / BINANCE_API_SECRET 未设置")
        sys.exit(0)
    
    save_dir = os.path.join(ROOT, "workdir", "tests")
    os.makedirs(save_dir, exist_ok=True)

    config = Namespace(log_path=os.path.join(save_dir, "test_simulated_client.log"))
    logger.initialize(config=config)
    logger.info("Test started")

    # 下载真实数据
    end = datetime.now(tz=timezone.utc).replace(second=0, microsecond=0)
    start = end - timedelta(hours=1)
    print(f"下载真实数据: {SYM} [{start} → {end}]")

    market_db = MarketDatabaseManager(
        db_path=os.path.join(save_dir, "sim_client_test.db"),
        symbols=[SYM],
        start=start,
        end=end,
        api_key=api_key,
    )

    user_db = UserDatabaseManager(
        db_path=os.path.join(save_dir, "sim_client_user.db"),
    )

    start_str = start.strftime("%Y-%m-%d %H:%M:%S")
    end_str = end.strftime("%Y-%m-%d %H:%M:%S")
    bars = market_db.query_range(SYM, start_str, end_str)
    print(f"已获取 {len(bars)} 根真实 bar")
    if len(bars) < 15:
        print("[ERROR] 数据不足，无法测试")
        sys.exit(1)
    print(f"价格范围: [{min(b['close'] for b in bars):.2f}, "
          f"{max(b['close'] for b in bars):.2f}]")

    # 创建共用 client
    c = BinanceFuturesSimulatedClient(
        market_db=market_db,
        user_db=user_db,
        initial_balance_usdt=10000.0,
        symbols=[SYM],
        fee_rate=0.0004,
    )

    # 运行测试
    test_long_open_close(c, bars)
    test_short_open_close(c, bars)
    test_tp_sl_with_real_bars(c, bars)
    test_add_position(c, bars)
    test_flip_position(c, bars)
    test_insufficient_margin(c, bars)
    test_full_replay_empty(c, bars)
    test_funding_settlement(c, bars)
    test_get_market_data(c, bars)
    test_leverage_roi(c, bars)
    test_account_info(c, bars)
    test_reset(c, bars)
    test_replay_with_position(c, bars)
    test_user_db_sync(c, user_db, bars)

    print(f"\n{'='*60}")
    print(f"  Results: {PASS} passed, {FAIL} failed")
    print(f"{'='*60}")
    logger.info("Test completed: %d passed, %d failed", PASS, FAIL)

    if FAIL > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
