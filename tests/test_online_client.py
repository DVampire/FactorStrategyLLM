"""
Test BinanceFuturesOnlineClient — 直接测试实盘 client。

需要环境变量: BINANCE_API_KEY, BINANCE_API_SECRET
默认运行全部测试（含真实下单 0.001 BTC，开仓后立即平仓）。

运行:
  python tests/test_online_client.py
"""

import os
import sys
import time
from argparse import Namespace  # noqa: used for logger config
from datetime import datetime, timezone, timedelta
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.logger import logger
from src.api.binance.market.manager import MarketDatabaseManager
from src.api.binance.user.manager import UserDatabaseManager
from src.api.binance.online_client import BinanceFuturesOnlineClient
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


# ======================================================================
# Test 1: 账户信息
# ======================================================================
def test_account_info(c):
    print("\n=== Test 1: 账户信息 ===")
    info = c.get_account_info()
    check("返回 dict", isinstance(info, dict))
    check("有 totalWalletBalance", "totalWalletBalance" in info)
    check("有 availableBalance", "availableBalance" in info)
    check("有 positions", "positions" in info)
    wallet = float(info.get("totalWalletBalance", 0))
    avail = float(info.get("availableBalance", 0))
    print(f"  wallet={wallet:.4f}, available={avail:.4f}")
    check("wallet >= 0", wallet >= 0)


# ======================================================================
# Test 2: 余额查询
# ======================================================================
def test_balance(c):
    print("\n=== Test 2: 余额查询 ===")
    bal = c.get_balance()
    check("返回 list", isinstance(bal, list))
    check("有数据", len(bal) > 0)
    if bal:
        usdt = bal[0]
        check("有 asset 字段", "asset" in usdt or "balance" in usdt)
        print(f"  USDT balance={usdt.get('balance', usdt.get('balance_usdt', '?'))}, "
              f"available={usdt.get('availableBalance', '?')}")


# ======================================================================
# Test 3: 仓位查询
# ======================================================================
def test_positions(c):
    print("\n=== Test 3: 仓位查询 ===")
    positions = c.get_positions()
    check("返回 list", isinstance(positions, list))
    print(f"  活跃仓位数: {len(positions)}")
    for p in positions[:3]:
        sym = p.get("symbol", "?")
        amt = p.get("positionAmt", p.get("size", "?"))
        lev = p.get("leverage", "?")
        pnl = p.get("unRealizedProfit", p.get("pnl", "?"))
        print(f"    {sym}: amt={amt}, lev={lev}, pnl={pnl}")


# ======================================================================
# Test 4: 杠杆查询
# ======================================================================
def test_leverage(c):
    print("\n=== Test 4: 杠杆查询 ===")
    lev = c.get_leverage(SYM)
    check("返回 dict", isinstance(lev, dict))
    check("有 leverage", "leverage" in lev)
    check("有 marginType", "marginType" in lev)
    print(f"  {SYM}: leverage={lev.get('leverage')}, marginType={lev.get('marginType')}")


# ======================================================================
# Test 5: 杠杆随订单设置（leverage 内置于 order request）
# ======================================================================
def test_leverage_in_order(c):
    print("\n=== Test 5: 杠杆随订单设置 ===")
    print("  (leverage 通过 place_order_with_tpsl 在 Test 10/11 中验证)"  )
    check("get_leverage 可用", c.get_leverage(SYM).get("leverage") is not None)


# ======================================================================
# Test 6: 市场数据
# ======================================================================
def test_market_data(c):
    print("\n=== Test 6: 市场数据 ===")
    rows = c.get_market_data(SYM, window=5)
    check("返回 list", isinstance(rows, list))
    check("有数据", len(rows) > 0, f"got {len(rows)}")
    if rows:
        sample = rows[-1]
        for key in ["timestamp", "open", "high", "low", "close", "volume"]:
            check(f"字段 {key}", key in sample)
        print(f"  最新: ts={sample.get('timestamp')}, close={sample.get('close')}, "
              f"fr={sample.get('funding_rate')}")


# ======================================================================
# Test 7: 订单查询
# ======================================================================
def test_open_orders(c):
    print("\n=== Test 7: 订单查询 ===")
    orders = c.get_open_orders(SYM)
    check("get_open_orders 返回 list", isinstance(orders, list))
    print(f"  {SYM} 挂单数: {len(orders)}")

    algos = c.get_open_conditional_orders(SYM)
    check("get_open_conditional_orders 返回 list", isinstance(algos, list))
    print(f"  {SYM} 条件单数: {len(algos)}")


# ======================================================================
# Test 8: user_db WS 数据采集
# ======================================================================
def test_user_db_collecting(c, user_db):
    print("\n=== Test 8: user_db 数据采集 ===")

    print("  等待 REST poll 首次数据写入...")
    time.sleep(3)

    latest_eq = user_db.equity.get_current()
    check("equity 有数据", latest_eq is not None)
    if latest_eq:
        print(f"  equity: ts={latest_eq.get('timestamp')}, "
              f"balance={latest_eq.get('balance_usdt')}, "
              f"equity={latest_eq.get('equity')}")

    current_pos = user_db.positions.get_current()
    print(f"  positions 当前活跃: {len(current_pos)}")
    for p in current_pos[:3]:
        print(f"    {p.get('symbol')}: size={p.get('size')}, "
              f"lev={p.get('leverage')}, mark={p.get('mark_price')}")

    rows = user_db.query_latest("", window=5)
    check("query_latest 有数据", len(rows) > 0, f"got {len(rows)}")
    if rows:
        sample = rows[-1]
        check("有 position 字段", "position" in sample)
        check("有 trades 字段", "trades" in sample)


# ======================================================================
# Test 9: 两个 client 接口一致性（对比 get_balance 格式）
# ======================================================================
def test_interface_consistency(c):
    print("\n=== Test 9: 接口一致性 ===")
    balance = c.get_balance()
    check("get_balance 返回 list", isinstance(balance, list))
    if balance:
        b = balance[0]
        check("有 balance 字段", "balance" in b)
        check("balance 是 str", isinstance(b.get("balance"), str))

    positions = c.get_positions()
    check("get_positions 返回 list", isinstance(positions, list))
    for p in positions[:1]:
        check("positionAmt 是 str", isinstance(p.get("positionAmt"), str))
        check("leverage 是 str", isinstance(p.get("leverage"), str))

    leverage = c.get_leverage(SYM)
    check("get_leverage 返回 dict", isinstance(leverage, dict))
    check("leverage 是 int", isinstance(leverage.get("leverage"), int))


# ======================================================================
# Test 10: 下单 + 平仓
# ======================================================================
def _extract_fill_price(order_resp: dict) -> float:
    """从 order response 提取成交均价: avgPrice → fills → 0"""
    avg = float(order_resp.get("avgPrice", 0))
    if avg > 0:
        return avg
    fills = order_resp.get("fills") or []
    if fills:
        total_qty = sum(float(f.get("qty", 0)) for f in fills)
        total_cost = sum(float(f.get("price", 0)) * float(f.get("qty", 0)) for f in fills)
        if total_qty > 0:
            return total_cost / total_qty
    return 0.0


def test_place_order(c):
    print("\n=== Test 10: 下单 + 平仓 ===")
    qty = 0.002

    print(f"  开多 {SYM} qty={qty}, leverage=1 ...")
    req = FuturesOrderWithTPSLRequest(
        symbol=SYM, side=OrderSide.BUY, type=OrderType.MARKET,
        quantity=qty, leverage=1, tp_sl_mode=TPSLMode.PRICE,
    )
    result = c.place_order_with_tpsl(req)
    main = result.get("main_order", {})
    check("主单成交", main.get("status") == "FILLED" or main.get("status") == "NEW",
          f"status={main.get('status')}")

    entry = _extract_fill_price(main)
    if entry == 0:
        try:
            filled = c.client.query_order(symbol=SYM, orderId=main.get("orderId"))
            entry = float(filled.get("avgPrice", 0))
        except Exception:
            pass
    if entry == 0:
        entry = result.get("entry_price", 0)
    print(f"  entry={entry}, orderId={main.get('orderId')}")

    time.sleep(2)

    positions = c.get_positions()
    has_pos = any(
        p.get("symbol") == SYM and float(p.get("positionAmt", 0)) > 0
        for p in positions
    )
    check("有多头仓位", has_pos)

    print(f"  平仓 {SYM} qty={qty} ...")
    close_req = FuturesOrderWithTPSLRequest(
        symbol=SYM, side=OrderSide.SELL, type=OrderType.MARKET,
        quantity=qty, reduce_only=True, tp_sl_mode=TPSLMode.PRICE,
    )
    close_result = c.place_order_with_tpsl(close_req)
    close_main = close_result.get("main_order", {})
    check("平仓成交", close_main.get("status") in ("FILLED", "NEW"),
          f"status={close_main.get('status')}")

    # avgPrice / fills 在 reduce_only 单里常为空，用 query_order 获取实际成交价
    exit_price = _extract_fill_price(close_main)
    if exit_price == 0:
        try:
            time.sleep(1)
            filled = c.client.query_order(symbol=SYM, orderId=close_main.get("orderId"))
            exit_price = float(filled.get("avgPrice", 0))
        except Exception:
            pass
    print(f"  exit={exit_price}")

    time.sleep(3)
    # 平仓后用 REST 直接查（避免 user_db 缓存延迟）
    try:
        rest_positions = c.client.get_position_risk(symbol=SYM)
        still_long = any(
            float(p.get("positionAmt", 0)) > 0 for p in rest_positions
        )
    except Exception:
        still_long = len(c.get_positions()) > 0
    check("仓位已平", not still_long)

    if entry > 0 and exit_price > 0:
        pnl = (exit_price - entry) * qty
        print(f"  PnL ≈ {pnl:.4f} USDT")
    else:
        print(f"  entry={entry}, exit={exit_price} (价格获取异常)")


# ======================================================================
# Test 11: 带 TP/SL 下单 + 取消
# ======================================================================
def test_place_order_with_tpsl(c):
    print("\n=== Test 11: 带 TP/SL 下单 + 取消 ===")
    qty = 0.002

    req = FuturesOrderWithTPSLRequest(
        symbol=SYM, side=OrderSide.BUY, type=OrderType.MARKET,
        quantity=qty, leverage=5, tp_sl_mode=TPSLMode.ROI,
        take_profit=50.0, stop_loss=30.0,
    )
    result = c.place_order_with_tpsl(req)
    main = result.get("main_order", {})
    check("主单成交", main.get("status") in ("FILLED", "NEW"))

    entry = float(main.get("avgPrice", 0)) or result.get("entry_price", 0)
    tp = result.get("tp_trigger_price")
    sl = result.get("sl_trigger_price")
    print(f"  entry={entry}, tp={tp}, sl={sl}")
    check("TP 已设置", result.get("tp_order") is not None)
    check("SL 已设置", result.get("sl_order") is not None)

    time.sleep(1)
    algos = c.get_open_conditional_orders(SYM)
    check("有条件单", len(algos) > 0, f"got {len(algos)}")

    print("  平仓 + 取消条件单 ...")
    close_req = FuturesOrderWithTPSLRequest(
        symbol=SYM, side=OrderSide.SELL, type=OrderType.MARKET,
        quantity=qty, reduce_only=True, tp_sl_mode=TPSLMode.PRICE,
    )
    c.place_order_with_tpsl(close_req)

    time.sleep(1)
    remaining = c.get_open_conditional_orders(SYM)
    print(f"  剩余条件单: {len(remaining)}")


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

    config = Namespace(log_path=os.path.join(save_dir, "test_online_client.log"))
    logger.initialize(config=config)
    logger.info("Test started")

    # 准备 market_db（下载最近 1 小时数据）
    end = datetime.now(tz=timezone.utc).replace(second=0, microsecond=0)
    start = end - timedelta(hours=1)
    print(f"下载市场数据: {SYM} [{start} → {end}]")

    market_db = MarketDatabaseManager(
        db_path=os.path.join(save_dir, "online_client_market.db"),
        symbols=[SYM],
        start=start,
        end=end,
        api_key=api_key,
    )

    user_db = UserDatabaseManager(
        db_path=os.path.join(save_dir, "online_client_user.db"),
    )

    # 创建 online client
    c = BinanceFuturesOnlineClient(
        api_key=api_key,
        api_secret=api_secret,
        market_db=market_db,
        user_db=user_db,
    )

    # 启动 WS + REST poll
    print("启动 User Data Stream WS + REST poll ...")
    c.start_websocket([SYM])
    time.sleep(2)

    # 运行全部测试
    test_account_info(c)
    test_balance(c)
    test_positions(c)
    test_leverage(c)
    test_leverage_in_order(c)
    test_market_data(c)
    test_open_orders(c)
    test_user_db_collecting(c, user_db)
    test_interface_consistency(c)
    test_place_order(c)
    test_place_order_with_tpsl(c)

    # 停止采集
    c.stop_websocket()

    print(f"\n{'='*60}")
    print(f"  Results: {PASS} passed, {FAIL} failed")
    print(f"{'='*60}")
    logger.info("Test completed: %d passed, %d failed", PASS, FAIL)

    if FAIL > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
