"""
测试龚老师的两个 Binance 子账号：
  1. 验证 API Key 能否获取账户信息（余额 / 仓位）
  2. 下一笔 0.002 BTC 的 LONG 市价单（BTCUSDT 永续）

运行:
  python tests/test_binance_accounts.py
"""

import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from binance.um_futures import UMFutures

SYMBOL = "BTCUSDT"
LONG_QTY = 0.002

ACCOUNTS = [
    {
        "name": "龚老师1 (user_g1)",
        "api_key": "SQtIf8pLbbZK88NVGa3xDI0wihEWdGUuBUHPUHaAjZuopBWB4RyiPZ4qngmr68LO",
        "api_secret": "OGUTzJqwSTf9OCeXLv5kpE0pZMFoXzxfe9PGH8rw9TXootKZHIDO2AOMC6RLVib1",
    },
    {
        "name": "龚老师2 (user_g2)",
        "api_key": "K2Wj7XQvWUwTh60qqx6dmIL5djkds50dATipfQGcm9OHTPR2mdhrwped2TiKLdk8",
        "api_secret": "x9ZdFndNH0HICqfZg2zbZeyVbVT1Y1X15tCYhVNp5zbzVMONxmCqy9h8wC4L9gN2",
    },
]


def pp(obj):
    """Pretty-print JSON-serialisable object."""
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def test_account(acct: dict):
    name = acct["name"]
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")

    client = UMFutures(key=acct["api_key"], secret=acct["api_secret"])

    # ── 1. 账户信息 ──────────────────────────────────────────────
    print("\n[1] 获取账户信息 ...")
    try:
        info = client.account()
        usdt_assets = [a for a in info.get("assets", []) if a["asset"] == "USDT"]
        if usdt_assets:
            a = usdt_assets[0]
            print(f"    USDT 余额:        {a['walletBalance']}")
            print(f"    可用余额:          {a['availableBalance']}")
            print(f"    未实现盈亏:        {a['unrealizedProfit']}")
        else:
            print("    (未找到 USDT 资产)")
    except Exception as e:
        print(f"    ✗ 获取账户信息失败: {e}")
        return False

    # ── 2. 当前仓位 ──────────────────────────────────────────────
    print("\n[2] 当前持仓 ...")
    try:
        positions = [
            p for p in info.get("positions", [])
            if float(p.get("positionAmt", 0)) != 0
        ]
        if positions:
            for p in positions:
                print(f"    {p['symbol']}  方向={p.get('positionSide','?')}"
                      f"  数量={p['positionAmt']}  入场价={p.get('entryPrice','?')}"
                      f"  未实现PnL={p.get('unrealizedProfit','?')}")
        else:
            print("    (无持仓)")
    except Exception as e:
        print(f"    ✗ 获取仓位失败: {e}")

    # ── 3. 下 LONG 单 ───────────────────────────────────────────
    print(f"\n[3] 下 {SYMBOL} LONG 市价单, 数量={LONG_QTY} ...")
    try:
        resp = client.new_order(
            symbol=SYMBOL,
            side="BUY",
            type="MARKET",
            quantity=LONG_QTY,
        )
        print("    ✓ 下单成功:")
        pp(resp)
    except Exception as e:
        print(f"    ✗ 下单失败: {e}")
        return False

    return True


def main():
    ok = 0
    for acct in ACCOUNTS:
        if test_account(acct):
            ok += 1
    print(f"\n{'='*60}")
    print(f"  结果: {ok}/{len(ACCOUNTS)} 账户测试通过")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
