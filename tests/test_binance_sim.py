"""
Test Binance API app - sim 模式 (multi-session)。
OHLCV 从 db，仓位内存维护，无需 Binance API Key。

运行:
  # 在线模式: 提供 --start / --end，OHLCVDatabase 自动从 Binance 下载真实 1m K 线
  python tests/test_binance_sim.py --start 2026-02-14T12:00 --end 2026-02-14T13:00

  # 离线模式: 不提供时间参数，直接使用 DB 中已有数据
  python tests/test_binance_sim.py
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SESSION_ID = "test_sim_session"
HEADERS = {"X-Session-Id": SESSION_ID}


def _pr(obj):
    """格式化输出，完整显示。"""
    return json.dumps(obj, ensure_ascii=False, indent=2)


def run(name, method, url, *, params=None, json_body=None, expect_keys=None,
        headers=None, expect_status=None):
    """执行接口测试，打印请求与响应。

    expect_status: 可接受的状态码集合，默认 {200}。
    """
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  {method} {url}")
    if params:
        print(f"  params: {params}")
    if json_body:
        print(f"  body: {_pr(json_body)}")
    print(sep)

    client = run._client
    h = headers or HEADERS
    ok_codes = expect_status or {200}

    if method == "GET":
        r = client.get(url, params=params or {}, headers=h)
    elif method == "POST":
        r = client.post(url, json=json_body or {}, params=params or {}, headers=h)
    elif method == "PUT":
        r = client.put(url, params=params or {}, headers=h)
    elif method == "DELETE":
        r = client.delete(url, headers=h)
    else:
        raise ValueError(f"Unsupported method: {method}")

    print(f"  status: {r.status_code}")
    try:
        data = r.json()
        print(f"  response: {_pr(data)}")
    except Exception:
        print(f"  response: {r.text}")

    try:
        if r.status_code not in ok_codes:
            raise AssertionError(f"status {r.status_code} (expected {ok_codes})")
        data = r.json()
        if expect_keys:
            for k in expect_keys:
                if k not in data:
                    raise AssertionError(f"missing key: {k}")
        print(f"  >>> PASS\n")
        return True
    except Exception as e:
        print(f"  >>> FAIL: {e}\n")
        return False


def parse_args():
    parser = argparse.ArgumentParser(description="Test Binance sim API with real OHLCV data")
    parser.add_argument(
        "--start",
        type=str,
        default="2026-01-01T00:00:00",
        help="Start datetime (UTC), e.g. 2026-02-14T12:00:00. 提供则自动从 Binance 下载",
    )
    parser.add_argument(
        "--end",
        type=str,
        default="2026-02-17T00:00:00",
        help="End datetime (UTC), e.g. 2026-02-14T13:00:00. 默认 2026-02-17T00:00:00",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["BTCUSDT", "ETHUSDT"],
        help="Symbols (default: BTCUSDT ETHUSDT)",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=60,
        help="OHLCV query window in minutes (default: 60)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    from fastapi.testclient import TestClient
    from src.api.binance.app import create_app
    from src.api.binance.database import OHLCVDatabase

    workdir = Path(__file__).resolve().parents[1] / "workdir"
    data_dir = str(workdir / "binance_sim_data")
    os.makedirs(data_dir, exist_ok=True)

    # 解析时间参数 (None = 离线模式)
    start_dt = (
        datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
        if args.start else None
    )
    end_dt = (
        datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc)
        if args.end else None
    )

    # OHLCVDatabase: 有 start → 自动下载; 无 start → 纯离线
    shared_db = OHLCVDatabase(
        db_path=os.path.join(data_dir, "shared.db"),
        symbols=args.symbols,
        start=start_dt,
        end=end_dt,
    )

    ohlcv_window = args.window
    
    app = create_app(
        symbols=args.symbols,
        data_dir=data_dir,
    )

    try:
        with TestClient(app) as client:
            run._client = client

            print("\n" + "=" * 60)
            print("  Binance app (sim, multi-session) tests")
            print("=" * 60)

            ok, fail = 0, 0

            # ── Step 0: Register sim session (409 = already exists, OK) ──
            if run(
                "register_sim_session",
                "POST",
                "/api/sessions/register",
                json_body={
                    "session_id": SESSION_ID,
                    "mode": "sim",
                    "initial_balance": 10000.0,
                },
                headers={},
                expect_status={200, 409},
            ):
                ok += 1
            else:
                fail += 1

            if run("list_sessions", "GET", "/api/sessions", expect_keys=["sessions"], headers={}):
                ok += 1
            else:
                fail += 1

            # ── Shared endpoints (no auth) ──
            if run("health", "GET", "/health", expect_keys=["status"], headers={}):
                ok += 1
            else:
                fail += 1

            if run("get_ohlcv", "GET", f"/api/ohlcv/{args.symbols[0]}", params={"window": ohlcv_window}, expect_keys=["data"], headers={}):
                ok += 1
            else:
                fail += 1

            if run("list_symbols", "GET", "/api/symbols", expect_keys=["symbols"], headers={}):
                ok += 1
            else:
                fail += 1

            if run("collector_status", "GET", "/api/collector/status", headers={}):
                ok += 1
            else:
                fail += 1

            # ── Per-session endpoints (with X-Session-Id) ──
            if run("get_account", "GET", "/api/account"):
                ok += 1
            else:
                fail += 1

            if run("get_balance", "GET", "/api/account/balance"):
                ok += 1
            else:
                fail += 1

            if run("get_positions", "GET", "/api/account/positions"):
                ok += 1
            else:
                fail += 1

            if run("get_sim_stats", "GET", "/api/account/sim/stats", expect_keys=["balance_usdt"]):
                ok += 1
            else:
                fail += 1

            if run("set_leverage", "PUT", "/api/leverage/BTCUSDT", params={"leverage": 10}):
                ok += 1
            else:
                fail += 1

            if run(
                "place_order_with_tpsl",
                "POST",
                "/api/order/tpsl",
                json_body={
                    "symbol": "BTCUSDT",
                    "side": "BUY",
                    "quantity": 0.01,
                    "take_profit": 2.0,
                    "stop_loss": -1.0,
                    "tp_sl_mode": "ROI",
                },
                expect_keys=["main_order"],
            ):
                ok += 1
            else:
                fail += 1

            if run("get_open_orders", "GET", "/api/orders/open"):
                ok += 1
            else:
                fail += 1

            if run("get_open_algo_orders", "GET", "/api/orders/algo/open"):
                ok += 1
            else:
                fail += 1

            if run("get_trades", "GET", "/api/trades", params={"limit": 10}):
                ok += 1
            else:
                fail += 1

            if run("get_trade_stats", "GET", "/api/trades/stats", expect_keys=["total_trades"]):
                ok += 1
            else:
                fail += 1

            if run("get_funding_rate", "GET", "/api/funding_rate/BTCUSDT", expect_keys=["mark_price"]):
                ok += 1
            else:
                fail += 1

            if run(
                "log_decision",
                "POST",
                "/api/decisions",
                json_body={"selected_strategy": "test", "reasoning": "test"},
                expect_keys=["id"],
            ):
                ok += 1
            else:
                fail += 1

            if run("get_decisions", "GET", "/api/decisions", params={"limit": 10}):
                ok += 1
            else:
                fail += 1

            if run(
                "dashboard_performance",
                "GET",
                "/api/dashboard/performance",
                params={"symbol": args.symbols[0], "window": ohlcv_window},
                expect_keys=["equity_curve", "signals"],
            ):
                ok += 1
            else:
                fail += 1

            print("\n" + "=" * 60)
            print(f"  Result: {ok} passed, {fail} failed")
            print(f"  data_dir: {data_dir}")
            print("=" * 60)
            sys.exit(1 if fail else 0)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"  Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
