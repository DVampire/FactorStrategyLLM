"""
Test Binance API app - online 模式 (multi-session)。
需要 BINANCE_API_KEY、BINANCE_API_SECRET 环境变量。
运行: python tests/test_binance_online.py
"""

import json
import time
import os
import sys
from pathlib import Path

if Path(__file__).resolve().parents[1] not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

SESSION_ID = "test_online_session"
HEADERS = {"X-Session-Id": SESSION_ID}


def _pr(obj):
    """格式化输出，完整显示。"""
    return json.dumps(obj, ensure_ascii=False, indent=2)


def run(name, method, url, *, params=None, json_body=None, expect_keys=None, headers=None):
    """执行接口测试，打印请求与响应。"""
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
        print(f"  response: {r.text[:500]}")

    try:
        if r.status_code != 200:
            raise AssertionError(f"status {r.status_code}")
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


def main():
    api_key = os.getenv("BINANCE_API_KEY", "")
    api_secret = os.getenv("BINANCE_API_SECRET", "")
    if not api_key or not api_secret:
        print("Skip: BINANCE_API_KEY / BINANCE_API_SECRET not set")
        sys.exit(0)

    from fastapi.testclient import TestClient
    from src.api.binance.app import create_app

    workdir = Path(__file__).resolve().parents[1] / "workdir"
    data_dir = str(workdir / "binance_online_data")

    app = create_app(symbols=["BTCUSDT", "ETHUSDT"], data_dir=data_dir)

    with TestClient(app) as client:
        run._client = client

        print("\n" + "=" * 60)
        print("  Binance app (online, multi-session) tests")
        print("=" * 60)

        ok, fail = 0, 0

        # ── Step 0: Register online session ──
        if run(
            "register_online_session",
            "POST",
            "/api/sessions/register",
            json_body={
                "session_id": SESSION_ID,
                "mode": "online",
                "api_key": api_key,
                "api_secret": api_secret,
            },
            expect_keys=["session_id", "mode"],
            headers={},
        ):
            ok += 1
        else:
            fail += 1

        print("  等待 Collector 拉取 OHLCV ...")
        time.sleep(3)

        # ── Shared endpoints ──
        if run("health", "GET", "/health", expect_keys=["status"], headers={}):
            ok += 1
        else:
            fail += 1

        if run("get_ohlcv", "GET", "/api/ohlcv/BTCUSDT", params={"window": 60}, expect_keys=["data"], headers={}):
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

        # ── Per-session endpoints ──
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
                "quantity": 0.002,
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

        if run("get_trades", "GET", "/api/trades", params={"limit": 10}):
            ok += 1
        else:
            fail += 1

        if run("get_trade_stats", "GET", "/api/trades/stats", expect_keys=["total_trades"]):
            ok += 1
        else:
            fail += 1

        if run(
            "dashboard_performance",
            "GET",
            "/api/dashboard/performance",
            params={"symbol": "BTCUSDT", "window": 60},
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


if __name__ == "__main__":
    main()
