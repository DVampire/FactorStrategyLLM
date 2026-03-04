"""
Test MarketDatabaseManager — 历史下载 + 实时 WS 流。

运行:
  # 仅测试历史下载（默认）
  python tests/test_database.py

  # 同时测试 WS 实时流（等待 30s 接收数据）
  python tests/test_database.py --ws

  # 指定 WS 等待时长（秒）
  python tests/test_database.py --ws --ws-seconds 60
"""

import argparse
import os
from argparse import Namespace
import sys
import tempfile
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd

from dotenv import load_dotenv
load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.logger import logger
from src.api.binance.market.manager import MarketDatabaseManager

# ======================================================================
# Test 1: 历史数据下载 + 查询
# ======================================================================

def test_query_latest(save_dir: str):
    sym = "BTCUSDT"
    end = datetime.now(tz=timezone.utc).replace(second=0, microsecond=0)
    start = end - timedelta(hours=1)

    db = MarketDatabaseManager(
        db_path=os.path.join(save_dir, "test.db"),
        symbols=[sym],
        start=start,
        end=end,
    )

    rows = db.query_latest(sym, window=60)
    assert len(rows) > 0, "下载后 query_latest 不应为空"
    df = pd.DataFrame(rows)
    print(f"\n--- query_latest({sym}, window=60): {len(df)} rows ---")
    print(df.to_string())
    print()

    bar = rows[0]
    expected_keys = [
        "symbol", "timestamp", "open", "high", "low", "close", "volume",
        "funding_rate", "index_price", "mark_price", "basis", "basis_rate",
        "open_interest", "open_interest_value",
        "long_short_ratio", "long_account", "short_account",
        "taker_buy_sell_ratio", "taker_buy_vol", "taker_sell_vol",
        "liq_long_usd", "liq_short_usd",
    ]
    for key in expected_keys:
        assert key in bar, f"缺少字段: {key}"
    print(f"[PASS] bar 字段完整: {list(bar.keys())}")

    timestamps = [r["timestamp"] for r in rows]
    assert timestamps == sorted(timestamps), "应按时间升序"
    print(f"[PASS] 时间升序 [{timestamps[0]} ... {timestamps[-1]}]")

    for field in ["funding_rate", "open_interest", "long_short_ratio",
                  "taker_buy_sell_ratio", "basis", "liq_long_usd"]:
        has = sum(1 for r in rows if r[field] is not None)
        print(f"[INFO] {field} 有值: {has}/{len(rows)}")

    rows_small = db.query_latest(sym, window=10)
    assert 0 < len(rows_small) <= len(rows)
    print(f"[PASS] query_latest(10min) 返回 {len(rows_small)} 条")

    start_str = start.strftime("%Y-%m-%d %H:%M:%S")
    end_str = end.strftime("%Y-%m-%d %H:%M:%S")
    rows_range = db.query_range(sym, start_str, end_str)
    assert len(rows_range) > 0
    print(f"[PASS] query_range 返回 {len(rows_range)} 条")

    ts = db.get_latest_timestamp(sym)
    assert ts is not None
    print(f"[PASS] get_latest_timestamp = {ts}")

    print("\n✅ test_query_latest passed.")
    return db


# ======================================================================
# Test 2: WebSocket 实时流
# ======================================================================

def test_websocket(save_dir: str, wait_seconds: int = 30):
    sym = "BTCUSDT"

    print(f"\n{'='*60}")
    print(f"  WebSocket 实时流测试 (等待 {wait_seconds}s)")
    print(f"{'='*60}")

    db = MarketDatabaseManager(
        db_path=os.path.join(save_dir, "ws_test.db"),
        symbols=[sym],
        interval="1m",
        live=True,
    )

    assert db.live, "live 应为 True"
    print(f"\n[INFO] live={db.live}, symbols={db.symbols}")
    print(f"[INFO] 启动线程数: {len(db._threads)}")
    for t in db._threads:
        print(f"  - {t.name}: alive={t.is_alive()}")

    alive_count = sum(1 for t in db._threads if t.is_alive())
    assert alive_count > 0, "至少应有一个采集线程存活"
    print(f"[PASS] {alive_count} 个线程存活")

    # 记录采集前的最新时间戳
    ts_before = db.get_latest_timestamp(sym)
    print(f"\n[INFO] 采集前最新时间戳: {ts_before}")

    # 等待 WS 推送数据（每 5s 打印一次状态）
    print(f"\n--- 等待数据推送 ({wait_seconds}s) ---")
    for elapsed in range(0, wait_seconds, 5):
        remaining = wait_seconds - elapsed
        if remaining <= 0:
            break
        sleep_dur = min(5, remaining)
        time.sleep(sleep_dur)

        ts_now = db.get_latest_timestamp(sym)
        bars_now = db.query_latest(sym, window=3)
        bar_count = len(bars_now)
        latest_close = bars_now[-1]["close"] if bars_now else "N/A"
        print(f"  [{elapsed + sleep_dur:3d}s] latest_ts={ts_now}, "
              f"bars(3min)={bar_count}, close={latest_close}")

    # 验证采集结果
    print(f"\n--- 验证采集结果 ---")

    # OHLCV
    ts_after = db.get_latest_timestamp(sym)
    bars = db.query_latest(sym, window=5)
    print(f"[INFO] OHLCV: latest_ts={ts_after}, 最近5min共 {len(bars)} 条")
    if bars:
        latest = bars[-1]
        print(f"  最新 bar: ts={latest['timestamp']} "
              f"O={latest['open']} H={latest['high']} "
              f"L={latest['low']} C={latest['close']} V={latest['volume']}")
    has_ohlcv = len(bars) > 0
    status = "PASS" if has_ohlcv else "WARN"
    print(f"[{status}] OHLCV 有数据: {has_ohlcv}")

    # Funding rate
    if ts_after:
        fr = db.get_funding_rate_at(sym, ts_after)
        print(f"[INFO] funding_rate @ {ts_after}: {fr}")
    fr_ts = db.get_latest_funding_time(sym)
    print(f"[INFO] 最新 funding_time: {fr_ts}")

    # Open Interest (REST 轮询，间隔 300s，可能尚未触发)
    if ts_after:
        oi = db.get_open_interest_at(sym, ts_after)
        print(f"[INFO] open_interest @ {ts_after}: {oi}")

    # 检查 enriched bars
    enriched = db.query_latest(sym, window=3)
    if enriched:
        sample = enriched[-1]
        aux_fields = ["funding_rate", "open_interest", "long_short_ratio",
                      "taker_buy_sell_ratio", "basis", "liq_long_usd"]
        for f in aux_fields:
            val = sample.get(f)
            tag = "✓" if val is not None else "·"
            print(f"  {tag} {f} = {val}")
        print(f"  [INFO] enriched bars: {enriched}")

    # 线程健康
    alive_after = sum(1 for t in db._threads if t.is_alive())
    print(f"\n[INFO] 线程存活: {alive_after}/{len(db._threads)}")
    for t in db._threads:
        print(f"  - {t.name}: alive={t.is_alive()}")

    # 停止采集
    print(f"\n--- 停止采集 ---")
    db.stop_collecting()
    time.sleep(1)
    alive_final = sum(1 for t in db._threads if t.is_alive())
    print(f"[INFO] 停止后线程: {alive_final}/{len(db._threads)}")

    if has_ohlcv:
        print("\n✅ test_websocket passed.")
    else:
        print("\n⚠️  test_websocket: OHLCV 无新数据（WS 可能未在等待时间内推送完整 bar）")


# ======================================================================
# CLI
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Test MarketDatabaseManager: 历史下载 + WS 实时流",
    )
    parser.add_argument(
        "--ws", 
        default=True,
        help="同时测试 WebSocket 实时流",
    )
    parser.add_argument(
        "--ws-seconds", 
        type=int, 
        default=120,
        help="WS 测试等待秒数 (默认 120)",
    )
    args = parser.parse_args()
    
    save_dir = os.path.join(ROOT, "workdir", "tests")
    os.makedirs(save_dir, exist_ok=True)
    
    config = Namespace(log_path=os.path.join(ROOT, "workdir", "tests", "test_database.log"))
    logger.initialize(config=config)
    logger.info("Test started")

    test_query_latest(save_dir=save_dir)
    if args.ws:
        test_websocket(save_dir=save_dir, wait_seconds=args.ws_seconds)

    print("\n" + "=" * 60)
    print("  All tests completed.")
    print("=" * 60)
    logger.info("Test completed")

if __name__ == "__main__":
    main()
