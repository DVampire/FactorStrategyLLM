"""
Download Binance BTCUSDT perpetual futures 1m OHLCV data.
Saves to tests/btcusdt_perp_1m.csv
"""

import time
import pandas as pd
import requests
from datetime import datetime, timezone

BASE_URL = "https://fapi.binance.com"
SYMBOL = "BTCUSDT"
INTERVAL = "1m"
LIMIT = 1500  # max per request


def fetch_klines(symbol: str, interval: str, start_ms: int, end_ms: int) -> list:
    url = f"{BASE_URL}/fapi/v1/klines"
    params = {
        "symbol": symbol,
        "interval": interval,
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": LIMIT,
    }
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()


def download(start: str, end: str, output: str = "tests/btcusdt_perp_1m.csv"):
    """
    start / end: 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS' (UTC)
    """
    start_ms = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp() * 1000)
    end_ms   = int(datetime.fromisoformat(end).replace(tzinfo=timezone.utc).timestamp() * 1000)

    all_rows = []
    cursor = start_ms

    while cursor < end_ms:
        rows = fetch_klines(SYMBOL, INTERVAL, cursor, end_ms)
        if not rows:
            break
        all_rows.extend(rows)
        last_open_time = rows[-1][0]
        cursor = last_open_time + 60_000  # advance by 1 minute
        print(f"  fetched up to {datetime.fromtimestamp(last_open_time / 1000, tz=timezone.utc).isoformat()}"
              f"  total bars: {len(all_rows)}", end="\r")
        if len(rows) < LIMIT:
            break
        time.sleep(0.1)  # be polite to the API

    print()

    columns = ["open_time", "open", "high", "low", "close", "volume",
               "close_time", "quote_volume", "trades",
               "taker_buy_base_volume", "taker_buy_quote_volume", "ignore"]
    df = pd.DataFrame(all_rows, columns=columns)

    # keep only useful columns, convert types
    df = df[["open_time", "open", "high", "low", "close", "volume", "trades"]].copy()
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["trades"] = df["trades"].astype(int)
    df = df.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)

    df.to_csv(output, index=False)
    print(f"Saved {len(df)} bars to {output}")
    print(df.head())
    return df


if __name__ == "__main__":
    import argparse
    from datetime import timedelta

    parser = argparse.ArgumentParser(description="Download BTCUSDT perp 1m OHLCV from Binance")
    parser.add_argument("--start", type=str, default="2026-02-23T00:00:00", help="Start date, e.g. 2025-01-01 or '2025-01-01 08:00:00' (UTC)")
    parser.add_argument("--end",   type=str, default="2026-03-23T00:00:00", help="End date,   e.g. 2025-02-01 or '2025-02-01 08:00:00' (UTC)")
    parser.add_argument("--output", type=str, default="tests/btcusdt_perp_1m.csv", help="Output CSV path")
    args = parser.parse_args()

    now = datetime.now(tz=timezone.utc).replace(second=0, microsecond=0)
    end_str   = args.end   if args.end   else now.strftime("%Y-%m-%d %H:%M:%S")
    start_str = args.start if args.start else (now - timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")

    download(start=start_str, end=end_str, output=args.output)
