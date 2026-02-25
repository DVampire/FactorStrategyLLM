"""
Verify OHLCV parity: Live (OHLCVDatabase) vs FastSim (download_bars).

Goal
  Ensure that after switching live OHLCV to USDT-M futures (fapi), the
  downloaded bars are identical to what fast simulated backtests use.

How it works
  - FastSim path: src.api.binance.fast_simulated_client.download_bars (requests → fapi)
  - Live path:    src.api.binance.market.ohlcv.OHLCVDatabase.download (Database._http_get → fapi)
    Writes to a temporary SQLite DB, then reads back via query_range().

Usage
  python examples/verify_live_vs_fast_sim_ohlcv.py --symbol BTCUSDT --start "2026-02-25 00:00:00" --end "2026-02-25 06:00:00"
"""

from __future__ import annotations

from pathlib import Path
import argparse
import os
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Dict, List, Tuple

# Ensure repository root is on sys.path when running as a script.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _parse_utc(ts: str) -> datetime:
    return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)


def _as_keyed(bars: List[dict]) -> Dict[str, dict]:
    return {str(b["timestamp"]): b for b in bars}


def _float_eq(a: float, b: float, tol: float = 1e-12) -> bool:
    return abs(float(a) - float(b)) <= tol


def compare_bars(live: List[dict], sim: List[dict]) -> Tuple[bool, str]:
    live_k = _as_keyed(live)
    sim_k = _as_keyed(sim)

    live_ts = sorted(live_k.keys())
    sim_ts = sorted(sim_k.keys())

    if live_ts != sim_ts:
        only_live = [t for t in live_ts if t not in sim_k]
        only_sim = [t for t in sim_ts if t not in live_k]
        msg = [
            f"timestamp sets differ: live={len(live_ts)} sim={len(sim_ts)}",
            f"only_in_live={len(only_live)} only_in_sim={len(only_sim)}",
        ]
        if only_live:
            msg.append(f"only_in_live_sample={only_live[:5]}")
        if only_sim:
            msg.append(f"only_in_sim_sample={only_sim[:5]}")
        return False, "\n".join(msg)

    mismatches: List[str] = []
    for ts in live_ts:
        a = live_k[ts]
        b = sim_k[ts]
        for col in ("open", "high", "low", "close", "volume"):
            if not _float_eq(a.get(col, 0.0), b.get(col, 0.0)):
                mismatches.append(
                    f"{ts} {col}: live={a.get(col)} sim={b.get(col)}"
                )
                if len(mismatches) >= 10:
                    break
        if len(mismatches) >= 10:
            break

    if mismatches:
        return False, "value mismatches (showing up to 10):\n" + "\n".join(mismatches)

    return True, f"OK: identical bars={len(live_ts)} (timestamps and OHLCV match)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--start", required=True, help='UTC "YYYY-mm-dd HH:MM:SS"')
    ap.add_argument("--end", required=True, help='UTC "YYYY-mm-dd HH:MM:SS"')
    ap.add_argument("--interval", default="1m")
    ap.add_argument("--batch-size", type=int, default=1500, help="Match fast sim limit=1500 by default")
    args = ap.parse_args()

    # Import locally so repo root imports resolve when run from workspace root.
    from src.api.binance.fast_simulated_client import download_bars as sim_download
    from src.api.binance.market.ohlcv import OHLCVDatabase

    sym = args.symbol.upper()
    start_dt = _parse_utc(args.start)
    end_dt = _parse_utc(args.end)
    if end_dt <= start_dt:
        raise SystemExit("--end must be > --start")

    # ---- FastSim download (fapi) ----
    sim_bars = sim_download(sym, start_dt, end_dt, interval=args.interval)

    # ---- Live download path (OHLCVDatabase.download) ----
    tmp_dir = os.path.join("workdir", "tmp_verify")
    os.makedirs(tmp_dir, exist_ok=True)
    db_path = os.path.join(tmp_dir, f"verify_ohlcv_{sym}_{args.interval}.db")

    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")

    @contextmanager
    def _connect():
        try:
            yield conn
        except Exception:
            conn.rollback()
            raise

    ohlcv = OHLCVDatabase(_connect, interval=args.interval, market="futures")
    ohlcv.create_table(conn)
    conn.commit()

    ohlcv.download(sym, start_dt, end_dt, interval=args.interval, batch_size=args.batch_size)
    live_bars = ohlcv.query_range(sym, args.start, args.end)

    ok, detail = compare_bars(live_bars, sim_bars)

    # Summary
    def _meta(bars: List[dict]) -> str:
        if not bars:
            return "empty"
        return f"{len(bars)} bars [{bars[0]['timestamp']} .. {bars[-1]['timestamp']}]"

    print(f"SIM : {_meta(sim_bars)}")
    print(f"LIVE: {_meta(live_bars)} (db={db_path})")
    print(detail)

    conn.close()
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())

