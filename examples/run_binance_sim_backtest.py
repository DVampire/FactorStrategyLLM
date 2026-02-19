"""
Binance Sim 回测脚本 — 选择策略 + 回测时间 + 实时 Web Dashboard

在 sim 模式下逐 bar 回测 src/strategy/futures/ 中的策略，
回测过程中启动 Web Dashboard，可以在浏览器中实时查看回测进度和结果。

用法:
  # 使用 momentum_breakout 策略回测最近一周
  python examples/run_binance_sim_backtest.py \\
      --strategy momentum_breakout \\
      --start 2026-02-10T00:00 --end 2026-02-17T00:00

  # 使用 mean_reversion 策略，自定义 symbols 和初始余额
  python examples/run_binance_sim_backtest.py \\
      --strategy mean_reversion \\
      --start 2026-02-01T00:00 --end 2026-02-07T00:00 \\
      --symbols BTCUSDT ETHUSDT --balance 50000

  # 列出所有可用策略
  python examples/run_binance_sim_backtest.py --list-strategies

可用策略:
  adaptive_trend_fusion   — 保守多因子趋势跟踪 (ADX > 20)
  mean_reversion          — 均值回归 (ADX < 22, 震荡市)
  funding_rate_arbitrage  — 资金费率套利 (极端费率)
  momentum_breakout       — 动量突破 (波动率压缩后突破)
  volatility_grid         — 波动率网格 (ADX < 25)
  multi_timeframe_confluence — 多时间框架共振
  liquidation_cascade     — 清算瀑布猎杀
  agent_futures           — LLM Agent 元策略 (需 LLM API Key)

Dashboard:
  回测启动后会自动打开浏览器 http://localhost:8001
  Dashboard 实时显示: K 线图、持仓、订单、累计收益、交易记录、策略决策等
"""

import argparse
import asyncio
import json
import os
import sys
import threading
import time
import traceback
import webbrowser
from argparse import Namespace
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.logger import logger

# ---------------------------------------------------------------------------
# Available strategies (same as src/strategy/futures/)
# ---------------------------------------------------------------------------
AVAILABLE_STRATEGIES = {
    "adaptive_trend_fusion":      "保守多因子趋势跟踪 (ADX > 20, 杠杆 5-10x)",
    "mean_reversion":             "均值回归 (ADX < 22, 震荡市, 杠杆 3-5x)",
    "funding_rate_arbitrage":     "资金费率套利 (极端费率, 杠杆 2-3x)",
    "momentum_breakout":          "动量突破 (波动率压缩后突破, 杠杆 5-8x)",
    "volatility_grid":            "波动率网格 (ADX < 25, 杠杆 2-3x)",
    "multi_timeframe_confluence": "多时间框架共振 (多 TF 方向一致, 杠杆 5-7x)",
    "liquidation_cascade":        "清算瀑布猎杀 (成交量爆发, 杠杆 5-8x)",
    "agent_futures":              "LLM Agent 元策略 (智能调度上述 7 个子策略)",
}

AVAILABLE_FACTOR_NAMES = [
    'adx', 'atr', 'bb_width', 'bb', 'beta', 'cci', 'cnt', 'cord', 'corr',
    'chop', 'hurst',
    'ema', 'imax', 'imin', 'imxd', 'kdj', 'klen', 'klow', 'kmid', 'kup',
    'ksft', 'logvol', 'ma', 'macd', 'max', 'mfi', 'min', 'obv', 'qtld',
    'qtlu', 'rank', 'roc', 'rsi', 'rsv', 'sma', 'std', 'sum', 'vsum',
    'vma', 'vstd', 'vwap', 'wvma', 'zscore_price','er',
]

_FUNDING_RATE_STRATEGIES = {"funding_rate_arbitrage", "agent_futures"}


# ---------------------------------------------------------------------------
# Dashboard HTML (from src/api/binance/dashboard.py, no langflow dependency)
# ---------------------------------------------------------------------------

def _load_dashboard_html() -> str:
    """Load DASHBOARD_HTML from src/api/binance/dashboard.py."""
    from src.api.binance.dashboard import DASHBOARD_HTML
    return DASHBOARD_HTML


def _create_dashboard_app(
    api_url: str, session_id: str = "",
    strategy_name: str = "", backtest_period: str = "",
    backtest_start: str = "", backtest_end: str = "",
):
    """Create a standalone dashboard FastAPI app with reverse proxy.

    For backtest mode, intercepts /api/ohlcv/ calls and rewrites them
    to use a time-range query (start..end) instead of datetime.now()-based
    query, so the chart always shows the backtest period bars.
    """
    import httpx
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse, Response

    app = FastAPI(title="Backtest Dashboard", docs_url=None, redoc_url=None)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    backend_base = api_url.rstrip("/")
    _bt_start = backtest_start
    _bt_end = backtest_end

    def _get_html():
        raw = _load_dashboard_html()
        h = raw.replace("__API_BASE__", "")
        h = h.replace("__SESSION_ID__", session_id)
        # Backtest mode: use larger default window, faster refresh
        h = h.replace("let currentWindow = 240;", "let currentWindow = 43200;")
        h = h.replace('<option value="240" selected>4H</option>',
                       '<option value="240">4H</option>')
        h = h.replace('<option value="10080">7D</option>',
                       '<option value="10080">7D</option>\n'
                       '          <option value="43200" selected>30D</option>')
        h = h.replace("const REFRESH_MS = 60000;", "const REFRESH_MS = 3000;")
        # Replace title for backtest mode
        h = h.replace(
            "<title>Live Trading Dashboard</title>",
            f"<title>Backtest: {strategy_name}</title>",
        )
        h = h.replace(
            '<span class="text-base font-semibold tracking-tight">Live Trading</span>',
            f'<span class="text-base font-semibold tracking-tight">Backtest: {strategy_name}</span>',
        )
        h = h.replace(
            '<span class="text-xs text-slate-500 font-medium ml-1">Dashboard</span>',
            f'<span class="text-xs text-slate-500 font-medium ml-1">{backtest_period}</span>',
        )
        return h

    @app.get("/", response_class=HTMLResponse)
    @app.get("/dashboard", response_class=HTMLResponse)
    async def serve_dashboard():
        return HTMLResponse(content=_get_html())

    @app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    async def reverse_proxy(request: Request, path: str):
        # Intercept OHLCV calls: rewrite to range query for backtest period
        if path.startswith("ohlcv/") and _bt_start and _bt_end:
            # e.g. /api/ohlcv/BTCUSDT?window=43200
            symbol = path.split("/", 1)[1].split("?")[0].upper()
            target_url = f"{backend_base}/api/ohlcv/{symbol}/range"
            target_url += f"?start={_bt_start}&end={_bt_end}"
        else:
            target_url = f"{backend_base}/api/{path}"
            if request.url.query:
                target_url += f"?{request.url.query}"

        fwd_headers = {
            k: v for k, v in request.headers.items()
            if k.lower() not in ("host", "content-length")
        }
        body = await request.body()
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.request(
                method=request.method,
                url=target_url,
                headers=fwd_headers,
                content=body,
            )
        excluded = {"content-encoding", "content-length", "transfer-encoding"}
        resp_headers = {
            k: v for k, v in resp.headers.items()
            if k.lower() not in excluded
        }
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            headers=resp_headers,
        )

    @app.get("/health")
    async def health():
        return {"status": "ok", "service": "backtest-dashboard", "backend": backend_base}

    return app


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
# "adaptive_trend_fusion":      "保守多因子趋势跟踪 (ADX > 20, 杠杆 5-10x)",
# "mean_reversion":             "均值回归 (ADX < 22, 震荡市, 杠杆 3-5x)",
# "funding_rate_arbitrage":     "资金费率套利 (极端费率, 杠杆 2-3x)",
# "momentum_breakout":          "动量突破 (波动率压缩后突破, 杠杆 5-8x)",
# "volatility_grid":            "波动率网格 (ADX < 25, 杠杆 2-3x)",
# "multi_timeframe_confluence": "多时间框架共振 (多 TF 方向一致, 杠杆 5-7x)",
# "liquidation_cascade":        "清算瀑布猎杀 (成交量爆发, 杠杆 5-8x)",
# "agent_futures":              "LLM Agent 元策略 (智能调度上述 7 个子策略)",

def parse_args():
    parser = argparse.ArgumentParser(
        description="Binance Sim 回测: 选择策略 + 时间段, 实时 Web Dashboard 查看结果",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(
            f"  {name:30s} {desc}" for name, desc in AVAILABLE_STRATEGIES.items()
        ),
    )
    parser.add_argument(
        "--strategy", "-s",
        type=str,
        default="mean_reversion",
        choices=list(AVAILABLE_STRATEGIES.keys()),
        help="策略名称 (default: momentum_breakout)",
    )
    parser.add_argument(
        "--start",
        type=str,
        default="2026-02-10T00:00:00",
        help="回测开始时间 (UTC), e.g. 2026-02-10T00:00",
    )
    parser.add_argument(
        "--end",
        type=str,
        default="2026-02-17T00:00:00",
        help="回测结束时间 (UTC), e.g. 2026-02-17T00:00",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["BTCUSDT", "ETHUSDT"],
        help="交易对列表 (default: BTCUSDT ETHUSDT)",
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default="BTCUSDT",
        help="回测交易对 (策略执行的目标 symbol, default: BTCUSDT)",
    )
    parser.add_argument(
        "--balance",
        type=float,
        default=10000.0,
        help="初始余额 USDT (default: 10000)",
    )
    parser.add_argument(
        "--interval",
        type=str,
        default="1m",
        choices=["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h"],
        help="K 线周期 (default: 1m).  推荐 momentum_breakout 使用 15m 或 1h",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=300,
        help="策略输入的 OHLCV 窗口 (bars, default: 300).  需 >= 200 以支持 EMA(200)",
    )
    parser.add_argument(
        "--api-port",
        type=int,
        default=8000,
        help="API 服务端口 (default: 8000)",
    )
    parser.add_argument(
        "--dashboard-port",
        type=int,
        default=8001,
        help="Dashboard 服务端口 (default: 8001)",
    )
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="不启动 Dashboard Web 服务",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="不自动打开浏览器",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=0.0,
        help="回测速度: 每 bar 间隔秒数, 0=全速 (default: 0)",
    )
    parser.add_argument(
        "--list-strategies",
        action="store_true",
        help="列出所有可用策略并退出",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Dry run 模式: 不实际下单, 只记录信号",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="跳过生成回测报告 (默认: 生成 CSV + TXT 报告)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Strategy initialization
# ---------------------------------------------------------------------------

async def init_strategy(strategy_name: str):
    """Initialize factor_manager, strategy_manager and return strategy instance."""
    from src.factor import factor_manager
    from src.strategy import strategy_manager
    from src.model import model_manager
    from src.logger import logger

    log_path = os.path.join(ROOT, "workdir", "binance_backtest_logs", "backtest.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log_config = Namespace(log_path=log_path)
    logger.initialize(config=log_config)

    await model_manager.initialize()
    await factor_manager.initialize(factor_names=AVAILABLE_FACTOR_NAMES)
    await strategy_manager.initialize(strategy_names=[strategy_name])

    strategy = await strategy_manager.get(strategy_name)
    if strategy is None:
        raise ValueError(
            f"Strategy '{strategy_name}' not found. "
            f"Available: {await strategy_manager.list()}"
        )
    return strategy


# ---------------------------------------------------------------------------
# Backtest engine
# ---------------------------------------------------------------------------

class BacktestEngine:
    """Sim 环境逐 bar 回测引擎, 通过 HTTP API 与 Binance sim server 交互。"""

    def __init__(
        self,
        api_url: str,
        session_id: str,
        strategy_name: str,
        symbol: str,
        ohlcv_window: int,
        initial_equity: float,
        dry_run: bool = False,
        speed: float = 0.0,
    ):
        self.api_url = api_url.rstrip("/")
        self.session_id = session_id
        self.strategy_name = strategy_name
        self.symbol = symbol.upper()
        self.ohlcv_window = ohlcv_window
        self.initial_equity = initial_equity
        self.dry_run = dry_run
        self.speed = speed
        self._headers = {"X-Session-Id": session_id}
        self._strategy = None
        self._total_bars = 0
        self._processed_bars = 0
        self._total_orders = 0
        self._total_decisions = 0
        self._errors = 0
        self._diag_reason_counts: Dict[str, int] = {}

    async def run(
        self,
        db,
        sim_client,
        session_db,
        all_bars: List[dict],
        loop: asyncio.AbstractEventLoop,
    ):
        """Execute backtest: iterate bars, call strategy, place orders."""
        import requests

        self._strategy = await init_strategy(self.strategy_name)
        self._total_bars = len(all_bars)
        needs_funding_rate = self.strategy_name in _FUNDING_RATE_STRATEGIES

        print(f"\n{'='*70}")
        print(f"  BACKTEST START")
        print(f"  Strategy:  {self.strategy_name}")
        print(f"  Symbol:    {self.symbol}")
        print(f"  Bars:      {self._total_bars}")
        print(f"  Period:    {all_bars[0]['timestamp']} → {all_bars[-1]['timestamp']}")
        print(f"  Balance:   {self.initial_equity} USDT")
        print(f"  Dry Run:   {self.dry_run}")
        print(f"{'='*70}\n")

        for i, bar in enumerate(all_bars):
            self._processed_bars = i + 1
            ts = bar["timestamp"]

            # 1. Update sim client with current bar
            sim_client.set_current_bar(self.symbol, bar)
            sim_client.set_current_timestamp(ts)

            # 2. Process TP/SL triggers + liquidation
            # Capture position state BEFORE processing bar so CLOSE logs are consistent.
            pos_before_bar = 0.0
            entry_before_bar = 0.0
            try:
                positions_pre = sim_client.get_positions()
                for p in positions_pre:
                    if p.get("symbol", "").upper() == self.symbol:
                        pos_before_bar = float(p.get("positionAmt", 0) or 0)
                        entry_before_bar = float(p.get("entryPrice", 0) or 0)
                        break
            except Exception:
                pass

            filled_orders = sim_client.process_bar(self.symbol, bar)
            last_exit_price: Optional[float] = None
            for fo in filled_orders:
                pnl = fo.get("realizedPnl", 0)
                fee = fo.get("fee", 0)
                side_str = fo.get("side", "")
                fo_type = fo.get("type", "")
                label = "LIQUIDATION" if fo_type == "LIQUIDATION" else "TP/SL FILLED"
                print(
                    f"  [{ts}] {label}: {side_str} "
                    f"@ {fo.get('avgPrice', 0):.2f}, "
                    f"PnL={pnl:+.2f}, Fee={fee:.4f}"
                )
                # Track exit price for strategy's risk-state update (non-liquidation only)
                if fo_type != "LIQUIDATION":
                    _avg = fo.get("avgPrice", 0)
                    if _avg:
                        last_exit_price = float(_avg)
                # Record TP/SL execution to session DB
                try:
                    exit_price = fo.get("avgPrice", 0)
                    session_db.insert_trade({
                        "timestamp": ts,
                        "symbol": self.symbol,
                        "side": side_str,
                        "signal": "CLOSE",
                        "order_type": fo.get("type", "STOP_MARKET"),
                        "quantity": fo.get("executedQty", 0),
                        "price": exit_price,
                        "position_before": pos_before_bar,
                        "position_after": 0.0,
                        "entry_price": entry_before_bar if entry_before_bar else None,
                        "exit_price": exit_price,
                        "realized_pnl": pnl,
                        "fee": fee,
                        "strategy_name": self.strategy_name,
                        "order_id": fo.get("orderId"),
                        "status": "FILLED",
                        "note": f"TP/SL auto-close ({fo.get('type', '')})",
                    })
                except Exception:
                    pass
                try:
                    session_db.insert_trade_log({
                        "timestamp": ts,
                        "symbol": self.symbol,
                        "signal": "CLOSE",
                        "mark_price": fo.get("avgPrice", 0),
                        "strategy_name": self.strategy_name,
                        "quantity": fo.get("executedQty", 0),
                        "order_id": fo.get("orderId"),
                        "note": f"TP/SL auto-close ({fo.get('type', '')})",
                    })
                except Exception:
                    pass

            # 3. Build OHLCV window for strategy
            window_start_idx = max(0, i - self.ohlcv_window + 1)
            window_bars = all_bars[window_start_idx:i + 1]
            if len(window_bars) < 30:
                if i % 100 == 0:
                    print(f"  [{ts}] Warming up... ({len(window_bars)}/{self.ohlcv_window} bars)")
                continue

            df = pd.DataFrame(window_bars)
            for col in ["open", "high", "low", "close", "volume"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

            # 4. Get current position & equity
            current_pos = 0.0
            current_entry_price = 0.0
            try:
                positions = sim_client.get_positions()
                for p in positions:
                    if p.get("symbol", "").upper() == self.symbol:
                        current_pos = float(p.get("positionAmt", 0))
                        current_entry_price = float(p.get("entryPrice", 0) or 0)
                        break
            except Exception:
                pass

            equity = self.initial_equity
            try:
                stats = sim_client.get_simulated_stats()
                equity = float(stats.get("equity", self.initial_equity))
            except Exception:
                pass

            # 5. Call strategy
            call_kwargs: Dict[str, Any] = {
                "current_pos": current_pos,
                "equity": equity,
                "last_exit_price": last_exit_price,
            }
            if needs_funding_rate:
                try:
                    fr_data = sim_client.get_funding_rate(self.symbol)
                    call_kwargs["funding_rate"] = float(fr_data.get("funding_rate", 0.0001))
                except Exception:
                    call_kwargs["funding_rate"] = 0.0001

            try:
                result = await self._strategy(df, **call_kwargs)
            except Exception as e:
                self._errors += 1
                if self._errors <= 5:
                    print(f"  [{ts}] STRATEGY ERROR: {e}")
                    traceback.print_exc()
                continue

            self._total_decisions += 1
            signal = result.get("signal", "HOLD")
            order = result.get("order")
            atr = result.get("atr", 0.0)
            leverage = result.get("leverage", 1)

            # Agent meta
            agent_meta = result.get("agent_meta")
            agent_active_strategy = ""
            agent_reasoning = ""
            if agent_meta:
                agent_active_strategy = agent_meta.get("active_strategy", "")
                agent_reasoning = agent_meta.get("reasoning", "")

            # 6. Record decision to session DB
            decision_record = {
                "timestamp": ts,
                "symbol": self.symbol,
                "selected_strategy": self.strategy_name,
                "strategy_name": agent_active_strategy or self.strategy_name,
                "signal": signal,
                "price": float(df["close"].iloc[-1]),
                "current_pos": current_pos,
                "equity": round(equity, 2),
                "atr": round(atr, 4) if atr else 0,
                "leverage": leverage,
                "score": result.get("meta", {}).get("score", 0),
                "hold_bars": result.get("risk", {}).get("hold_bars", 0),
                "cooldown": result.get("risk", {}).get("cooldown_remaining", 0),
                "consecutive_losses": result.get("risk", {}).get("consecutive_losses", 0),
                "status": "HOLD",
                "reasoning": agent_reasoning,
            }

            # Extract per-bar diag reason (useful when a strategy "doesn't trade")
            try:
                meta = result.get("meta") or {}
                meta_key = agent_active_strategy or self.strategy_name
                strat_meta = meta.get(meta_key) or meta.get(self.strategy_name) or {}
                diag = strat_meta.get("diag") if isinstance(strat_meta, dict) else None
                if isinstance(diag, dict):
                    reason = diag.get("reason")
                    if reason:
                        # Store a compact note into strategy_decisions.note
                        decision_record["note"] = f"diag:{reason}"
                        r = str(reason)
                        self._diag_reason_counts[r] = self._diag_reason_counts.get(r, 0) + 1
            except Exception:
                pass

            if agent_meta:
                decision_record["agent_active_strategy"] = agent_active_strategy
                decision_record["agent_hold_bars_remaining"] = agent_meta.get("hold_bars_remaining", 0)
                decision_record["agent_period_pnl_pct"] = agent_meta.get("period_pnl_pct", 0)
                decision_record["agent_period_trades"] = agent_meta.get("period_trades", 0)
                decision_record["agent_pending_switch"] = agent_meta.get("pending_switch", False)
                decision_record["agent_reasoning"] = agent_reasoning

            # 7. Place order
            if order and signal != "HOLD" and not self.dry_run:
                try:
                    if leverage > 0:
                        try:
                            sim_client.set_leverage(self.symbol, leverage)
                        except Exception:
                            pass

                    # Capture entry BEFORE placing order (critical for flip-close PnL)
                    entry_before = current_entry_price

                    from src.api.binance.models import FuturesOrderWithTPSLRequest, OrderSide
                    req = FuturesOrderWithTPSLRequest(
                        symbol=order["symbol"],
                        side=OrderSide(order["side"]),
                        quantity=order["quantity"],
                        take_profit=order.get("take_profit"),
                        stop_loss=order.get("stop_loss"),
                        tp_sl_mode=order.get("tp_sl_mode", "PRICE"),
                        reduce_only=order.get("reduce_only"),
                    )
                    order_result = sim_client.place_order_with_tpsl(req)

                    main_order = order_result.get("main_order", {})
                    if main_order.get("status") == "REJECTED":
                        decision_record["status"] = "REJECTED"
                        decision_record["note"] = main_order.get("msg", "Insufficient margin")
                        raise RuntimeError(main_order.get("msg", "Order rejected"))

                    fill_price = float(main_order.get("avgPrice", 0))
                    if fill_price == 0:
                        fill_price = float(df["close"].iloc[-1])

                    self._total_orders += 1
                    decision_record["status"] = "ORDERED"

                    # Pull position AFTER from sim client (correct for flips/netting)
                    pos_after = current_pos
                    try:
                        positions_post = sim_client.get_positions()
                        for p in positions_post:
                            if p.get("symbol", "").upper() == self.symbol:
                                pos_after = float(p.get("positionAmt", 0) or 0)
                                break
                    except Exception:
                        # fallback to old approximate calculation
                        if order["side"] == "BUY":
                            pos_after = current_pos + order["quantity"]
                        else:
                            pos_after = current_pos - order["quantity"]

                    notional = fill_price * order["quantity"]
                    fee = float(main_order.get("fee", 0))

                    # Record to executed_trades (split flips into CLOSE + OPEN so report is correct)
                    qty = float(order["quantity"] or 0)
                    eps = 1e-12
                    is_reduce = bool(order.get("reduce_only") is True)
                    is_opposite = (
                        abs(current_pos) > eps
                        and ((current_pos > 0 and order["side"] == "SELL") or (current_pos < 0 and order["side"] == "BUY"))
                    )
                    note_base = f"backtest bar {i+1}/{self._total_bars}"

                    # reduce_only CLOSE: 单条 CLOSE 记录（不视为 flip）
                    if is_reduce and qty > 0:
                        closed_qty = min(abs(current_pos), qty)
                        realized_pnl = None
                        pnl_pct = None
                        if entry_before and closed_qty > 0:
                            if current_pos > 0:
                                realized_pnl = (fill_price - entry_before) * closed_qty
                            else:
                                realized_pnl = (entry_before - fill_price) * closed_qty
                            pnl_pct = (realized_pnl / (entry_before * closed_qty) * 100 * leverage) if entry_before else None

                        close_record = {
                            "timestamp": ts,
                            "symbol": self.symbol,
                            "side": order["side"],
                            "signal": "CLOSE",
                            "order_type": "MARKET",
                            "quantity": closed_qty,
                            "price": fill_price,
                            "leverage": leverage,
                            "notional": fill_price * closed_qty,
                            "position_before": current_pos,
                            "position_after": pos_after,
                            "entry_price": entry_before if entry_before else None,
                            "exit_price": fill_price,
                            "realized_pnl": round(realized_pnl, 4) if realized_pnl is not None else None,
                            "pnl_pct": round(pnl_pct, 4) if pnl_pct is not None else None,
                            "fee": fee,
                            "strategy_name": agent_active_strategy or self.strategy_name,
                            "order_id": main_order.get("orderId"),
                            "status": "FILLED",
                            "note": f"{note_base} | reduce-only close",
                        }
                        try:
                            session_db.insert_trade(close_record)
                        except Exception:
                            pass

                    elif is_opposite and qty > 0:
                        closed_qty = min(abs(current_pos), qty)
                        open_qty = max(qty - closed_qty, 0.0)
                        close_fee = fee * (closed_qty / qty) if qty > 0 else 0.0
                        open_fee = fee - close_fee

                        # CLOSE record: realize pnl for closed part
                        realized_pnl = None
                        pnl_pct = None
                        if entry_before and closed_qty > 0:
                            if current_pos > 0:
                                realized_pnl = (fill_price - entry_before) * closed_qty
                            else:
                                realized_pnl = (entry_before - fill_price) * closed_qty
                            pnl_pct = (realized_pnl / (entry_before * closed_qty) * 100 * leverage) if entry_before else None

                        # Position after closing the old side (may be flat or flipped)
                        if current_pos > 0:
                            pos_after_close = current_pos - closed_qty
                        else:
                            pos_after_close = current_pos + closed_qty

                        close_record = {
                            "timestamp": ts,
                            "symbol": self.symbol,
                            "side": order["side"],
                            "signal": "CLOSE",
                            "order_type": "MARKET",
                            "quantity": closed_qty,
                            "price": fill_price,
                            "leverage": leverage,
                            "notional": fill_price * closed_qty,
                            "position_before": current_pos,
                            "position_after": pos_after_close,
                            "entry_price": entry_before if entry_before else None,
                            "exit_price": fill_price,
                            "realized_pnl": round(realized_pnl, 4) if realized_pnl is not None else None,
                            "pnl_pct": round(pnl_pct, 4) if pnl_pct is not None else None,
                            "fee": close_fee,
                            "strategy_name": agent_active_strategy or self.strategy_name,
                            "order_id": main_order.get("orderId"),
                            "status": "FILLED",
                            "note": f"{note_base} | flip-close",
                        }
                        try:
                            session_db.insert_trade(close_record)
                        except Exception:
                            pass

                        if open_qty > eps and abs(pos_after) > eps:
                            open_record = {
                                "timestamp": ts,
                                "symbol": self.symbol,
                                "side": order["side"],
                                "signal": signal,
                                "order_type": "MARKET",
                                "quantity": abs(pos_after),
                                "price": fill_price,
                                "leverage": leverage,
                                "notional": fill_price * abs(pos_after),
                                "take_profit": order.get("take_profit"),
                                "stop_loss": order.get("stop_loss"),
                                "position_before": 0.0,
                                "position_after": pos_after,
                                "entry_price": fill_price,
                                "fee": open_fee,
                                "strategy_name": agent_active_strategy or self.strategy_name,
                                "order_id": main_order.get("orderId"),
                                "status": "FILLED",
                                "note": f"{note_base} | flip-open",
                            }
                            try:
                                session_db.insert_trade(open_record)
                            except Exception:
                                pass
                    else:
                        executed_record = {
                            "timestamp": ts,
                            "symbol": self.symbol,
                            "side": order["side"],
                            "signal": signal,
                            "order_type": "MARKET",
                            "quantity": order["quantity"],
                            "price": fill_price,
                            "leverage": leverage,
                            "notional": notional,
                            "take_profit": order.get("take_profit"),
                            "stop_loss": order.get("stop_loss"),
                            "position_before": current_pos,
                            "position_after": pos_after,
                            "entry_price": fill_price,
                            "fee": fee,
                            "strategy_name": agent_active_strategy or self.strategy_name,
                            "order_id": main_order.get("orderId"),
                            "status": "FILLED",
                            "note": note_base,
                        }
                        try:
                            session_db.insert_trade(executed_record)
                        except Exception:
                            pass

                    # Also record to trade_log
                    try:
                        session_db.insert_trade_log({
                            "timestamp": ts,
                            "symbol": self.symbol,
                            "signal": signal,
                            "mark_price": fill_price,
                            "strategy_name": agent_active_strategy or self.strategy_name,
                            "quantity": order["quantity"],
                            "order_id": main_order.get("orderId"),
                            "note": f"backtest bar {i+1}/{self._total_bars}",
                        })
                    except Exception:
                        pass

                    print(
                        f"  [{ts}] {signal:4s} @ {fill_price:.2f}, "
                        f"qty={order['quantity']}, lev={leverage}x, "
                        f"pos={current_pos:+.4f} → {current_pos + (order['quantity'] if signal == 'BUY' else -order['quantity']):+.4f}, "
                        f"equity={equity:.2f}"
                    )

                except Exception as e:
                    self._errors += 1
                    decision_record["status"] = "ORDER_ERROR"
                    decision_record["note"] = str(e)
                    if self._errors <= 10:
                        print(f"  [{ts}] ORDER ERROR: {e}")
            elif order and signal != "HOLD" and self.dry_run:
                decision_record["status"] = "DRY_RUN"
                if self._total_decisions % 50 == 0 or signal != "HOLD":
                    print(
                        f"  [{ts}] DRY_RUN {signal:4s} @ {float(df['close'].iloc[-1]):.2f}, "
                        f"qty={order.get('quantity', 0)}, lev={leverage}x"
                    )
            else:
                decision_record["status"] = "HOLD"

            # 8. Record decision
            try:
                session_db.insert_decision(decision_record)
            except Exception:
                pass

            # 9. Snapshot positions + equity curve (every bar)
            try:
                cur_stats = sim_client.get_simulated_stats()
                cur_equity = cur_stats.get("equity", self.initial_equity)
                cur_wallet = cur_stats.get("balance_usdt", self.initial_equity)
                cur_upnl = cur_stats.get("unrealized_pnl", 0.0)
                ret_pct = round(
                    (cur_equity - self.initial_equity) / self.initial_equity * 100
                    if self.initial_equity > 0 else 0.0,
                    4,
                )
                session_db.insert_equity_point({
                    "timestamp": ts,
                    "symbol": self.symbol,
                    "balance_usdt": round(cur_wallet, 4),
                    "equity": round(cur_equity, 4),
                    "initial_equity": self.initial_equity,
                    "return_pct": ret_pct,
                    "unrealized_pnl": round(cur_upnl, 4),
                })
            except Exception:
                pass

            try:
                positions_list = sim_client.get_positions()
                has_open = False
                for p in positions_list:
                    size = float(p.get("positionAmt", 0))
                    if size == 0:
                        continue
                    has_open = True
                    mark = float(p.get("markPrice", 0) or 0)
                    entry_p = float(p.get("entryPrice", 0) or 0)
                    unrealized = float(p.get("unRealizedProfit", 0) or 0)
                    margin = float(p.get("initialMargin", 0) or p.get("positionInitialMargin", 0) or 0)
                    lev_val = int(p.get("leverage", 1) or 1)
                    roi_pct = round(unrealized / margin * 100, 4) if margin > 0 else 0.0
                    session_db.insert_position({
                        "timestamp": ts,
                        "symbol": p.get("symbol", "").upper(),
                        "size": size,
                        "entry_price": entry_p,
                        "break_even_price": float(p.get("breakEvenPrice", 0) or 0),
                        "mark_price": mark,
                        "liq_price": float(p.get("liquidationPrice", 0) or 0),
                        "margin": round(margin, 4),
                        "pnl": round(unrealized, 4),
                        "pnl_roi_pct": roi_pct,
                        "leverage": lev_val,
                        "margin_type": p.get("marginType", "CROSSED") or "CROSSED",
                    })
                if not has_open:
                    session_db.insert_position({
                        "timestamp": ts,
                        "symbol": self.symbol,
                        "size": 0.0, "entry_price": 0.0, "break_even_price": 0.0,
                        "mark_price": float(bar.get("close", 0)),
                        "liq_price": 0.0, "margin": 0.0,
                        "pnl": 0.0, "pnl_roi_pct": 0.0,
                        "leverage": 1, "margin_type": "CROSSED",
                    })
            except Exception:
                pass

            # 10. Handle trailing stop updates
            # Only update the conditional SL order — do NOT create a new market order.
            trailing = result.get("trailing_stop", {})
            if (
                trailing.get("should_update")
                and trailing.get("sl_price")
                and not self.dry_run
                and current_pos != 0
            ):
                try:
                    close_side = "SELL" if current_pos > 0 else "BUY"
                    sim_client._cancel_existing_tpsl(self.symbol, close_side)
                    sim_client.place_conditional_order(
                        symbol=self.symbol,
                        side=close_side,
                        order_type="STOP_MARKET",
                        stop_price=trailing["sl_price"],
                        close_position=True,
                    )
                except Exception:
                    pass

            # Progress
            if (i + 1) % 500 == 0 or i == len(all_bars) - 1:
                stats = sim_client.get_simulated_stats()
                eq = stats.get("equity", 0)
                wal = stats.get("balance_usdt", 0)
                upnl = stats.get("unrealized_pnl", 0)
                liqs = stats.get("liquidation_count", 0)
                pnl_val = eq - self.initial_equity
                pnl_pct = (pnl_val / self.initial_equity * 100) if self.initial_equity > 0 else 0
                liq_str = f", Liqs: {liqs}" if liqs > 0 else ""
                upnl_str = f", UPnL: {upnl:+.2f}" if abs(upnl) > 0.01 else ""
                print(
                    f"  Progress: {i+1}/{self._total_bars} bars "
                    f"({(i+1)/self._total_bars*100:.1f}%), "
                    f"Orders: {self._total_orders}, "
                    f"Equity: {eq:.2f} USDT ({pnl_val:+.2f}, {pnl_pct:+.2f}%)"
                    f"{upnl_str}{liq_str}"
                )

            # Speed control
            if self.speed > 0:
                await asyncio.sleep(self.speed)

        # Final summary
        stats = sim_client.get_simulated_stats()
        final_equity = stats.get("equity", 0)
        final_wallet = stats.get("balance_usdt", 0)
        unrealized = stats.get("unrealized_pnl", 0)
        total_pnl = final_equity - self.initial_equity
        total_pnl_pct = (total_pnl / self.initial_equity * 100) if self.initial_equity > 0 else 0
        total_fee = stats.get("total_fee", 0)
        realized_pnl = stats.get("realized_pnl", 0)
        liq_count = stats.get("liquidation_count", 0)

        print(f"\n{'='*70}")
        print(f"  BACKTEST COMPLETE")
        print(f"{'='*70}")
        print(f"  Strategy:        {self.strategy_name}")
        print(f"  Symbol:          {self.symbol}")
        print(f"  Period:          {all_bars[0]['timestamp']} → {all_bars[-1]['timestamp']}")
        print(f"  Total Bars:      {self._total_bars}")
        print(f"  Total Decisions: {self._total_decisions}")
        print(f"  Total Orders:    {self._total_orders}")
        print(f"  Liquidations:    {liq_count}")
        print(f"  Errors:          {self._errors}")
        if self._diag_reason_counts:
            top = sorted(self._diag_reason_counts.items(), key=lambda x: x[1], reverse=True)[:12]
            print(f"  Top diag reasons:")
            for r, c in top:
                print(f"    - {r}: {c}")
        print(f"  ────────────────────────────────────")
        print(f"  Initial Balance: {self.initial_equity:.2f} USDT")
        print(f"  Final Wallet:    {final_wallet:.2f} USDT")
        print(f"  Unrealized PnL:  {unrealized:+.2f} USDT")
        print(f"  Final Equity:    {final_equity:.2f} USDT")
        print(f"  Total PnL:       {total_pnl:+.2f} USDT ({total_pnl_pct:+.2f}%)")
        print(f"  Realized PnL:    {realized_pnl:+.2f} USDT")
        print(f"  Total Fee:       {total_fee:.4f} USDT")
        print(f"{'='*70}\n")

        return {
            "strategy": self.strategy_name,
            "symbol": self.symbol,
            "total_bars": self._total_bars,
            "total_orders": self._total_orders,
            "liquidations": liq_count,
            "initial_balance": self.initial_equity,
            "final_equity": final_equity,
            "final_wallet": final_wallet,
            "unrealized_pnl": unrealized,
            "total_pnl": total_pnl,
            "total_pnl_pct": total_pnl_pct,
            "total_fee": total_fee,
        }


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def generate_report(
    session_db_path: str,
    args,
    result: Optional[dict],
    all_bars: List[dict],
) -> str:
    """Generate a post-backtest trading report.

    Outputs to workdir/binance_backtest_reports/<strategy>_<symbol>_<ts>/:
      - trades.csv        — all executed_trades rows
      - equity_curve.csv  — full equity curve
      - report.txt        — comprehensive text analysis
    Returns the report directory path.
    """
    import csv
    import math
    import sqlite3 as _sqlite3

    ts_str = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    report_dir = (
        ROOT / "workdir" / "binance_backtest_reports"
        / f"{args.strategy}_{args.symbol}_{ts_str}"
    )
    report_dir.mkdir(parents=True, exist_ok=True)

    # ── raw DB queries ──────────────────────────────────────────────────────
    conn = _sqlite3.connect(session_db_path, check_same_thread=False)
    conn.row_factory = _sqlite3.Row

    def _rows(sql, params=()):
        cur = conn.execute(sql, params)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    trades_rows   = _rows("SELECT * FROM executed_trades ORDER BY timestamp ASC")
    equity_rows   = _rows("SELECT * FROM equity_curve    ORDER BY timestamp ASC")
    conn.close()

    # ── 1. Save trades.csv ─────────────────────────────────────────────────
    trades_csv = report_dir / "trades.csv"
    if trades_rows:
        with open(trades_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(trades_rows[0].keys()))
            w.writeheader()
            w.writerows(trades_rows)

    # ── 2. Save equity_curve.csv ───────────────────────────────────────────
    equity_csv = report_dir / "equity_curve.csv"
    if equity_rows:
        with open(equity_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(equity_rows[0].keys()))
            w.writeheader()
            w.writerows(equity_rows)

    # ── 3. Core metrics ────────────────────────────────────────────────────
    initial_equity = (result or {}).get("initial_balance", args.balance)
    final_equity   = (result or {}).get("final_equity",   initial_equity)
    total_return_pct = (
        (final_equity - initial_equity) / initial_equity * 100
        if initial_equity > 0 else 0.0
    )

    # Duration
    duration_days = 0.0
    period_start = period_end = ""
    if all_bars:
        period_start = all_bars[0]["timestamp"]
        period_end   = all_bars[-1]["timestamp"]
        try:
            dt_s = datetime.strptime(period_start, "%Y-%m-%d %H:%M:%S")
            dt_e = datetime.strptime(period_end,   "%Y-%m-%d %H:%M:%S")
            duration_days = (dt_e - dt_s).total_seconds() / 86400
        except Exception:
            duration_days = len(all_bars) / 1440

    annualized_return = (
        total_return_pct / 100 * 365 / duration_days * 100
        if duration_days > 0 else 0.0
    )

    # Trades: derive open/close from position transitions (robust to flips)
    def _f(x, d=0.0):
        try:
            return float(x) if x is not None else d
        except Exception:
            return d

    eps = 1e-12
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

    open_trades = open_events
    close_trades = close_events

    pnl_values  = [float(t["realized_pnl"]) for t in pnl_trades]
    wins        = [p for p in pnl_values if p > 0]
    losses      = [p for p in pnl_values if p < 0]
    win_count   = len(wins)
    loss_count  = len(losses)
    n_pnl       = len(pnl_values)
    win_rate    = win_count / n_pnl * 100 if n_pnl > 0 else 0.0
    total_pnl   = sum(pnl_values)
    gross_profit = sum(wins)
    gross_loss   = abs(sum(losses))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
    avg_win  = sum(wins)   / len(wins)   if wins   else 0.0
    avg_loss = sum(losses) / len(losses) if losses else 0.0
    max_win  = max(pnl_values) if pnl_values else 0.0
    max_loss = min(pnl_values) if pnl_values else 0.0
    total_fee = sum(float(t.get("fee", 0) or 0) for t in trades_rows)

    # Sharpe (annualised, from daily equity returns)
    daily_returns: List[float] = []
    if equity_rows:
        daily_eq: dict = {}
        for r in equity_rows:
            day = r["timestamp"][:10]
            daily_eq[day] = float(r["equity"])
        sorted_days = sorted(daily_eq)
        for i in range(1, len(sorted_days)):
            prev = daily_eq[sorted_days[i - 1]]
            curr = daily_eq[sorted_days[i]]
            if prev > 0:
                daily_returns.append((curr - prev) / prev)
    sharpe = 0.0
    if len(daily_returns) > 1:
        mean_r = sum(daily_returns) / len(daily_returns)
        std_r  = math.sqrt(
            sum((r - mean_r) ** 2 for r in daily_returns) / (len(daily_returns) - 1)
        )
        if std_r > 0:
            sharpe = (mean_r / std_r) * math.sqrt(365)

    # Max drawdown
    max_dd = 0.0
    max_dd_start = max_dd_end = ""
    if equity_rows:
        peak_eq = float(equity_rows[0]["equity"])
        peak_ts = equity_rows[0]["timestamp"]
        for r in equity_rows:
            eq = float(r["equity"])
            if eq > peak_eq:
                peak_eq = eq
                peak_ts = r["timestamp"]
            else:
                dd = (peak_eq - eq) / peak_eq if peak_eq > 0 else 0.0
                if dd > max_dd:
                    max_dd = dd
                    max_dd_start = peak_ts
                    max_dd_end   = r["timestamp"]

    calmar = (
        annualized_return / (max_dd * 100)
        if max_dd > 0 else 0.0
    )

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

    # Long / Short opens (from open events)
    long_opens  = sum(1 for t in open_events if _f(t.get("position_after", 0)) > 0)
    short_opens = sum(1 for t in open_events if _f(t.get("position_after", 0)) < 0)
    leverages   = [int(t.get("leverage", 1) or 1) for t in open_trades]
    notionals   = [float(t.get("notional", 0) or 0) for t in open_trades]
    avg_leverage = sum(leverages) / len(leverages) if leverages else 0.0
    avg_notional = sum(notionals) / len(notionals) if notionals else 0.0
    max_notional = max(notionals) if notionals else 0.0

    # Trade pairs (entry→exit) based on position lifecycle (supports flip/partial close)
    trade_pairs: List[dict] = []
    current_entry: Optional[dict] = None
    for t in sorted(trades_rows, key=lambda x: x["timestamp"]):
        pb = _f(t.get("position_before", 0))
        pa = _f(t.get("position_after", 0))

        if abs(pb) < eps and abs(pa) > eps:
            # opened from flat
            current_entry = {
                "entry_ts": t["timestamp"],
                "side": "BUY" if pa > 0 else "SELL",
                "entry_price": _f(t.get("entry_price", None), _f(t.get("price", 0))),
                "leverage": int(t.get("leverage", 1) or 1),
            }

        rp = t.get("realized_pnl")
        if current_entry is not None and rp is not None:
            try:
                pnl = float(rp)
            except Exception:
                pnl = 0.0
            if pnl != 0.0:
                try:
                    dt_in = datetime.strptime(current_entry["entry_ts"], "%Y-%m-%d %H:%M:%S")
                    dt_out = datetime.strptime(t["timestamp"], "%Y-%m-%d %H:%M:%S")
                    trade_pairs.append({
                        "entry_ts": current_entry["entry_ts"],
                        "exit_ts": t["timestamp"],
                        "side": current_entry["side"],
                        "entry_price": float(current_entry["entry_price"] or 0),
                        "exit_price": _f(t.get("exit_price", None), _f(t.get("price", 0))),
                        "quantity": _f(t.get("quantity", 0)),
                        "leverage": int(current_entry.get("leverage", 1) or 1),
                        "pnl": pnl,
                        "fee": _f(t.get("fee", 0)),
                        "hold_mins": (dt_out - dt_in).total_seconds() / 60,
                        "exit_type": t.get("order_type", "") or "",
                    })
                except Exception:
                    pass

        if abs(pb) > eps and abs(pa) < eps:
            # fully flat → reset entry anchor
            current_entry = None

    hold_mins_list = [p["hold_mins"] for p in trade_pairs]
    avg_hold   = sum(hold_mins_list) / len(hold_mins_list)   if hold_mins_list else 0.0
    med_hold   = sorted(hold_mins_list)[len(hold_mins_list)//2] if hold_mins_list else 0.0
    min_hold   = min(hold_mins_list) if hold_mins_list else 0.0
    max_hold   = max(hold_mins_list) if hold_mins_list else 0.0

    # Exit type breakdown
    exit_types: Dict[str, int] = {}
    for t in close_trades:
        k = t.get("order_type") or "UNKNOWN"
        exit_types[k] = exit_types.get(k, 0) + 1

    # ── 4. Build report.txt ────────────────────────────────────────────────
    lines: List[str] = []

    def L(s: str = ""):   lines.append(s)
    def SEP(c="="):       L(c * 72)
    def H1(title: str):   L(); SEP("="); L(f"  {title}"); SEP("=")
    def H2(title: str):   L(); SEP("-"); L(f"  {title}"); SEP("-")

    H1("BACKTEST REPORT")
    L(f"  Generated : {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC")

    H2("1. CONFIGURATION")
    L(f"  Strategy      : {args.strategy}")
    L(f"  Symbol        : {args.symbol}")
    L(f"  Interval      : {args.interval}")
    L(f"  Period        : {args.start}  →  {args.end}")
    L(f"  Total Bars    : {(result or {}).get('total_bars', len(all_bars))}")
    L(f"  Initial Bal   : {initial_equity:.2f} USDT")
    L(f"  Dry Run       : {args.dry_run}")

    H2("2. PERFORMANCE SUMMARY")
    L(f"  Initial Balance      : {initial_equity:.4f} USDT")
    L(f"  Final Equity         : {final_equity:.4f} USDT")
    if result:
        L(f"  Final Wallet         : {result.get('final_wallet', 0):.4f} USDT")
        L(f"  Unrealized PnL       : {result.get('unrealized_pnl', 0):+.4f} USDT")
    L(f"  Total Realized PnL   : {total_pnl:+.4f} USDT")
    L(f"  Total Fee Paid       : {total_fee:.4f} USDT")
    L(f"  Net PnL (after fee)  : {total_pnl - total_fee:+.4f} USDT")
    L(f"  Total Return         : {total_return_pct:+.4f}%")
    L(f"  Annualized Return    : {annualized_return:+.4f}%  (over {duration_days:.1f} days)")
    L()
    L(f"  ── Risk Metrics ────────────────────────────────")
    L(f"  Sharpe Ratio (ann.)  : {sharpe:.4f}")
    L(f"  Max Drawdown         : {max_dd * 100:.4f}%")
    if max_dd_start:
        L(f"    DD Period          : {max_dd_start}  →  {max_dd_end}")
    L(f"  Calmar Ratio         : {calmar:.4f}")
    L(f"  Profit Factor        : {profit_factor:.4f}")

    H2("3. TRADE STATISTICS")
    L(f"  Total Executions    : {len(trades_rows)}")
    L(f"  Open  Trades        : {len(open_trades)}")
    L(f"  Close Trades        : {len(close_trades)}")
    L(f"  PnL-tracked Trades  : {n_pnl}")
    L()
    L(f"  Win  Trades         : {win_count}  ({win_rate:.2f}%)")
    L(f"  Loss Trades         : {loss_count}  ({100 - win_rate:.2f}%)")
    L(f"  Break-even Trades   : {n_pnl - win_count - loss_count}")
    L()
    L(f"  Gross Profit        : {gross_profit:+.4f} USDT")
    L(f"  Gross Loss          :  {-gross_loss:.4f} USDT")
    L(f"  Avg Win             : {avg_win:+.4f} USDT")
    L(f"  Avg Loss            : {avg_loss:+.4f} USDT")
    L(f"  Max Win             : {max_win:+.4f} USDT")
    L(f"  Max Loss            : {max_loss:+.4f} USDT")
    if avg_loss != 0:
        L(f"  Win/Loss Ratio      : {abs(avg_win / avg_loss):.4f}  (|avg win| / |avg loss|)")
    L()
    L(f"  Max Consecutive Wins   : {max_cw}")
    L(f"  Max Consecutive Losses : {max_cl}")

    H2("4. TRADE DETAILS")
    if result:
        L(f"  Liquidations        : {result.get('liquidations', 0)}")
    L(f"  Long  Opens         : {long_opens}")
    L(f"  Short Opens         : {short_opens}")
    L(f"  Avg Leverage        : {avg_leverage:.1f}x")
    L(f"  Avg Notional        : {avg_notional:.2f} USDT")
    L(f"  Max Notional        : {max_notional:.2f} USDT")
    if trade_pairs:
        L()
        L(f"  Trade Duration  ({len(trade_pairs)} matched pairs)")
        L(f"    Avg  Hold : {avg_hold:.1f} min  ({avg_hold/60:.2f} h)")
        L(f"    Median    : {med_hold:.1f} min")
        L(f"    Shortest  : {min_hold:.1f} min")
        L(f"    Longest   : {max_hold:.1f} min  ({max_hold/60:.2f} h)")
    if exit_types:
        L()
        L("  Exit Type Breakdown:")
        for k, v in sorted(exit_types.items(), key=lambda x: -x[1]):
            L(f"    {k:30s}: {v}")

    H2("5. DAILY P&L BREAKDOWN")
    if daily_pnl:
        L(f"  {'Date':12s}  {'PnL (USDT)':>14s}  {'Direction':8s}")
        L(f"  {'-'*12}  {'-'*14}  {'-'*8}")
        for day in sorted(daily_pnl):
            p = daily_pnl[day]
            dir_str = "PROFIT" if p > 0 else ("LOSS" if p < 0 else "FLAT")
            L(f"  {day:12s}  {p:+14.4f}  {dir_str}")
        prof_days = sum(1 for v in daily_pnl.values() if v > 0)
        loss_days = sum(1 for v in daily_pnl.values() if v < 0)
        L()
        L(f"  Profitable Days : {prof_days}  |  Losing Days : {loss_days}")
    else:
        L("  No closed PnL data available.")

    H2("6. TOP 10 BEST TRADES")
    if pnl_trades:
        top10 = sorted(pnl_trades, key=lambda t: float(t.get("realized_pnl") or 0), reverse=True)[:10]
        hdr = f"  {'#':>3}  {'Timestamp':19s}  {'Side':4s}  {'Price':>10s}  {'Qty':>9s}  {'PnL':>12s}  {'Fee':>8s}"
        L(hdr); L("  " + "-" * (len(hdr) - 2))
        for i, t in enumerate(top10, 1):
            L(f"  {i:3d}  {t['timestamp']:19s}  {t.get('side',''):4s}"
              f"  {float(t.get('price',0) or 0):10.2f}"
              f"  {float(t.get('quantity',0) or 0):9.5f}"
              f"  {float(t.get('realized_pnl',0) or 0):+12.4f}"
              f"  {float(t.get('fee',0) or 0):8.4f}")
    else:
        L("  No PnL data.")

    H2("7. TOP 10 WORST TRADES")
    if pnl_trades:
        worst10 = sorted(pnl_trades, key=lambda t: float(t.get("realized_pnl") or 0))[:10]
        hdr = f"  {'#':>3}  {'Timestamp':19s}  {'Side':4s}  {'Price':>10s}  {'Qty':>9s}  {'PnL':>12s}  {'Fee':>8s}"
        L(hdr); L("  " + "-" * (len(hdr) - 2))
        for i, t in enumerate(worst10, 1):
            L(f"  {i:3d}  {t['timestamp']:19s}  {t.get('side',''):4s}"
              f"  {float(t.get('price',0) or 0):10.2f}"
              f"  {float(t.get('quantity',0) or 0):9.5f}"
              f"  {float(t.get('realized_pnl',0) or 0):+12.4f}"
              f"  {float(t.get('fee',0) or 0):8.4f}")
    else:
        L("  No PnL data.")

    H2("8. TRADE PAIRS  (entry → exit)")
    if trade_pairs:
        hdr = (f"  {'#':>3}  {'Entry Time':19s}  {'Exit Time':19s}"
               f"  {'Dir':4s}  {'Entry':>9s}  {'Exit':>9s}"
               f"  {'Hold':>6s}  {'PnL':>10s}  {'ExitType'}")
        L(hdr); L("  " + "-" * (len(hdr) - 2))
        for i, p in enumerate(trade_pairs, 1):
            pnl_sign = "+" if p["pnl"] >= 0 else ""
            L(f"  {i:3d}  {p['entry_ts']:19s}  {p['exit_ts']:19s}"
              f"  {p['side']:4s}  {p['entry_price']:9.2f}  {p['exit_price']:9.2f}"
              f"  {p['hold_mins']:5.0f}m  {pnl_sign}{p['pnl']:.4f}  {p['exit_type']}")
    else:
        L("  No complete trade pairs found.")

    H2("9. FULL EXECUTION LOG")
    hdr = (f"  {'#':>4}  {'Timestamp':19s}  {'Side':4s}  {'Signal':6s}"
           f"  {'Price':>10s}  {'Qty':>9s}  {'Lev':>4s}"
           f"  {'PnL':>12s}  {'Fee':>8s}  Note")
    L(hdr); L("  " + "-" * (len(hdr) - 2))
    for i, t in enumerate(
        sorted(trades_rows, key=lambda x: x["timestamp"]), 1
    ):
        rpnl = t.get("realized_pnl")
        pnl_str = f"{float(rpnl):+12.4f}" if rpnl is not None else f"{'':12s}"
        note = (t.get("note") or "")[:40]
        L(f"  {i:4d}  {t['timestamp']:19s}  {t.get('side',''):4s}"
          f"  {t.get('signal',''):6s}"
          f"  {float(t.get('price',0) or 0):10.2f}"
          f"  {float(t.get('quantity',0) or 0):9.5f}"
          f"  {int(t.get('leverage',1) or 1):4d}"
          f"  {pnl_str}"
          f"  {float(t.get('fee',0) or 0):8.4f}"
          f"  {note}")

    L()
    SEP("=")
    L("  END OF REPORT")
    SEP("=")

    # ── Write files ────────────────────────────────────────────────────────
    report_txt = report_dir / "report.txt"
    with open(report_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\n{'='*72}")
    print(f"  REPORT SAVED → {report_dir}")
    print(f"    trades.csv      : {len(trades_rows)} rows")
    if equity_rows:
        print(f"    equity_curve.csv: {len(equity_rows)} rows")
    print(f"    report.txt      : {len(lines)} lines")
    print(f"{'='*72}\n")

    return str(report_dir)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # List strategies and exit
    if args.list_strategies:
        print("\nAvailable strategies:\n")
        for name, desc in AVAILABLE_STRATEGIES.items():
            print(f"  {name:32s}  {desc}")
        print()
        return

    # Parse time
    start_dt = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
    end_dt = datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc)

    print(f"\n{'='*70}")
    print(f"  Binance Sim Backtest")
    print(f"{'='*70}")
    print(f"  Strategy:   {args.strategy}")
    print(f"  Symbol:     {args.symbol}")
    print(f"  Interval:   {args.interval}")
    print(f"  Period:     {start_dt.isoformat()} → {end_dt.isoformat()}")
    print(f"  Symbols:    {args.symbols}")
    print(f"  Balance:    {args.balance} USDT")
    print(f"  OHLCV Win:  {args.window} bars")
    print(f"  Dry Run:    {args.dry_run}")
    print(f"{'='*70}")

    # ── 1. Setup data directory & database ──
    data_dir = str(ROOT / "workdir" / "binance_backtest_data")
    os.makedirs(data_dir, exist_ok=True)
    sessions_dir = os.path.join(data_dir, "sessions")
    os.makedirs(sessions_dir, exist_ok=True)

    from src.api.binance.database import OHLCVDatabase
    from src.api.binance.session_database import SessionDatabase
    from src.api.binance.simulated_client import BinanceFuturesSimulatedClient

    session_id = f"backtest_{args.strategy}_{args.symbol}"

    # OHLCV database: use interval-specific DB file to avoid mixing resolutions
    interval = args.interval
    db_suffix = "" if interval == "1m" else f"_{interval}"
    shared_db_path = os.path.join(data_dir, f"shared{db_suffix}.db")

    print(f"\n  Loading OHLCV data ({interval})...")
    shared_db = OHLCVDatabase(
        db_path=shared_db_path,
        symbols=args.symbols,
        start=start_dt,
        end=end_dt,
        interval=interval,
    )

    # Query all bars for the backtest symbol
    all_bars = shared_db.query_range(
        args.symbol,
        start_dt.strftime("%Y-%m-%d %H:%M:%S"),
        end_dt.strftime("%Y-%m-%d %H:%M:%S"),
    )
    if not all_bars:
        print(f"\n  ERROR: No OHLCV data for {args.symbol} in [{start_dt} ~ {end_dt}]")
        print(f"  Please check --start / --end or ensure data is downloaded.")
        sys.exit(1)
    print(f"  Loaded {len(all_bars)} bars for {args.symbol}")

    # ── 2. Create sim client & session DB ──
    sim_client = BinanceFuturesSimulatedClient(
        db=shared_db,
        initial_balance_usdt=args.balance,
        symbols=args.symbols,
    )

    session_db_path = os.path.join(sessions_dir, f"{session_id}.db")
    # Remove old session DB for clean backtest
    if os.path.exists(session_db_path):
        os.remove(session_db_path)
    session_db = SessionDatabase(session_db_path)

    # ── 3. Start API server (for dashboard proxy) ──
    from src.api.binance.app import create_app
    from src.api.binance.session_manager import SessionManager, TradingSession

    api_app = create_app(
        symbols=args.symbols,
        data_dir=data_dir,
        shared_db_path=shared_db_path,
        interval=interval,
    )

    # Register the backtest session directly via session manager
    sm: SessionManager = api_app.state.session_manager

    # If session already exists (from restored config), remove it first
    if sm.get_session(session_id) is not None:
        sm.remove_session(session_id)

    # Register fresh sim session then replace client/db with our instances
    try:
        sm.register_sim(
            session_id=session_id,
            initial_balance=args.balance,
            symbols=args.symbols,
        )
    except ValueError:
        pass  # already registered

    session = sm.get_session(session_id)
    # Replace with our sim client and session DB so backtest state is shared
    session.client = sim_client
    session.session_db = session_db

    api_url = f"http://localhost:{args.api_port}"

    import uvicorn

    def _run_api():
        uvicorn.run(api_app, host="0.0.0.0", port=args.api_port, log_level="warning")

    api_thread = threading.Thread(target=_run_api, daemon=True, name="api-server")
    api_thread.start()
    time.sleep(1.0)
    print(f"  API server started on {api_url}")

    # ── 4. Start Dashboard server ──
    dashboard_url = ""
    if not args.no_dashboard:
        bt_period = f"{args.start} → {args.end}"
        dashboard_app = _create_dashboard_app(
            api_url, session_id,
            strategy_name=args.strategy,
            backtest_period=bt_period,
            backtest_start=args.start,
            backtest_end=args.end,
        )

        def _run_dashboard():
            uvicorn.run(dashboard_app, host="0.0.0.0", port=args.dashboard_port, log_level="warning")

        dash_thread = threading.Thread(target=_run_dashboard, daemon=True, name="dashboard-server")
        dash_thread.start()
        time.sleep(0.5)
        dashboard_url = f"http://localhost:{args.dashboard_port}"
        print(f"  Dashboard started on {dashboard_url}")

        if not args.no_browser:
            try:
                webbrowser.open(dashboard_url)
                print(f"  Browser opened: {dashboard_url}")
            except Exception:
                pass

    # ── 5. Run backtest ──
    engine = BacktestEngine(
        api_url=api_url,
        session_id=session_id,
        strategy_name=args.strategy,
        symbol=args.symbol,
        ohlcv_window=args.window,
        initial_equity=args.balance,
        dry_run=args.dry_run,
        speed=args.speed,
    )

    loop = asyncio.new_event_loop()
    try:
        result = loop.run_until_complete(
            engine.run(shared_db, sim_client, session_db, all_bars, loop)
        )
    except KeyboardInterrupt:
        print("\n  Backtest interrupted by user.")
        result = None
    except Exception as e:
        traceback.print_exc()
        print(f"\n  Backtest failed: {e}")
        result = None
    finally:
        loop.close()

    # ── 6. Generate report ──
    if not args.no_report:
        try:
            generate_report(
                session_db_path=session_db_path,
                args=args,
                result=result,
                all_bars=all_bars,
            )
        except Exception as _rep_err:
            print(f"\n  [WARNING] Report generation failed: {_rep_err}")
            traceback.print_exc()

    # ── 7. Keep dashboard alive after backtest ──
    if dashboard_url and not args.no_dashboard:
        print(f"\n  Dashboard is still running at: {dashboard_url}")
        print(f"  Press Ctrl+C to exit.\n")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n  Shutting down...")

    return result


if __name__ == "__main__":
    main()
