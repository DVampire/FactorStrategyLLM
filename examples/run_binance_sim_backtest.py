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
    "adaptive_trend_fusion_light":"轻量趋势融合 (SMA200 + EMA20/50 + ADX过滤, 杠杆 5x)",
    "mean_reversion":             "均值回归 (ADX < 22, 震荡市, 杠杆 3-5x)",
    "funding_rate_arbitrage":     "资金费率套利 (极端费率, 杠杆 2-3x)",
    "momentum_breakout":          "动量突破 (波动率压缩后突破, 杠杆 5-8x)",
    "volatility_grid":            "波动率网格 (ADX < 25, 杠杆 2-3x)",
    "multi_timeframe_confluence": "多时间框架共振 (多 TF 方向一致, 杠杆 5-7x)",
    "liquidation_cascade":        "清算瀑布猎杀 (成交量爆发, 杠杆 5-8x)",
    "agent_futures":              "LLM Agent 元策略 (智能调度上述 7 个子策略)",
}

AVAILABLE_FACTOR_NAMES = [
    'adx', 'atr', 'atr_percentile', 'bb', 'bb_width', 'beta', 'candle_shape', 'cci', 'chop', 'cnt', 'cord',
    'corr', 'ema', 'er', 'funding_percentile', 'funding_volatility', 'hurst', 'imax', 'imin',
    'imxd', 'kc', 'kdj', 'klen', 'klow', 'kmid', 'ksft', 'kup', 'logvol', 'ma', 'macd', 'max',
    'mfi', 'min', 'obv', 'price_acceleration', 'qtld', 'qtlu', 'rank', 'roc', 'rsi', 'rsv',
    'sma', 'std', 'stoch_rsi', 'sum', 'ttm_squeeze', 'vma', 'vstd', 'vsum', 'vwap', 'wvma', 'zscore_price',
    'kama', 'hma', 'supertrend',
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
        default="adaptive_trend_fusion",
        choices=list(AVAILABLE_STRATEGIES.keys()),
        help="策略名称 (default: momentum_breakout)",
    )
    parser.add_argument(
        "--start",
        type=str,
        default="2026-03-01T00:00:00",
        help="回测开始时间 (UTC), e.g. 2026-02-10T00:00",
    )
    parser.add_argument(
        "--end",
        type=str,
        default="2026-03-04T00:00:00",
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
        default=1000.0,
        help="初始余额 USDT (default: 1000)",
    )
    parser.add_argument(
        "--fee-rate",
        type=float,
        default=0.0004,
        help="模拟环境每侧手续费率 (taker). 0.0004=0.04% (default: 0.0004)",
    )
    parser.add_argument(
        "--default-funding-rate",
        type=float,
        default=0.0001,
        help="无历史 funding 时的默认资金费率 (default: 0.0001=0.01%)",
    )
    parser.add_argument(
        "--slippage-bps-market",
        type=float,
        default=0.0,
        help="市价单滑点 (bps, default: 0)",
    )
    parser.add_argument(
        "--slippage-bps-conditional",
        type=float,
        default=0.0,
        help="条件单(TP/SL)滑点 (bps, default: 0)",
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
        default=400,
        help="策略输入的 OHLCV 窗口 (bars).  400根1m bar: 5m=80根, 15m=26根, 支持 MTF EMA(20)",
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
        "--dashboard",
        action="store_true",
        default=True,
        help="启动 Dashboard Web 服务",
    )
    parser.add_argument(
        "--browser",
        action="store_true",
        default=True,
        help="自动打开浏览器",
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
        help="跳过生成回测报告 (默认: 生成 CSV 报告)",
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
        market_db,
        sim_client,
        user_db,
        all_bars: List[dict],
        loop: asyncio.AbstractEventLoop,
    ):
        """Execute backtest: iterate bars, call strategy, place orders."""
        import requests

        self._strategy = await init_strategy(self.strategy_name)
        self._total_bars = len(all_bars)
        self._bar_records: List[dict] = []
        needs_funding_rate = self.strategy_name in _FUNDING_RATE_STRATEGIES

        logger.info(f"\n{'='*70}")
        logger.info(f"  BACKTEST START")
        logger.info(f"  Strategy:  {self.strategy_name}")
        logger.info(f"  Symbol:    {self.symbol}")
        logger.info(f"  Bars:      {self._total_bars}")
        logger.info(f"  Period:    {all_bars[0]['timestamp']} → {all_bars[-1]['timestamp']}")
        logger.info(f"  Balance:   {self.initial_equity} USDT")
        logger.info(f"  Dry Run:   {self.dry_run}")
        logger.info(f"{'='*70}\n")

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
                _fo_mkt = float(df["close"].iloc[-1]) if df is not None and not df.empty else 0.0
                logger.info(
                    f"  {label}: {side_str} "
                    f"@ {fo.get('avgPrice', 0):.2f}, "
                    f"mkt={_fo_mkt:.2f}, "
                    f"PnL={pnl:+.2f}, Fee={fee:.4f}"
                )
                # Track exit price for strategy's risk-state update (non-liquidation only)
                if fo_type != "LIQUIDATION":
                    _avg = fo.get("avgPrice", 0)
                    if _avg:
                        last_exit_price = float(_avg)
                # TP/SL trades 已由 sim_client._sync_trade 自动同步到 user_db
                try:
                    user_db.insert_trade_log({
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
                    logger.info(f" Warming up... ({len(window_bars)}/{self.ohlcv_window} bars)")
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
                    rows = sim_client.get_market_data(self.symbol, window=1)
                    if rows and rows[-1].get("funding_rate") is not None:
                        call_kwargs["funding_rate"] = float(rows[-1]["funding_rate"])
                    else:
                        call_kwargs["funding_rate"] = 0.0001
                except Exception:
                    call_kwargs["funding_rate"] = 0.0001

            try:
                result = await self._strategy(df, **call_kwargs)
            except Exception as e:
                self._errors += 1
                if self._errors <= 5:
                    logger.info(f"  [{ts}] STRATEGY ERROR: {e}")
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

            # Factor snapshot — 直接从策略返回值中取，策略本身负责构建。
            # result["factors_json"] 由 adaptive_trend_fusion (及其他支持的策略) 提供。
            factors_json: str = result.get("factors_json") or ""
            if factors_json:
                decision_record["factors_json"] = factors_json

            # factor_analysis_html: 写入 latest_state（UPSERT，始终只保留 1 条）。
            # 回测/实时统一路径，无论处理多少 bar 存储量恒为 ~16KB。
            factor_html: str = result.get("factor_analysis_html") or ""
            if factor_html:
                try:
                    user_db.upsert_factor_html(factor_html, symbol=self.symbol)
                except Exception:
                    pass

            # Backfill factors_json to any executions at this bar (e.g., TP/SL fills in process_bar)
            if factors_json:
                try:
                    user_db.trades.set_factors_json(
                        symbol=self.symbol,
                        timestamp=ts,
                        factors_json=factors_json,
                        only_if_empty=True,
                    )
                except Exception:
                    pass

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
                    # Capture entry BEFORE placing order (critical for flip-close PnL)
                    entry_before = current_entry_price

                    from src.api.binance.types import FuturesOrderWithTPSLRequest, OrderSide
                    req = FuturesOrderWithTPSLRequest(
                        symbol=order["symbol"],
                        side=OrderSide(order["side"]),
                        quantity=order["quantity"],
                        signal=signal,
                        leverage=leverage if leverage > 0 else None,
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
                    # Default to 0: if no position is found the symbol was fully closed.
                    pos_after = 0.0
                    try:
                        positions_post = sim_client.get_positions()
                        for p in positions_post:
                            if p.get("symbol", "").upper() == self.symbol:
                                pos_after = float(p.get("positionAmt", 0) or 0)
                                break
                    except Exception:
                        # fallback: BUY adds qty, SELL subtracts qty
                        if order["side"] == "BUY":
                            pos_after = current_pos + order["quantity"]
                        else:
                            pos_after = current_pos - order["quantity"]

                    notional = fill_price * order["quantity"]
                    fee = float(main_order.get("fee", 0))

                    # Backfill factors_json to the executed_trades row for this order.
                    # (sim_client syncs executed_trades first, then we patch in factors.)
                    if factors_json:
                        try:
                            oid = main_order.get("orderId")
                            if oid is not None:
                                user_db.trades.set_factors_json(
                                    order_id=int(oid),
                                    symbol=self.symbol,
                                    timestamp=ts,
                                    factors_json=factors_json,
                                    only_if_empty=False,
                                )
                        except Exception:
                            pass

                    # executed_trades 已由 sim_client._sync_trade 自动同步到 user_db
                    # 这里只需补充 trade_log（策略级日志）
                    try:
                        user_db.insert_trade_log({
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

                    # 通知策略层成交价，使 ExitController 的入场价生效
                    if hasattr(self._strategy, "_trade_state") and not order.get("reduce_only"):
                        self._strategy._trade_state.update_from_fill(fill_price, leverage)

                    _sl = order.get("stop_loss")
                    _tp = order.get("take_profit")
                    _tpsl_str = ""
                    if _sl is not None or _tp is not None:
                        _tpsl_str = (
                            f", SL={_sl if _sl is not None else 'N/A'}"
                            f"/TP={_tp if _tp is not None else 'N/A'}"
                        )
                    # 平仓时显示已实现盈亏，开仓时不显示 UPnL（刚成交 UPnL 永远是 0）
                    _is_close = bool(order.get("reduce_only"))
                    if _is_close:
                        try:
                            _new_eq = float(sim_client.get_simulated_stats().get("equity", equity))
                        except Exception:
                            _new_eq = equity
                        _rpnl = _new_eq - equity
                        _extra_str = f", PnL={_rpnl:+.2f}"
                    else:
                        _extra_str = ""
                    _mkt_price = float(df["close"].iloc[-1]) if df is not None and not df.empty else fill_price
                    logger.info(
                        f"  {signal:4s} @ {fill_price:.2f}, "
                        f"mkt={_mkt_price:.2f}, "
                        f"qty={order['quantity']}, lev={leverage}x, "
                        f"pos={current_pos:+.4f} → {pos_after:+.4f}, "
                        f"equity={equity:.2f}{_tpsl_str}{_extra_str}"
                    )

                except Exception as e:
                    self._errors += 1
                    decision_record["status"] = "ORDER_ERROR"
                    decision_record["note"] = str(e)
                    if self._errors <= 10:
                        logger.info(f"  ORDER ERROR: {e}")
            elif order and signal != "HOLD" and self.dry_run:
                decision_record["status"] = "DRY_RUN"
                if self._total_decisions % 50 == 0 or signal != "HOLD":
                    logger.info(
                        f"  DRY_RUN {signal:4s} @ {float(df['close'].iloc[-1]):.2f}, "
                        f"qty={order.get('quantity', 0)}, lev={leverage}x"
                    )
            else:
                decision_record["status"] = "HOLD"

            # 8. Record decision (策略级，sim_client 无法感知)
            try:
                user_db.insert_decision(decision_record)
            except Exception:
                pass

            # 9. equity / positions 快照由 sim_client.process_bar 自动同步到 user_db

            # 9b. Build per-bar trading_log record (OHLCV + position + equity + trade + factors)
            bar_stats: Dict[str, Any] = {}
            try:
                bar_stats = sim_client.get_simulated_stats()
            except Exception:
                pass
            bar_equity = float(bar_stats.get("equity", equity))
            bar_balance = float(bar_stats.get("balance_usdt", equity))
            bar_upnl = float(bar_stats.get("unrealized_pnl", 0))
            bar_cum_ret = (bar_equity / self.initial_equity - 1.0) * 100.0 if self.initial_equity > 0 else 0.0

            # Get position AFTER this bar's processing (may have changed due to order)
            pos_after_bar = current_pos
            entry_price_bar = 0.0
            try:
                for p in sim_client.get_positions():
                    if p.get("symbol", "").upper() == self.symbol:
                        pos_after_bar = float(p.get("positionAmt", 0) or 0)
                        entry_price_bar = float(p.get("entryPrice", 0) or 0)
                        break
            except Exception:
                pass

            bar_rec: Dict[str, Any] = {
                "timestamp": ts,
                "open": bar.get("open"),
                "high": bar.get("high"),
                "low": bar.get("low"),
                "close": bar.get("close"),
                "volume": bar.get("volume"),
                "signal": signal,
                "position": pos_after_bar,
                "entry_price": entry_price_bar if abs(pos_after_bar) > 1e-12 else "",
                "balance": round(bar_balance, 4),
                "unrealized_pnl": round(bar_upnl, 4),
                "equity": round(bar_equity, 4),
                "cumulative_return_pct": round(bar_cum_ret, 4),
            }
            if factors_json:
                try:
                    fd = json.loads(factors_json)
                    if isinstance(fd, dict):
                        bar_rec.update(fd)
                except Exception:
                    pass
            self._bar_records.append(bar_rec)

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
                if abs(upnl) > 0.01:
                    _uroi_prog = (upnl / self.initial_equity * 100) if self.initial_equity > 0 else 0.0
                    upnl_str = f", UPnL: {upnl:+.2f} ({_uroi_prog:+.2f}%)"
                else:
                    upnl_str = ""
                _cur_price = float(df["close"].iloc[-1]) if df is not None and not df.empty else 0.0
                logger.info(
                    f"  Progress: {i+1}/{self._total_bars} bars "
                    f"({(i+1)/self._total_bars*100:.1f}%), "
                    f"Price: {_cur_price:.2f}, "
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

        logger.info(f"\n{'='*70}")
        logger.info(f"  BACKTEST COMPLETE")
        logger.info(f"{'='*70}")
        logger.info(f"  Strategy:        {self.strategy_name}")
        logger.info(f"  Symbol:          {self.symbol}")
        logger.info(f"  Period:          {all_bars[0]['timestamp']} → {all_bars[-1]['timestamp']}")
        logger.info(f"  Total Bars:      {self._total_bars}")
        logger.info(f"  Total Decisions: {self._total_decisions}")
        logger.info(f"  Total Orders:    {self._total_orders}")
        logger.info(f"  Liquidations:    {liq_count}")
        logger.info(f"  Errors:          {self._errors}")
        if self._diag_reason_counts:
            top = sorted(self._diag_reason_counts.items(), key=lambda x: x[1], reverse=True)[:12]
            logger.info(f"  Top diag reasons:")
            for r, c in top:
                logger.info(f"    - {r}: {c}")
        logger.info(f"  ────────────────────────────────────")
        logger.info(f"  Initial Balance: {self.initial_equity:.2f} USDT")
        logger.info(f"  Final Wallet:    {final_wallet:.2f} USDT")
        logger.info(f"  Unrealized PnL:  {unrealized:+.2f} USDT")
        logger.info(f"  Final Equity:    {final_equity:.2f} USDT")
        logger.info(f"  Total PnL:       {total_pnl:+.2f} USDT ({total_pnl_pct:+.2f}%)")
        logger.info(f"  Realized PnL:    {realized_pnl:+.2f} USDT")
        logger.info(f"  Total Fee:       {total_fee:.4f} USDT")
        logger.info(f"{'='*70}\n")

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
            "bar_records": self._bar_records,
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
      - trading_log.csv   — per-minute OHLCV + position + equity + cumulative return + factors
      - trades.csv        — executed_trades from DB (open/close events)
      - report.md         — detailed Markdown report (with charts)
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

    trades_rows   = _rows("SELECT * FROM executed_trades    ORDER BY timestamp ASC")
    conn.close()

    import json as _json

    def _get_factor(fd: dict, name: str):
        """Look up a factor value from a factors_json dict.

        Keys in factors_json carry a period suffix (e.g. ``rsi_14``, ``er_60``).
        This helper tries the exact key first, then falls back to the first key
        that begins with ``name + '_'``.
        """
        if name in fd:
            return fd[name]
        for k, v in fd.items():
            if k.startswith(name + "_"):
                return v
        return None

    # ── 1. Save trades.csv ─────────────────────────────────────────────────
    trades_csv = report_dir / "trades.csv"
    if trades_rows:
        with open(trades_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(trades_rows[0].keys()))
            w.writeheader()
            w.writerows(trades_rows)

    # ── 2. Save trading_log.csv (the single comprehensive per-bar CSV) ─────
    bar_records: List[dict] = (result or {}).get("bar_records") or []
    trading_log_csv = report_dir / "trading_log.csv"
    if bar_records:
        all_keys: list = list(bar_records[0].keys())
        seen = set(all_keys)
        for rec in bar_records:
            for k in rec:
                if k not in seen:
                    all_keys.append(k)
                    seen.add(k)
        with open(trading_log_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(bar_records)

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
    if bar_records:
        daily_eq: dict = {}
        for r in bar_records:
            day = str(r.get("timestamp", ""))[:10]
            eq_val = r.get("equity")
            if eq_val is not None:
                daily_eq[day] = float(eq_val)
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
    if bar_records:
        peak_eq = float(bar_records[0].get("equity", initial_equity))
        peak_ts = str(bar_records[0].get("timestamp", ""))
        for r in bar_records:
            eq = float(r.get("equity", 0))
            ts_str = str(r.get("timestamp", ""))
            if eq > peak_eq:
                peak_eq = eq
                peak_ts = ts_str
            else:
                dd = (peak_eq - eq) / peak_eq if peak_eq > 0 else 0.0
                if dd > max_dd:
                    max_dd = dd
                    max_dd_start = peak_ts
                    max_dd_end   = ts_str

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
                "side": "LONG" if pa > 0 else "SHORT",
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

    # ── 4. Charts + report.md ───────────────────────────────────────────────
    md_lines: List[str] = []
    def MD(s: str = ""):  # noqa: N802
        md_lines.append(s)

    # Charts (best-effort)
    price_png = report_dir / "price_trades.png"
    equity_png = report_dir / "equity_curve.png"
    charts_ok = {"price": False, "equity": False}

    try:
        import pandas as pd  # type: ignore
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt        # type: ignore
        import matplotlib.patches as mpatches  # type: ignore
        import matplotlib.gridspec as gridspec # type: ignore

        # ── colour palette (dark trading terminal) ────────────────────
        C = dict(
            bg      = "#0d1117",
            panel   = "#161b22",
            grid    = "#21262d",
            border  = "#30363d",
            text    = "#e6edf3",
            subtext = "#8b949e",
            price   = "#c9d1d9",
            long_mk = "#3fb950",
            short_mk= "#f85149",
            close_mk= "#d29922",
            fill_l  = "#238636",
            fill_s  = "#da3633",
            eq_line = "#58a6ff",
            eq_pos  = "#1f6feb",
            eq_neg  = "#da3633",
            pnl_pos = "#3fb950",
            pnl_neg = "#f85149",
            init_ln = "#6e7681",
        )

        def _style_ax(ax):
            ax.set_facecolor(C["panel"])
            ax.tick_params(colors=C["subtext"], labelsize=8, length=3)
            ax.xaxis.label.set_color(C["subtext"])
            ax.yaxis.label.set_color(C["subtext"])
            for spine in ax.spines.values():
                spine.set_edgecolor(C["border"])
                spine.set_linewidth(0.6)
            ax.grid(True, color=C["grid"], linewidth=0.5, linestyle="-", alpha=1.0)
            ax.set_axisbelow(True)

        # ── shared data frame ─────────────────────────────────────────
        log_df = pd.DataFrame(bar_records) if bar_records else pd.DataFrame()
        if not log_df.empty and "timestamp" in log_df.columns:
            log_df["timestamp"] = pd.to_datetime(log_df["timestamp"], errors="coerce")
            log_df = log_df.dropna(subset=["timestamp"]).sort_values("timestamp")
            log_df["close"] = pd.to_numeric(log_df["close"], errors="coerce")

        # ── helper: shade holding periods ────────────────────────────
        def _shade_position(ax, df):
            if "position" not in df.columns:
                return
            pos = df["position"].astype(float).fillna(0)
            ts  = df["timestamp"].values
            seg_start = seg_side = None
            for i, (t, p) in enumerate(zip(ts, pos)):
                side = 1 if p > 0 else (-1 if p < 0 else 0)
                if side != seg_side:
                    if seg_side and seg_start is not None:
                        clr = C["fill_l"] if seg_side == 1 else C["fill_s"]
                        ax.axvspan(seg_start, ts[i - 1], color=clr, alpha=0.08, linewidth=0)
                    seg_start, seg_side = t, side
            if seg_side and seg_start is not None:
                clr = C["fill_l"] if seg_side == 1 else C["fill_s"]
                ax.axvspan(seg_start, ts[-1], color=clr, alpha=0.08, linewidth=0)

        # ── CHART 1: price_trades.png ─────────────────────────────────
        # Two-panel layout: price (tall) + equity (short), shared x-axis.
        if not log_df.empty:
            has_eq = "equity" in log_df.columns
            fig = plt.figure(figsize=(16, 9), facecolor=C["bg"])
            gs  = gridspec.GridSpec(
                2 if has_eq else 1, 1, figure=fig,
                hspace=0.04,
                height_ratios=[3, 1] if has_eq else [1],
            )
            ax_p = fig.add_subplot(gs[0])
            _style_ax(ax_p)

            # price line — subtle gradient via linewidth variation is skipped
            # for simplicity; single crisp line instead
            ax_p.plot(
                log_df["timestamp"], log_df["close"],
                linewidth=1.0, color=C["price"], alpha=0.95, zorder=2,
            )

            # position shading
            _shade_position(ax_p, log_df)

            # entry / exit markers + price labels
            MARKER_CFG = {
                "LONG":  ("^", C["long_mk"],  120),
                "SHORT": ("v", C["short_mk"], 120),
                "CLOSE": ("o", C["close_mk"],  60),
            }
            for sig, (mk, clr, sz) in MARKER_CFG.items():
                sub = log_df[log_df["signal"] == sig]
                if sub.empty:
                    continue
                ax_p.scatter(
                    sub["timestamp"], sub["close"],
                    marker=mk, color=clr, s=sz, zorder=5,
                    edgecolors="white", linewidths=0.5, alpha=1.0,
                )
                for _, row in sub.iterrows():
                    above = sig != "SHORT"
                    ax_p.annotate(
                        f"{row['close']:,.0f}",
                        xy=(row["timestamp"], row["close"]),
                        xytext=(0, 7 if above else -7),
                        textcoords="offset points",
                        fontsize=7.5, color=clr, fontweight="bold",
                        ha="center", va="bottom" if above else "top",
                        zorder=6,
                    )

            # title + labels
            date_range = (
                f"{log_df['timestamp'].iloc[0].strftime('%Y-%m-%d')} "
                f"→ {log_df['timestamp'].iloc[-1].strftime('%Y-%m-%d')}"
            )
            ax_p.set_title(
                f"{args.strategy}   {args.symbol}   {date_range}",
                color=C["text"], fontsize=11, fontweight="bold",
                loc="left", pad=10,
            )
            ax_p.set_ylabel("Price (USDT)", color=C["subtext"], fontsize=9)
            ax_p.yaxis.set_label_coords(-0.04, 0.5)
            ax_p.xaxis.set_visible(False)

            # compact legend (top-right)
            legend_items = [
                mpatches.Patch(color=C["price"],   label="Price"),
                plt.Line2D([], [], marker="^", color=C["long_mk"],
                           markerfacecolor=C["long_mk"],  markersize=7,
                           linestyle="None", label="LONG"),
                plt.Line2D([], [], marker="v", color=C["short_mk"],
                           markerfacecolor=C["short_mk"], markersize=7,
                           linestyle="None", label="SHORT"),
                plt.Line2D([], [], marker="o", color=C["close_mk"],
                           markerfacecolor=C["close_mk"], markersize=5,
                           linestyle="None", label="CLOSE"),
                mpatches.Patch(color=C["fill_l"], alpha=0.4, label="Long held"),
                mpatches.Patch(color=C["fill_s"], alpha=0.4, label="Short held"),
            ]
            ax_p.legend(
                handles=legend_items, loc="upper right",
                fontsize=7.5, framealpha=0.5,
                facecolor=C["panel"], edgecolor=C["border"],
                labelcolor=C["text"], ncol=3,
                handlelength=1.2, handletextpad=0.5, columnspacing=1.0,
            )

            # equity sub-panel
            if has_eq:
                ax_e = fig.add_subplot(gs[1], sharex=ax_p)
                _style_ax(ax_e)
                eq = log_df["equity"].astype(float)
                base = float(initial_equity)
                ax_e.plot(log_df["timestamp"], eq,
                          color=C["eq_line"], linewidth=1.0, zorder=3)
                ax_e.fill_between(
                    log_df["timestamp"], eq, base,
                    where=(eq >= base), color=C["eq_pos"], alpha=0.25,
                )
                ax_e.fill_between(
                    log_df["timestamp"], eq, base,
                    where=(eq < base),  color=C["eq_neg"], alpha=0.25,
                )
                ax_e.axhline(base, color=C["init_ln"],
                             linewidth=0.7, linestyle="--", alpha=0.8)
                ax_e.set_ylabel("Equity", color=C["subtext"], fontsize=8)
                ax_e.yaxis.set_label_coords(-0.04, 0.5)
                ax_e.tick_params(axis="x", labelsize=8, colors=C["subtext"])
                ax_e.tick_params(axis="y", labelsize=7)
                # final PnL annotation
                final_eq = float(eq.iloc[-1])
                pnl_pct  = (final_eq / base - 1) * 100 if base else 0
                pnl_clr  = C["pnl_pos"] if pnl_pct >= 0 else C["pnl_neg"]
                ax_e.annotate(
                    f"{pnl_pct:+.2f}%  ({final_eq:,.2f})",
                    xy=(log_df["timestamp"].iloc[-1], final_eq),
                    xytext=(-6, 6 if pnl_pct >= 0 else -6),
                    textcoords="offset points",
                    fontsize=8, color=pnl_clr, fontweight="bold", ha="right",
                    va="bottom" if pnl_pct >= 0 else "top",
                )
                fig.autofmt_xdate(rotation=0, ha="center")

            fig.patch.set_facecolor(C["bg"])
            fig.savefig(price_png, dpi=180, bbox_inches="tight",
                        facecolor=C["bg"], edgecolor="none")
            plt.close(fig)
            charts_ok["price"] = True

        # ── CHART 2: equity_curve.png ─────────────────────────────────
        # Equity line (top) + per-trade PnL bars (bottom, if trades exist).
        if not log_df.empty and "equity" in log_df.columns:
            eq = log_df["equity"].astype(float)
            cum_ret = log_df.get("cumulative_return_pct")
            if cum_ret is None:
                cum_ret = (eq / float(initial_equity) - 1.0) * 100.0 \
                          if initial_equity > 0 else eq * 0.0
            cum_ret = pd.to_numeric(cum_ret, errors="coerce")

            closed_trades = [t for t in trades_rows
                             if float(t.get("realized_pnl", 0) or 0) != 0]
            trade_pnl = [float(t.get("realized_pnl", 0) or 0)
                         for t in closed_trades]
            has_trades = len(trade_pnl) > 0

            fig2 = plt.figure(
                figsize=(16, 7 if has_trades else 5),
                facecolor=C["bg"],
            )
            gs2 = gridspec.GridSpec(
                2 if has_trades else 1, 1,
                figure=fig2, hspace=0.08,
                height_ratios=[3, 1] if has_trades else [1],
            )
            ax_eq = fig2.add_subplot(gs2[0])
            _style_ax(ax_eq)

            base = float(initial_equity)
            ax_eq.plot(log_df["timestamp"], eq,
                       color=C["eq_line"], linewidth=1.2, zorder=3, label="Equity")
            ax_eq.fill_between(
                log_df["timestamp"], eq, base,
                where=(eq >= base), color=C["eq_pos"], alpha=0.20,
            )
            ax_eq.fill_between(
                log_df["timestamp"], eq, base,
                where=(eq < base),  color=C["eq_neg"], alpha=0.25,
            )
            ax_eq.axhline(base, color=C["init_ln"],
                          linewidth=0.8, linestyle="--", alpha=0.8,
                          label=f"Initial ({base:,.0f})")

            # cumulative return on right axis
            ax_r = ax_eq.twinx()
            ax_r.plot(log_df["timestamp"], cum_ret,
                      color="#7c3aed", linewidth=0.8, alpha=0.6,
                      linestyle="-", label="Return %")
            ax_r.axhline(0, color=C["grid"], linewidth=0.4)
            ax_r.set_ylabel("Return (%)", color=C["subtext"], fontsize=8)
            ax_r.tick_params(colors=C["subtext"], labelsize=7)
            for s in ax_r.spines.values():
                s.set_edgecolor(C["border"])
            ax_r.set_facecolor(C["panel"])

            ax_eq.set_title(
                f"{args.strategy}   {args.symbol}   Equity Curve",
                color=C["text"], fontsize=11, fontweight="bold",
                loc="left", pad=10,
            )
            ax_eq.set_ylabel("Equity (USDT)", color=C["subtext"], fontsize=9)
            ax_eq.xaxis.set_visible(False)
            h1, l1 = ax_eq.get_legend_handles_labels()
            h2, l2 = ax_r.get_legend_handles_labels()
            ax_eq.legend(
                h1 + h2, l1 + l2, loc="upper left",
                fontsize=7.5, framealpha=0.4,
                facecolor=C["panel"], edgecolor=C["border"],
                labelcolor=C["text"],
            )

            if has_trades:
                ax_bar = fig2.add_subplot(gs2[1])
                _style_ax(ax_bar)
                bar_clrs = [C["pnl_pos"] if p >= 0 else C["pnl_neg"]
                            for p in trade_pnl]
                xs = range(len(trade_pnl))
                ax_bar.bar(xs, trade_pnl, color=bar_clrs, alpha=0.9, width=0.6)
                ax_bar.axhline(0, color=C["init_ln"], linewidth=0.6)
                ax_bar.set_ylabel("Trade PnL", color=C["subtext"], fontsize=8)
                ax_bar.set_xlabel(
                    f"Trades (n={len(trade_pnl)})", color=C["subtext"], fontsize=8,
                )
                ax_bar.set_xticks(list(xs))
                ax_bar.set_xticklabels(
                    [str(i + 1) for i in xs], fontsize=7, color=C["subtext"],
                )
                for i, pv in enumerate(trade_pnl):
                    ax_bar.text(
                        i, pv + (0.04 if pv >= 0 else -0.04),
                        f"{pv:+.2f}",
                        ha="center", va="bottom" if pv >= 0 else "top",
                        fontsize=6.5,
                        color=C["pnl_pos"] if pv >= 0 else C["pnl_neg"],
                        fontweight="bold",
                    )

            fig2.patch.set_facecolor(C["bg"])
            fig2.autofmt_xdate(rotation=0, ha="center")
            fig2.savefig(equity_png, dpi=180, bbox_inches="tight",
                         facecolor=C["bg"], edgecolor="none")
            plt.close(fig2)
            charts_ok["equity"] = True
    except Exception:
        import traceback; traceback.print_exc()

    def _md_table(headers: List[str], rows: List[List[str]]) -> List[str]:
        if not headers:
            return []
        out = []
        out.append("| " + " | ".join(headers) + " |")
        out.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for r in rows:
            out.append("| " + " | ".join(r) + " |")
        return out

    MD("## Backtest Report")
    MD()
    MD(f"- **Generated (UTC)**: `{datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')}`")
    MD(f"- **Strategy**: `{args.strategy}`")
    MD(f"- **Symbol**: `{args.symbol}`")
    MD(f"- **Interval**: `{args.interval}`")
    MD(f"- **Period**: `{args.start}` → `{args.end}`")
    MD()

    MD("## Summary")
    summary_rows = [
        ["Initial equity (USDT)", f"{initial_equity:.4f}"],
        ["Final equity (USDT)", f"{final_equity:.4f}"],
        ["Total return (%)", f"{total_return_pct:+.4f}"],
        ["Annualized return (%)", f"{annualized_return:+.4f}"],
        ["Realized PnL (USDT)", f"{total_pnl:+.4f}"],
        ["Fees paid (USDT)", f"{total_fee:.4f}"],
        ["Net PnL after fee (USDT)", f"{(total_pnl - total_fee):+.4f}"],
        ["Sharpe (ann.)", f"{sharpe:.4f}"],
        ["Max drawdown (%)", f"{max_dd * 100:.4f}"],
        ["Profit factor", f"{profit_factor:.4f}"],
        ["Trades (PnL-tracked)", f"{n_pnl}"],
        ["Win rate (%)", f"{win_rate:.2f}"],
    ]
    md_lines.extend(_md_table(["Metric", "Value"], summary_rows))
    MD()

    if charts_ok["price"] or charts_ok["equity"]:
        MD("## Charts")
        if charts_ok["price"]:
            MD(f"### Price with LONG/SHORT/CLOSE")
            MD(f"![]({price_png.name})")
            MD()
        if charts_ok["equity"]:
            MD(f"### Equity & cumulative return")
            MD(f"![]({equity_png.name})")
            MD()
    else:
        MD("## Charts")
        MD("- (Charts generation skipped — missing optional plotting dependencies.)")
        MD()

    MD("## Trades")
    trades_stat_rows = [
        ["Total executions", str(len(trades_rows))],
        ["Open trades", str(len(open_trades))],
        ["Close trades", str(len(close_trades))],
        ["Long opens", str(long_opens)],
        ["Short opens", str(short_opens)],
        ["Avg leverage", f"{avg_leverage:.2f}x"],
        ["Avg notional", f"{avg_notional:.2f}"],
        ["Max notional", f"{max_notional:.2f}"],
        ["Max consecutive wins", str(max_cw)],
        ["Max consecutive losses", str(max_cl)],
    ]
    md_lines.extend(_md_table(["Item", "Value"], trades_stat_rows))
    MD()

    if daily_pnl:
        MD("## Daily PnL")
        drows = []
        for day in sorted(daily_pnl):
            p = daily_pnl[day]
            drows.append([day, f"{p:+.4f}", "PROFIT" if p > 0 else ("LOSS" if p < 0 else "FLAT")])
        md_lines.extend(_md_table(["Date", "PnL (USDT)", "Direction"], drows))
        MD()

    if trade_pairs:
        MD("## Trade pairs (entry → exit)")
        rows = []
        for i, p in enumerate(trade_pairs, 1):
            rows.append([
                str(i),
                p["entry_ts"],
                p["exit_ts"],
                p["side"],
                f"{p['entry_price']:.2f}",
                f"{p['exit_price']:.2f}",
                f"{p['hold_mins']:.0f}",
                f"{p['pnl']:+.4f}",
                str(p.get("exit_type", "")),
            ])
        md_lines.extend(_md_table(
            ["#", "Entry", "Exit", "Dir", "EntryPx", "ExitPx", "Hold(min)", "PnL", "ExitType"],
            rows,
        ))
        MD()

    if trades_rows:
        MD("## Full execution log")
        rows = []
        for i, t in enumerate(sorted(trades_rows, key=lambda x: x["timestamp"]), 1):
            rpnl = t.get("realized_pnl")
            fj = t.get("factors_json") or ""
            try:
                fd = _json.loads(fj) if fj else {}
                if not isinstance(fd, dict):
                    fd = {}
            except Exception:
                fd = {}
            def _fmt(x, nd=4):
                try:
                    if x is None:
                        return ""
                    return f"{float(x):.{nd}f}"
                except Exception:
                    return ""
            rows.append([
                str(i),
                t["timestamp"],
                str(t.get("side", "")),
                str(t.get("signal", "")),
                f"{float(t.get('price', 0) or 0):.2f}",
                f"{float(t.get('quantity', 0) or 0):.5f}",
                str(int(t.get("leverage", 1) or 1)),
                (f"{float(rpnl):+.4f}" if rpnl is not None else ""),
                f"{float(t.get('fee', 0) or 0):.4f}",
                _fmt(_get_factor(fd, "rsi"), 2),
                _fmt(_get_factor(fd, "adx"), 2),
                _fmt(_get_factor(fd, "er"), 3),
                _fmt(_get_factor(fd, "chop"), 2),
                _fmt(_get_factor(fd, "mfi"), 2),
                _fmt(_get_factor(fd, "roc"), 4),
                _fmt(_get_factor(fd, "hurst"), 3),
                (t.get("note") or "")[:40],
            ])
        md_lines.extend(_md_table(
            ["#", "Timestamp", "Side", "Signal", "Price", "Qty", "Lev", "PnL", "Fee",
             "RSI", "ADX", "ER", "CHOP", "MFI", "ROC", "HURST",
             "Note"],
            rows,
        ))
        MD()

    report_md = report_dir / "report.md"
    with open(report_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    logger.info(f"\n{'='*72}")
    logger.info(f"  REPORT SAVED → {report_dir}")
    if bar_records:
        logger.info(f"    trading_log.csv  : {len(bar_records)} rows (per-minute OHLCV + position + equity + factors)")
    logger.info(f"    trades.csv       : {len(trades_rows)} rows")
    if price_png.exists():
        logger.info(f"    price_trades.png : 1 file")
    if equity_png.exists():
        logger.info(f"    equity_curve.png : 1 file")
    logger.info(f"    report.md        : {len(md_lines)} lines")
    logger.info(f"{'='*72}\n")

    return str(report_dir)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # List strategies and exit
    if args.list_strategies:
        logger.info("\nAvailable strategies:\n")
        for name, desc in AVAILABLE_STRATEGIES.items():
            logger.info(f"  {name:32s}  {desc}")
        logger.info()
        return

    # Parse time
    start_dt = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
    end_dt = datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc)

    logger.info(f"\n{'='*70}")
    logger.info(f"  Binance Sim Backtest")
    logger.info(f"{'='*70}")
    logger.info(f"  Strategy:   {args.strategy}")
    logger.info(f"  Symbol:     {args.symbol}")
    logger.info(f"  Interval:   {args.interval}")
    logger.info(f"  Period:     {start_dt.isoformat()} → {end_dt.isoformat()}")
    logger.info(f"  Symbols:    {args.symbols}")
    logger.info(f"  Balance:    {args.balance} USDT")
    logger.info(f"  Fee rate:   {args.fee_rate} (per-side)")
    logger.info(f"  Slippage:   market={args.slippage_bps_market} bps, conditional={args.slippage_bps_conditional} bps")
    logger.info(f"  OHLCV Win:  {args.window} bars")
    logger.info(f"  Dry Run:    {args.dry_run}")
    logger.info(f"{'='*70}")

    # ── 1. Setup data directory & database ──
    data_dir = str(ROOT / "workdir" / "binance_backtest_data")
    os.makedirs(data_dir, exist_ok=True)
    sessions_dir = os.path.join(data_dir, "sessions")
    os.makedirs(sessions_dir, exist_ok=True)

    from src.api.binance.market.manager import MarketDatabaseManager
    from src.api.binance.user.manager import UserDatabaseManager
    from src.api.binance.simulated_client import BinanceFuturesSimulatedClient

    session_id = f"backtest_{args.strategy}_{args.symbol}"

    # OHLCV database: use interval-specific DB file to avoid mixing resolutions
    interval = args.interval
    db_suffix = "" if interval == "1m" else f"_{interval}"
    shared_db_path = os.path.join(data_dir, f"shared{db_suffix}.db")

    logger.info(f"\n  Loading market data ({interval})...")
    market_db = MarketDatabaseManager(
        db_path=shared_db_path,
        symbols=args.symbols,
        start=start_dt,
        end=end_dt,
        interval=interval,
    )

    # Query all bars for the backtest symbol
    all_bars = market_db.query_range(
        args.symbol,
        start_dt.strftime("%Y-%m-%d %H:%M:%S"),
        end_dt.strftime("%Y-%m-%d %H:%M:%S"),
    )
    if not all_bars:
        logger.info(f"\n  ERROR: No OHLCV data for {args.symbol} in [{start_dt} ~ {end_dt}]")
        logger.info(f"  Please check --start / --end or ensure data is downloaded.")
        sys.exit(1)
    logger.info(f"  Loaded {len(all_bars)} bars for {args.symbol}")

    # ── 2. Create sim client & user DB ──
    user_db_path = os.path.join(sessions_dir, f"{session_id}.db")
    if os.path.exists(user_db_path):
        os.remove(user_db_path)
    user_db = UserDatabaseManager(user_db_path)

    sim_client = BinanceFuturesSimulatedClient(
        market_db=market_db,
        initial_balance_usdt=args.balance,
        symbols=args.symbols,
        fee_rate=float(args.fee_rate),
        default_funding_rate=float(args.default_funding_rate),
        slippage_bps_market=float(args.slippage_bps_market),
        slippage_bps_conditional=float(args.slippage_bps_conditional),
        user_db=user_db,
    )

    # ── 3. Start API server (for dashboard proxy) ──
    from src.api.binance.app import create_app
    from src.api.binance.session import SessionManager, TradingSession

    api_app = create_app(
        symbols=args.symbols,
        data_dir=data_dir,
        shared_db_path=shared_db_path,
        interval=interval,
        enable_ws=False,
    )

    sm: SessionManager = api_app.state.session_manager

    if sm.get_session(session_id) is not None:
        sm.remove_session(session_id)

    try:
        sm.register_sim(
            session_id=session_id,
            initial_balance=args.balance,
            symbols=args.symbols,
            fee_rate=float(args.fee_rate),
            default_funding_rate=float(args.default_funding_rate),
            slippage_bps_market=float(args.slippage_bps_market),
            slippage_bps_conditional=float(args.slippage_bps_conditional),
        )
    except ValueError:
        pass

    session = sm.get_session(session_id)
    session.client = sim_client
    session.user_db = user_db

    api_url = f"http://localhost:{args.api_port}"

    import uvicorn

    def _run_api():
        uvicorn.run(api_app, host="0.0.0.0", port=args.api_port, log_level="warning")

    api_thread = threading.Thread(target=_run_api, daemon=True, name="api-server")
    api_thread.start()
    time.sleep(1.0)
    logger.info(f"  API server started on {api_url}")

    # ── 4. Start Dashboard server ──
    dashboard_url = ""
    if args.dashboard:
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
        logger.info(f"  Dashboard started on {dashboard_url}")

        if args.browser:
            try:
                webbrowser.open(dashboard_url)
                logger.info(f"  Browser opened: {dashboard_url}")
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
            engine.run(market_db, sim_client, user_db, all_bars, loop)
        )
    except KeyboardInterrupt:
        logger.info("\n  Backtest interrupted by user.")
        result = None
    except Exception as e:
        traceback.print_exc()
        logger.info(f"\n  Backtest failed: {e}")
        result = None
    finally:
        loop.close()

    # ── 6. Generate report ──
    if not args.no_report:
        try:
            generate_report(
                session_db_path=user_db_path,
                args=args,
                result=result,
                all_bars=all_bars,
            )
        except Exception as _rep_err:
            logger.info(f"\n  [WARNING] Report generation failed: {_rep_err}")
            traceback.print_exc()

    # ── 7. Keep dashboard alive after backtest ──
    if dashboard_url and args.dashboard:
        logger.info(f"\n  Dashboard is still running at: {dashboard_url}")
        logger.info(f"  Press Ctrl+C to exit.\n")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("\n  Shutting down...")

    return result


if __name__ == "__main__":
    main()
