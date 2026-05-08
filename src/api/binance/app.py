"""
Binance API - FastAPI application (multi-session)

REST endpoints for OHLCV, account, orders, trades, decisions, dashboard.
Supports multiple concurrent sessions with isolated trading state.
"""

import os
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import json
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from dotenv import load_dotenv
load_dotenv(verbose=True)

from fastapi import FastAPI, HTTPException, Query, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from src.api.binance.market.manager import MarketDatabaseManager
from src.api.binance.session import SessionManager, TradingSession
from src.api.binance.types import (
    OHLCVRecord,
    OHLCVResponse,
    FuturesOrderWithTPSLRequest,
    OrderSide,
    TPSLMode,
    TradeRecord,
    TradeStatsResponse,
    SessionRegisterRequest,
)
from src.logger import logger


# ===========================================================================
# FastAPI application factory
# ===========================================================================

def create_app(
    symbols: List[str],
    data_dir: str = "data",
    poll_interval: int = 60,
    shared_db_path: Optional[str] = None,
    interval: str = "1m",
    ohlcv_market: str = "futures",
    enable_ws: bool = True,
) -> FastAPI:
    """Build and return the FastAPI application instance.

    Args:
        symbols: 交易对列表
        data_dir: 数据目录 (shared.db 及 sessions/ 子目录)
        poll_interval: OHLCV REST 轮询间隔（秒，WebSocket 模式下为健康检查间隔）
        shared_db_path: 可选，覆盖 shared DB 路径。未指定时根据 interval 自动
                        选择 shared.db（1m）/ shared_15m.db / shared_1h.db 等。
        interval: K 线周期，e.g. "1m"（默认）, "15m", "1h"。
        enable_ws: 是否启动实时采集（live 模式）。回测模式下应设为 False。
    """
    os.makedirs(data_dir, exist_ok=True)
    sessions_dir = os.path.join(data_dir, "sessions")
    os.makedirs(sessions_dir, exist_ok=True)

    app = FastAPI(
        title="Binance OHLCV & Futures API",
        description=(
            "Real-time OHLCV data collection with account status "
            "and perpetual futures order management. Multi-session support."
        ),
        version="2.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Derive DB path from interval when not explicitly provided
    if shared_db_path:
        _shared_db_path = shared_db_path
    else:
        db_suffix = "" if interval == "1m" else f"_{interval}"
        _shared_db_path = os.path.join(data_dir, f"shared{db_suffix}.db")

    shared_db = MarketDatabaseManager(
        db_path=_shared_db_path,
        symbols=symbols,
        interval=interval,
        ohlcv_market=ohlcv_market,
        live=enable_ws,
    )
    session_manager = SessionManager(shared_db, sessions_dir, symbols=symbols)

    # Store on app.state for access in dependencies
    app.state.shared_db = shared_db
    app.state.session_manager = session_manager
    app.state.symbols = symbols

    # ------------------------------------------------------------------
    # Auth dependency
    # ------------------------------------------------------------------

    def get_session(request: Request) -> TradingSession:
        """Extract trading session from X-Session-Id header."""
        session_id = request.headers.get("X-Session-Id", "").strip()
        if not session_id:
            raise HTTPException(
                status_code=401,
                detail="Missing X-Session-Id header. Register first via POST /api/sessions/register.",
            )
        session = session_manager.get_session(session_id)
        if session is None:
            raise HTTPException(
                status_code=401,
                detail=f"Unknown session '{session_id}'. Register first via POST /api/sessions/register.",
            )
        return session

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _sync_sim_bar(session: TradingSession, symbol: str):
        """sim 模式下从 db 同步最新 bar 到 client 的 current_bar。"""
        if session.mode != "sim":
            return
        if not hasattr(session.client, "set_current_bar"):
            return
        bars = shared_db.query_latest(symbol.upper(), window=5)
        if bars:
            session.client.set_current_bar(symbol, bars[-1])

    def _backfill_recent_trades(session: TradingSession, syms: List[str]):
        """session 注册时用 REST 回填最近 200 条成交，补齐 WS 连接前的历史。

        Binance GET /fapi/v1/userTrades 返回指定 symbol 的历史成交。
        只写入 executed_trades 里还不存在的 order_id，避免重复。
        """
        fc = session.client
        sdb = session.user_db
        if not hasattr(fc, "client") or fc.client is None:
            return
        for sym in (syms or []):
            try:
                trades = fc.client.get_account_trades(symbol=sym.upper(), limit=200)
                for t in trades:
                    order_id = int(t.get("orderId", 0))
                    if not order_id:
                        continue
                    # skip if already recorded
                    with sdb._connect() as conn:
                        exists = conn.execute(
                            "SELECT 1 FROM executed_trades WHERE order_id=? AND symbol=?",
                            (order_id, sym.upper()),
                        ).fetchone()
                    if exists:
                        continue
                    fill_price = float(t.get("price", 0))
                    qty = float(t.get("qty", 0))
                    ts_ms = int(t.get("time", 0))
                    ts = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                    record = {
                        "timestamp": ts,
                        "symbol": sym.upper(),
                        "side": t.get("side", ""),
                        "order_type": "MARKET",
                        "quantity": qty,
                        "price": fill_price,
                        "leverage": 1,
                        "fee": float(t.get("commission", 0)),
                        "realized_pnl": float(t.get("realizedPnl", 0)),
                        "order_id": order_id,
                        "status": "FILLED",
                        "note": "backfill",
                    }
                    sdb.insert_trade(record)
                logger.info("[App] Backfilled trades for %s session=%s", sym, session.session_id)
            except Exception as e:
                logger.warning("[App] Backfill trades %s failed: %s", sym, e)

    def _get_mark_price(client, symbol: str) -> float:
        """获取 mark_price，兼容 online 和 sim。"""
        if hasattr(client, "client") and client.client is not None:
            try:
                return float(
                    client.client.mark_price(symbol=symbol.upper()).get("markPrice", 0)
                )
            except Exception:
                pass
        try:
            rows = client.get_market_data(symbol, window=1)
            if rows:
                return float(rows[-1].get("close", 0))
        except Exception:
            pass
        return 0.0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @app.on_event("startup")
    async def _startup():
        if enable_ws:
            logger.info("[App] MarketDatabaseManager live mode (symbols=%s)", symbols)
        else:
            logger.info("[App] MarketDatabaseManager offline mode (sim/backtest)")

    @app.on_event("shutdown")
    async def _shutdown():
        shared_db.stop_collecting()
        for info in session_manager.list_sessions():
            sess = session_manager.get_session(info["session_id"])
            if sess is None:
                continue
            if sess.mode == "online" and hasattr(sess.client, "stop_websocket"):
                try:
                    sess.client.stop_websocket()
                except Exception:
                    pass
            try:
                sess.user_db.stop_collecting()
            except Exception:
                pass
        logger.info("[App] All background services stopped")

    # =======================================================================
    # Session management endpoints (no auth required)
    # =======================================================================

    @app.post("/api/sessions/register", tags=["Session"])
    async def register_session(req: SessionRegisterRequest):
        """Register a new trading session."""
        try:
            if req.mode == "online":
                if not req.api_key or not req.api_secret:
                    raise HTTPException(
                        status_code=400,
                        detail="api_key and api_secret are required for online mode.",
                    )
                session = session_manager.register_online(
                    session_id=req.session_id,
                    api_key=req.api_key,
                    api_secret=req.api_secret,
                    symbols=req.symbols,
                )
                # Start WebSocket for online session
                if hasattr(session.client, "start_websocket"):
                    try:
                        session.client.start_websocket(session.symbols or symbols)
                    except Exception as e:
                        logger.warning(f"[App] WebSocket start failed for {req.session_id}: {e}")

                # Backfill recent trades via REST (catches orders placed before WS connected)
                try:
                    _backfill_recent_trades(session, req.symbols or symbols)
                except Exception as e:
                    logger.warning(f"[App] Trade backfill failed for {req.session_id}: {e}")
            else:
                session = session_manager.register_sim(
                    session_id=req.session_id,
                    initial_balance=req.initial_balance,
                    symbols=req.symbols,
                )
            return {
                "status": "ok",
                "session_id": session.session_id,
                "mode": session.mode,
                "symbols": session.symbols,
            }
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/sessions", tags=["Session"])
    async def list_sessions():
        """List all registered sessions."""
        return {"sessions": session_manager.list_sessions()}

    @app.delete("/api/sessions/{session_id}", tags=["Session"])
    async def remove_session(session_id: str):
        """Unregister a session (trading state preserved on disk)."""
        removed = session_manager.remove_session(session_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return {"status": "ok", "session_id": session_id}

    @app.get("/api/sessions/{session_id}/status", tags=["Session"])
    async def session_status(session_id: str):
        """Return the current status of a session."""
        session = session_manager.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return {
            "session_id": session.session_id,
            "mode": session.mode,
            "paused": session.paused,
            "symbols": session.symbols,
        }

    @app.post("/api/sessions/{session_id}/stop", tags=["Session"])
    async def stop_session(session_id: str):
        """Pause a session: stop WebSocket streams and strategy will auto-pause."""
        session = session_manager.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        session.paused = True
        if session.mode == "online" and hasattr(session.client, "stop_websocket"):
            try:
                session.client.stop_websocket()
            except Exception as e:
                logger.warning("[App] stop_websocket failed for %s: %s", session_id, e)
        if hasattr(session.user_db, "stop_collecting"):
            try:
                session.user_db.stop_collecting()
            except Exception:
                pass
        logger.info("[App] Session %s stopped (paused=True)", session_id)
        return {"status": "ok", "session_id": session_id, "paused": True}

    @app.post("/api/sessions/{session_id}/start", tags=["Session"])
    async def start_session(session_id: str):
        """Resume a paused session: restart WebSocket streams and unblock strategy."""
        session = session_manager.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        session.paused = False
        if session.mode == "online" and hasattr(session.client, "start_websocket"):
            try:
                session.client.start_websocket(session.symbols or symbols)
            except Exception as e:
                logger.warning("[App] start_websocket failed for %s: %s", session_id, e)
        logger.info("[App] Session %s started (paused=False)", session_id)
        return {"status": "ok", "session_id": session_id, "paused": False}

    # =======================================================================
    # OHLCV endpoints (shared, no auth)
    # =======================================================================

    @app.get("/api/ohlcv/{symbol}", response_model=OHLCVResponse, tags=["OHLCV"])
    async def get_ohlcv(
        symbol: str,
        window: int = Query(60, ge=1, le=43200, description="Past N minutes of data to return"),
        limit: Optional[int] = Query(
            None,
            ge=1,
            le=5000,
            description="Return latest N bars (count-based). If set, overrides window.",
        ),
    ):
        """Return the most recent OHLCV bars (window minutes or latest N bars)."""
        if limit is not None:
            rows = shared_db.query_last(symbol.upper(), limit=int(limit))
        else:
            rows = shared_db.query_latest(symbol.upper(), window=window)
        return OHLCVResponse(
            symbol=symbol.upper(),
            interval="1m",
            count=len(rows),
            data=[OHLCVRecord(**r) for r in rows],
        )

    @app.get("/api/ohlcv/{symbol}/range", response_model=OHLCVResponse, tags=["OHLCV"])
    async def get_ohlcv_range(
        symbol: str,
        start: str = Query(..., description="Start timestamp (UTC) e.g. 2026-02-10T00:00:00"),
        end: str = Query(..., description="End timestamp (UTC) e.g. 2026-02-17T00:00:00"),
        max_bars: int = Query(2000, ge=1, le=10000, description="Max bars to return (downsampled if needed)"),
    ):
        """Return OHLCV bars in [start, end] range — used by backtest dashboard."""
        start_db = start.replace("T", " ").replace("Z", "").split("+")[0][:19]
        end_db = end.replace("T", " ").replace("Z", "").split("+")[0][:19]
        rows = shared_db.query_range(symbol.upper(), start_db, end_db)
        # Downsample to max_bars while preserving first and last
        if len(rows) > max_bars:
            step = max(1, len(rows) // max_bars)
            sampled = [rows[i] for i in range(0, len(rows), step)]
            if sampled and sampled[-1] is not rows[-1]:
                sampled.append(rows[-1])
            rows = sampled
        return OHLCVResponse(
            symbol=symbol.upper(),
            interval="1m",
            count=len(rows),
            data=[OHLCVRecord(**r) for r in rows],
        )

    @app.get("/api/symbols", tags=["OHLCV"])
    async def list_symbols():
        """Return the list of symbols being collected."""
        return {"symbols": shared_db.symbols}

    @app.get("/api/collector/status", tags=["OHLCV"])
    async def collector_status():
        """Return market data collector status."""
        latest: dict = {}
        for sym in shared_db.symbols:
            latest[sym] = shared_db.get_latest_timestamp(sym)
        return {
            "running": shared_db.live,
            "symbols": shared_db.symbols,
            "latest_timestamps": latest,
        }

    # =======================================================================
    # Account / Position endpoints (per-session)
    # =======================================================================

    @app.get("/api/account", tags=["Account"])
    async def get_account(session: TradingSession = Depends(get_session)):
        """Return full USDT-M futures account information."""
        try:
            return session.client.get_account_info()
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Binance API error: {e}")

    @app.get("/api/account/balance", tags=["Account"])
    async def get_balance(session: TradingSession = Depends(get_session)):
        """Return futures account asset balances."""
        try:
            return session.client.get_balance()
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Binance API error: {e}")

    @app.get("/api/account/positions", tags=["Account"])
    async def get_positions(session: TradingSession = Depends(get_session)):
        """Return currently open perpetual-futures positions."""
        try:
            return session.client.get_positions()
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Binance API error: {e}")

    @app.get("/api/account/sim/stats", tags=["Account"])
    async def get_sim_stats(session: TradingSession = Depends(get_session)):
        """Return simulated account stats (sim 模式专用)。"""
        if session.mode != "sim":
            raise HTTPException(status_code=400, detail="Only available in sim mode.")
        if not hasattr(session.client, "get_simulated_stats"):
            raise HTTPException(status_code=400, detail="Not a simulated client.")
        return session.client.get_simulated_stats()

    # =======================================================================
    # Position Snapshot (per-session) — 供策略循环定期调用，写入 DB 用于 dashboard
    # =======================================================================

    @app.post("/api/positions/snapshot", tags=["Account"])
    async def snapshot_positions(
        session: TradingSession = Depends(get_session),
    ):
        """查询当前仓位并写入 positions 表（用于 dashboard equity_curve）。

        即使没有持仓也会写入一条 pnl=0 的记录，以确保 equity_curve 始终有数据点。
        """
        fc = session.client
        sdb = session.user_db
        try:
            positions_list = fc.get_positions()
            now_ts = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            saved = 0
            has_open_position = False
            for p in positions_list:
                size = float(p.get("positionAmt", 0))
                if size == 0:
                    continue
                has_open_position = True
                mark = float(p.get("markPrice", 0) or 0)
                entry = float(p.get("entryPrice", 0) or 0)
                liq = float(p.get("liquidationPrice", 0) or 0)
                unrealized = float(p.get("unRealizedProfit", 0) or 0)
                margin = float(
                    p.get("initialMargin", 0) or p.get("positionInitialMargin", 0) or 0
                )
                lev_val = int(p.get("leverage", 1) or 1)
                margin_type = p.get("marginType", "ISOLATED") or "ISOLATED"

                roi_pct = 0.0
                if margin > 0:
                    roi_pct = round(unrealized / margin * 100, 4)

                sdb.insert_position({
                    "timestamp": now_ts,
                    "symbol": p.get("symbol", "").upper(),
                    "size": size,
                    "entry_price": entry,
                    "break_even_price": float(p.get("breakEvenPrice", 0) or 0),
                    "mark_price": mark,
                    "liq_price": liq,
                    "margin": round(margin, 4),
                    "pnl": round(unrealized, 4),
                    "pnl_roi_pct": roi_pct,
                    "leverage": lev_val,
                    "margin_type": margin_type.upper(),
                })
                saved += 1

            # 没有持仓时也写入一条零记录，保证 equity_curve 有数据点
            if not has_open_position:
                # 尝试获取当前交易对的 mark price 用于记录
                default_symbol = "BTCUSDT"
                default_mark = 0.0
                for p in positions_list:
                    sym = p.get("symbol", "").upper()
                    if sym:
                        default_symbol = sym
                        default_mark = float(p.get("markPrice", 0) or 0)
                        break
                sdb.insert_position({
                    "timestamp": now_ts,
                    "symbol": default_symbol,
                    "size": 0.0,
                    "entry_price": 0.0,
                    "break_even_price": 0.0,
                    "mark_price": default_mark,
                    "liq_price": 0.0,
                    "margin": 0.0,
                    "pnl": 0.0,
                    "pnl_roi_pct": 0.0,
                    "leverage": 1,
                    "margin_type": "ISOLATED",
                })
                saved += 1

            return {"status": "ok", "saved": saved, "timestamp": now_ts}
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"仓位快照失败: {e}")

    # =======================================================================
    # Order endpoints (per-session)
    # =======================================================================

    @app.post("/api/order/tpsl", tags=["Order"])
    async def place_order_with_tpsl(
        req: FuturesOrderWithTPSLRequest,
        strategy_name: str = Query("", description="策略名称（自动记录到 trade_log）"),
        signal: str = Query("", description="策略信号: LONG / SHORT / CLOSE / HOLD"),
        position_before: Optional[float] = Query(None, description="下单前仓位数量（可选）"),
        note: str = Query("", description="备注（可选）"),
        session: TradingSession = Depends(get_session),
    ):
        """Place a main order with optional Take-Profit and Stop-Loss."""
        fc = session.client
        sdb = session.user_db
        _sync_sim_bar(session, req.symbol)
        try:
            pos_before = position_before
            pos_before_entry = 0.0
            if pos_before is None:
                try:
                    positions = fc.get_positions()
                    for p in positions:
                        if p.get("symbol", "").upper() == req.symbol.upper():
                            pos_before = float(p.get("positionAmt", 0))
                            pos_before_entry = float(p.get("entryPrice", 0) or 0)
                            break
                    if pos_before is None:
                        pos_before = 0.0
                except Exception:
                    pos_before = 0.0

            result = fc.place_order_with_tpsl(req)

            # ── 自动写入 trade_log ────────────────────────
            try:
                main_order = result.get("main_order", {}) or {}
                order_id = main_order.get("orderId")
                order_status = main_order.get("status", "")

                fill_price = float(main_order.get("avgPrice", 0))
                if fill_price == 0:
                    cum_quote = float(main_order.get("cumQuote", 0) or 0)
                    exec_qty = float(main_order.get("executedQty", 0) or 0)
                    if cum_quote > 0 and exec_qty > 0:
                        fill_price = cum_quote / exec_qty
                if fill_price == 0:
                    fill_price = float(main_order.get("price", 0))
                if fill_price == 0 and result.get("entry_price"):
                    fill_price = float(result["entry_price"])
                if fill_price == 0:
                    fill_price = _get_mark_price(fc, req.symbol)

                notional = fill_price * req.quantity if fill_price else 0.0
                is_reduce = req.reduce_only is True
                signed_qty = req.quantity if req.side == OrderSide.BUY else -req.quantity
                pos_after = (pos_before or 0.0) + signed_qty

                lev = req.leverage or 0
                if lev <= 0:
                    try:
                        lev_info = fc.get_leverage(req.symbol)
                        lev = int(lev_info.get("leverage", 1))
                    except Exception:
                        lev = 1

                auto_signal = signal
                if not auto_signal:
                    if is_reduce:
                        auto_signal = "CLOSE"
                    else:
                        auto_signal = req.signal or req.side.value

                now_ts = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                fee_total = float(main_order.get("fee", 0) or 0)
                if fee_total <= 0:
                    fee_total = notional * 0.0004

                # 记录规则：
                # - reduce_only: 走原逻辑（CLOSE）
                # - 非 reduce_only 但反向下单：拆成 CLOSE(平旧仓部分) + OPEN(新仓部分) 两条 executed_trades
                #   这样 report 能正确配对，且 realized_pnl 不会丢失。
                opposite = (pos_before or 0.0) != 0.0 and (
                    ((pos_before or 0.0) > 0 and req.side == OrderSide.SELL)
                    or ((pos_before or 0.0) < 0 and req.side == OrderSide.BUY)
                )

                # ── 1) reduce_only：保持原有逻辑 ───────────────────
                if is_reduce:
                    trade_record = {
                        "timestamp": now_ts,
                        "symbol": req.symbol.upper(),
                        "side": req.side.value,
                        "signal": auto_signal or "CLOSE",
                        "order_type": req.order_type.value,
                        "quantity": req.quantity,
                        "price": fill_price,
                        "leverage": lev,
                        "notional": round(notional, 4),
                        "position_before": pos_before,
                        "position_after": round(pos_after, 8),
                        "strategy_name": strategy_name,
                        "order_id": order_id,
                        "status": order_status,
                        "note": note,
                        "fee": round(fee_total, 4),
                    }
                    if fill_price and (pos_before or 0) != 0:
                        entry_p = pos_before_entry
                        if entry_p:
                            trade_record["entry_price"] = entry_p
                            trade_record["exit_price"] = fill_price
                            qty = req.quantity
                            pnl = (fill_price - entry_p) * qty if (pos_before or 0) > 0 else (entry_p - fill_price) * qty
                            trade_record["realized_pnl"] = round(pnl, 4)
                            trade_record["pnl_pct"] = round(
                                pnl / (entry_p * qty) * 100 * lev, 4
                            ) if entry_p and qty else None
                    trade_id = sdb.insert_trade(trade_record)
                    result["trade_log_id"] = trade_id
                # ── 2) 反向下单：拆分 close/open ───────────────────
                elif opposite and fill_price:
                    closed_qty = min(abs(pos_before or 0.0), req.quantity)
                    open_qty = max(req.quantity - closed_qty, 0.0)
                    close_fee = fee_total * (closed_qty / req.quantity) if req.quantity > 0 else 0.0
                    open_fee = fee_total - close_fee

                    pos_after_close = (pos_before or 0.0) + (closed_qty if (pos_before or 0.0) < 0 else -closed_qty)

                    # CLOSE record (realized pnl on closed part)
                    entry_p = pos_before_entry
                    pnl = 0.0
                    if entry_p:
                        pnl = (fill_price - entry_p) * closed_qty if (pos_before or 0.0) > 0 else (entry_p - fill_price) * closed_qty
                    close_record = {
                        "timestamp": now_ts,
                        "symbol": req.symbol.upper(),
                        "side": req.side.value,
                        "signal": "CLOSE",
                        "order_type": req.order_type.value,
                        "quantity": round(closed_qty, 8),
                        "price": fill_price,
                        "leverage": lev,
                        "notional": round(fill_price * closed_qty, 4),
                        "position_before": pos_before,
                        "position_after": round(pos_after_close, 8),
                        "entry_price": entry_p if entry_p else None,
                        "exit_price": fill_price,
                        "realized_pnl": round(pnl, 4),
                        "pnl_pct": round(pnl / (entry_p * closed_qty) * 100 * lev, 4) if entry_p and closed_qty else None,
                        "fee": round(close_fee, 4),
                        "strategy_name": strategy_name,
                        "order_id": order_id,
                        "status": order_status,
                        "note": (note + " | flip-close").strip(" |"),
                    }
                    close_id = sdb.insert_trade(close_record)

                    # OPEN record (remaining qty)
                    if open_qty > 1e-12:
                        open_signal = req.signal or req.side.value
                        tp_log_val = req.take_profit if req.tp_sl_mode == TPSLMode.ROI else result.get("tp_trigger_price")
                        sl_log_val = req.stop_loss if req.tp_sl_mode == TPSLMode.ROI else result.get("sl_trigger_price")
                        open_record = {
                            "timestamp": now_ts,
                            "symbol": req.symbol.upper(),
                            "side": req.side.value,
                            "signal": open_signal,
                            "order_type": req.order_type.value,
                            "quantity": round(open_qty, 8),
                            "price": fill_price,
                            "leverage": lev,
                            "notional": round(fill_price * open_qty, 4),
                            "take_profit": tp_log_val,
                            "stop_loss": sl_log_val,
                            "position_before": round(pos_after_close, 8),
                            "position_after": round(pos_after, 8),
                            "entry_price": result.get("entry_price") or fill_price,
                            "fee": round(open_fee, 4),
                            "strategy_name": strategy_name,
                            "order_id": order_id,
                            "status": order_status,
                            "note": (note + " | flip-open").strip(" |"),
                        }
                        open_id = sdb.insert_trade(open_record)
                        result["trade_log_ids"] = [close_id, open_id]
                    else:
                        result["trade_log_ids"] = [close_id]
                # ── 3) 普通开仓/加仓：单条记录 ─────────────────────
                else:
                    resolved_entry_price = result.get("entry_price") or fill_price
                    tp_log_val = req.take_profit if req.tp_sl_mode == TPSLMode.ROI else result.get("tp_trigger_price")
                    sl_log_val = req.stop_loss if req.tp_sl_mode == TPSLMode.ROI else result.get("sl_trigger_price")
                    trade_record = {
                        "timestamp": now_ts,
                        "symbol": req.symbol.upper(),
                        "side": req.side.value,
                        "signal": auto_signal,
                        "order_type": req.order_type.value,
                        "quantity": req.quantity,
                        "price": fill_price,
                        "leverage": lev,
                        "notional": round(notional, 4),
                        "take_profit": tp_log_val,
                        "stop_loss": sl_log_val,
                        "position_before": pos_before,
                        "position_after": round(pos_after, 8),
                        "entry_price": resolved_entry_price,
                        "strategy_name": strategy_name,
                        "order_id": order_id,
                        "status": order_status,
                        "note": note,
                        "fee": round(fee_total, 4),
                    }
                    trade_id = sdb.insert_trade(trade_record)
                    result["trade_log_id"] = trade_id
            except Exception as ex:
                logger.warning(f"[TradeLog] 写入交易记录失败: {ex}")
                result["trade_log_error"] = str(ex)

            # ── 自动写入 positions 快照（用于 dashboard equity_curve）──
            try:
                positions_list = fc.get_positions()
                now_ts = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                for p in positions_list:
                    sym = p.get("symbol", "").upper()
                    size = float(p.get("positionAmt", 0))
                    if size == 0 and sym != req.symbol.upper():
                        continue  # 跳过无仓位且非当前交易的 symbol
                    mark = float(p.get("markPrice", 0) or 0)
                    entry = float(p.get("entryPrice", 0) or 0)
                    liq = float(p.get("liquidationPrice", 0) or 0)
                    unrealized = float(p.get("unRealizedProfit", 0) or 0)
                    margin = float(p.get("initialMargin", 0) or p.get("positionInitialMargin", 0) or 0)
                    lev_val = int(p.get("leverage", 1) or 1)
                    margin_type = p.get("marginType", "ISOLATED") or "ISOLATED"

                    # ROI% = unRealizedProfit / initialMargin * 100
                    roi_pct = 0.0
                    if margin > 0:
                        roi_pct = round(unrealized / margin * 100, 4)

                    pos_record = {
                        "timestamp": now_ts,
                        "symbol": sym,
                        "size": size,
                        "entry_price": entry,
                        "break_even_price": float(p.get("breakEvenPrice", 0) or 0),
                        "mark_price": mark,
                        "liq_price": liq,
                        "margin": round(margin, 4),
                        "pnl": round(unrealized, 4),
                        "pnl_roi_pct": roi_pct,
                        "leverage": lev_val,
                        "margin_type": margin_type.upper(),
                        "take_profit": (req.take_profit if req.tp_sl_mode == TPSLMode.ROI else result.get("tp_trigger_price")),
                        "stop_loss": (req.stop_loss if req.tp_sl_mode == TPSLMode.ROI else result.get("sl_trigger_price")),
                    }
                    sdb.insert_position(pos_record)
            except Exception as ex:
                logger.warning(f"[PositionSnapshot] 写入仓位快照失败: {ex}")

            return result
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Binance API error: {e}")

    @app.get("/api/orders/open", tags=["Order"])
    async def get_open_orders(
        symbol: Optional[str] = Query(None, description="Filter by symbol"),
        session: TradingSession = Depends(get_session),
    ):
        """List open regular futures orders."""
        try:
            return session.client.get_open_orders(symbol)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Binance API error: {e}")

    @app.get("/api/orders/algo/open", tags=["Order"])
    async def get_open_algo_orders(
        symbol: Optional[str] = Query(None, description="Filter by symbol"),
        session: TradingSession = Depends(get_session),
    ):
        """List open conditional orders (TP/SL)."""
        try:
            return session.client.get_open_conditional_orders(symbol)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Binance API error: {e}")

    @app.post("/api/order/conditional", tags=["Order"])
    async def place_conditional_order(
        symbol: str = Query(..., description="Trading pair, e.g. BTCUSDT"),
        side: str = Query(..., description="BUY or SELL"),
        order_type: str = Query("STOP_MARKET", description="STOP_MARKET or TAKE_PROFIT_MARKET"),
        stop_price: float = Query(..., description="Trigger price"),
        quantity: Optional[float] = Query(None, description="Order quantity (omit for closePosition)"),
        close_position: bool = Query(False, description="Close entire position"),
        cancel_existing: bool = Query(True, description="Cancel existing TP/SL on this side first"),
        session: TradingSession = Depends(get_session),
    ):
        """Place a conditional (algo) order — STOP_MARKET / TAKE_PROFIT_MARKET.

        Mirrors the backtest's ``place_conditional_order`` path so trailing-stop
        updates work identically in live and simulation.
        """
        fc = session.client
        sym = symbol.upper()
        try:
            cancelled = []
            if cancel_existing:
                cancelled = fc._cancel_existing_tpsl(sym, side.upper())
            result = fc.place_conditional_order(
                symbol=sym,
                side=side.upper(),
                order_type=order_type,
                stop_price=stop_price,
                quantity=quantity,
                close_position=close_position,
            )
            return {
                "order": result,
                "cancelled_old_orders": cancelled,
            }
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Binance API error: {e}")

    # =======================================================================
    # Trade Log endpoints (per-session)
    # =======================================================================

    @app.get("/api/trades", response_model=List[TradeRecord], tags=["TradeLog"])
    async def get_trades(
        symbol: Optional[str] = Query(None, description="按交易对过滤"),
        limit: int = Query(100, ge=1, le=1000, description="返回记录数量"),
        offset: int = Query(0, ge=0, description="分页偏移"),
        start: Optional[str] = Query(None, description="起始时间 (UTC)"),
        end: Optional[str] = Query(None, description="结束时间 (UTC)"),
        strategy_name: Optional[str] = Query(None, description="按策略名称过滤"),
        signal: Optional[str] = Query(None, description="按信号过滤: LONG / SHORT / CLOSE"),
        session: TradingSession = Depends(get_session),
    ):
        """查询交易记录列表。"""
        return session.user_db.query_trades(
            symbol=symbol.upper() if symbol else None,
            limit=limit,
            offset=offset,
            start=start,
            end=end,
            strategy_name=strategy_name,
            signal=signal,
        )

    @app.get("/api/trades/stats", response_model=TradeStatsResponse, tags=["TradeLog"])
    async def get_trade_stats(
        symbol: Optional[str] = Query(None, description="按交易对过滤"),
        start: Optional[str] = Query(None, description="起始时间 (UTC)"),
        end: Optional[str] = Query(None, description="结束时间 (UTC)"),
        strategy_name: Optional[str] = Query(None, description="按策略名称过滤"),
        session: TradingSession = Depends(get_session),
    ):
        """获取交易统计汇总。"""
        return session.user_db.get_trade_stats(
            symbol=symbol.upper() if symbol else None,
            start=start,
            end=end,
            strategy_name=strategy_name,
        )

    # =======================================================================
    # Market Data (通用接口，替代 get_funding_rate / get_open_interest)
    # =======================================================================

    @app.get("/api/market_data/{symbol}", tags=["Market"])
    async def get_market_data(
        symbol: str,
        window: int = 1,
        session: TradingSession = Depends(get_session),
    ):
        """查询最近 window 分钟的 enriched 市场数据。

        返回列表，每条 bar 包含: OHLCV + funding_rate + open_interest +
        long_short_ratio + taker_buy_sell_ratio + basis + liq_long/short_usd
        """
        _sync_sim_bar(session, symbol)
        try:
            return session.client.get_market_data(symbol, window=window)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"获取市场数据失败: {e}")

    @app.get("/api/funding_rate/{symbol}", tags=["Market"])
    async def get_funding_rate(
        symbol: str,
        session: TradingSession = Depends(get_session),
    ):
        """获取最新资金费率（向后兼容，内部委托 get_market_data）。"""
        _sync_sim_bar(session, symbol)
        try:
            rows = session.client.get_market_data(symbol, window=1)
            if rows:
                latest = rows[-1]
                return {
                    "symbol": symbol.upper(),
                    "funding_rate": latest.get("funding_rate"),
                    "mark_price": latest.get("close", 0),
                    "index_price": latest.get("close", 0),
                    "next_funding_time": 0,
                    "time": 0,
                }
            return {"symbol": symbol.upper(), "funding_rate": None, "mark_price": 0}
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"获取资金费率失败: {e}")

    # =======================================================================
    # Strategy Decisions (per-session)
    # =======================================================================

    @app.post("/api/decisions", tags=["StrategyDecisions"])
    async def log_decision(
        record: dict,
        session: TradingSession = Depends(get_session),
    ):
        """记录一条策略决策。"""
        if "timestamp" not in record:
            record["timestamp"] = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        try:
            factors_json_str = record.get("factors_json") or ""
            if factors_json_str:
                symbol_key = str(record.get("symbol") or "")
                try:
                    session.user_db.upsert_factor_json(factors_json_str, symbol=symbol_key)
                except Exception:
                    pass

            row_id = session.user_db.insert_decision(record)
            if row_id and row_id % 500 == 0:
                session.user_db.cleanup_old_decisions(keep_count=5000)
            return {"id": row_id}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/decisions", tags=["StrategyDecisions"])
    async def get_decisions(
        symbol: Optional[str] = Query(None, description="按交易对过滤"),
        limit: int = Query(50, ge=1, le=500, description="返回记录数量"),
        offset: int = Query(0, ge=0, description="分页偏移"),
        session: TradingSession = Depends(get_session),
    ):
        """查询策略决策记录列表。

        数据库已使用平铺结构，直接返回查询结果。
        额外添加 strategy_name 字段供前端使用。
        """
        rows = session.user_db.query_decisions(
            symbol=symbol.upper() if symbol else None,
            limit=limit,
            offset=offset,
        )
        results = []
        for row in rows:
            r = dict(row)
            # 添加 strategy_name 供前端兼容使用
            sel = r.get("selected_strategy", "")
            r.setdefault("strategy_name", sel)
            results.append(r)
        return results

    # =======================================================================
    # Dashboard (per-session, reads shared OHLCV + session trades)
    # =======================================================================

    @app.get("/api/dashboard/performance", tags=["Dashboard"])
    async def dashboard_performance(
        symbol: Optional[str] = Query(None, description="交易对 (如 BTCUSDT)"),
        window: int = Query(60, ge=1, le=43200, description="最近 N 分钟的数据窗口"),
        session: TradingSession = Depends(get_session),
    ):
        """Dashboard 聚合接口 — 返回所有 session 相关数据。

        前端只需调这一个接口 + OHLCV 接口即可渲染整个 dashboard。
        """
        sym = symbol.upper() if symbol else None

        # ── 1. Session DB 数据 (equity_curve, signals, positions, decisions) ──
        try:
            db_data = session.user_db.get_dashboard_performance(
                symbol=sym,
                window_minutes=window,
            )
        except Exception as _e:
            logger.warning("[Dashboard] get_dashboard_performance failed: %s", _e)
            db_data = {"equity_curve": [], "signals": [], "positions": []}

        # ── 2. Trade stats (from session DB) ──
        try:
            trade_stats = session.user_db.get_trade_stats(symbol=sym)
        except Exception:
            trade_stats = {}

        # ── 3. Executed trades (from session DB) ──
        try:
            trades = session.user_db.query_trades(symbol=sym, limit=50)
        except Exception:
            trades = []

        # ── 4. Decisions (from session DB) ──
        try:
            decisions = session.user_db.query_decisions(symbol=sym, limit=30)
            for r in decisions:
                r.setdefault("strategy_name", r.get("selected_strategy", ""))
        except Exception:
            decisions = []

        # ── 5. Account + Balance (from Binance client) ──
        try:
            account = session.client.get_account_info()
        except Exception:
            account = {}
        try:
            balance = session.client.get_balance()
        except Exception:
            balance = []

        # ── 6. Open orders (from Binance client) ──
        try:
            orders = session.client.get_open_orders(sym)
        except Exception:
            orders = []
        try:
            algo_orders = session.client.get_open_algo_orders(sym)
        except Exception:
            algo_orders = []

        # ── 7. Market data status ──
        try:
            latest_ts: dict = {}
            for s in shared_db.symbols:
                latest_ts[s] = shared_db.get_latest_timestamp(s)
            collector_data = {
                "running": shared_db.live,
                "symbols": shared_db.symbols,
                "latest_timestamps": latest_ts,
            }
        except Exception:
            collector_data = {}

        # ── 8. Factor analysis (query last 1440 bars from strategy_decisions) ──
        factor_data = None
        factor_html = ""
        try:
            hist_rows = session.user_db.query_decisions(symbol=sym, limit=1440)
            hist_rows.reverse()
            history = []
            strategy_name = ""
            for row in hist_rows:
                fj = row.get("factors_json") or ""
                if not fj:
                    continue
                try:
                    fd = json.loads(fj)
                    history.append(fd)
                    strategy_name = fd.get("strategy_name", strategy_name)
                except Exception:
                    continue
            if history:
                config = history[-1].get("_config", {})
                factor_data = {"strategy_name": strategy_name, "history": history, "config": config}
                tpl_path = (
                    Path(__file__).resolve().parent.parent.parent
                    / "strategy" / "futures" / "frontend"
                    / f"{strategy_name}_factor.html"
                )
                try:
                    template = tpl_path.read_text(encoding="utf-8")
                    factor_html = template.replace(
                        "__FACTOR_DATA__",
                        json.dumps(factor_data, ensure_ascii=False),
                    )
                except Exception:
                    pass
        except Exception:
            pass
        for _r in decisions:
            _r.pop("factors_json", None)

        return {
            **db_data,
            "trade_stats": trade_stats,
            "trades": trades,
            "decisions": decisions,
            "account": account,
            "balance": balance,
            "orders": orders,
            "algo_orders": algo_orders,
            "collector": collector_data,
            "factor_data": factor_data,
            "factor_html": factor_html,
        }

    # =======================================================================
    # Health (no auth)
    # =======================================================================

    @app.get("/health", tags=["System"])
    async def health():
        return {
            "status": "ok",
            "sessions": len(session_manager.list_sessions()),
            "symbols": symbols,
            "time": datetime.now(tz=timezone.utc).isoformat(),
        }

    return app


# ===========================================================================
# CLI entry-point
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description="Binance OHLCV & Futures API Service")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["BTCUSDT"],
        help="Symbols to collect OHLCV data for (default: BTCUSDT)",
    )
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=os.path.join(ROOT, "workdir", "binance"),
        help="Data directory (shared.db + sessions/)",
    )
    parser.add_argument(
        "--log-path",
        type=str,
        default=os.path.join(ROOT, "workdir", "binance", "binance.log"),
        help="Log file path",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=60,
        help="Seconds between OHLCV collection polls (default: 60)",
    )
    args = parser.parse_args()

    logger.initialize(config=args)

    app = create_app(
        symbols=args.symbols,
        data_dir=args.data_dir,
        poll_interval=args.poll_interval,
    )

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
