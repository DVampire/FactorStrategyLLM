"""
Binance API - Futures client wrapper

Thin wrapper around binance-connector UMFutures with WebSocket cache support.
"""

import os
from datetime import datetime, timezone
from typing import List, Optional

from src.api.binance.database import OHLCVDatabase
from src.api.binance.models import (
    FuturesOrderWithTPSLRequest,
    OrderSide,
    OrderType,
    PositionSide,
    TPSLMode,
)
from src.api.binance.websocket import FuturesWebSocketManager
from src.logger import logger

try:
    from binance.um_futures import UMFutures
except ImportError:
    UMFutures = None


# ===========================================================================
# Futures client wrapper
# ===========================================================================

class BinanceFuturesOnlineClient:
    """Thin wrapper around binance-connector UMFutures client.

    When ``start_websocket(symbols)`` is called, high-frequency read methods
    (``get_positions``, ``get_balance``, ``get_funding_rate``, ``get_leverage``)
    will read from a local WebSocket cache instead of issuing REST API calls.
    """

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        db: Optional[OHLCVDatabase] = None,
        interval: str = "1m",
    ):
        """
        Args:
            api_key: Binance API key (falls back to env BINANCE_API_KEY).
            api_secret: Binance API secret (falls back to env BINANCE_API_SECRET).
            db: Shared OHLCVDatabase instance.  When provided, real-time funding
                rates received via WebSocket are persisted to the DB, and
                ``get_funding_rate()`` reads from the DB — the same path used by
                the simulated client during backtesting.
            interval: K 线周期，传给 FuturesWebSocketManager 用于行情订阅。
                      默认 "1m"；支持 "15m"、"1h" 等。
        """
        if not api_key:
            api_key = os.getenv("BINANCE_API_KEY", "")
        if not api_secret:
            api_secret = os.getenv("BINANCE_API_SECRET", "")
        if not api_key or not api_secret:
            logger.warning(
                "[Futures] BINANCE_API_KEY / BINANCE_API_SECRET not set – "
                "account & order endpoints will fail."
            )
        if UMFutures is None:
            raise ImportError(
                "binance.um_futures not available. "
                "Install with: pip install binance-connector>=3.6"
            )
        self.client = UMFutures(key=api_key, secret=api_secret)
        self._db: Optional[OHLCVDatabase] = db
        self._interval: str = interval
        self._ws_manager: Optional[FuturesWebSocketManager] = None

    def start_websocket(self, symbols: List[str]):
        """Start WebSocket streams for real-time position / balance / price data.

        If a DB was provided at construction, funding rates received via the
        markPrice stream are automatically persisted to it.
        """
        if self._ws_manager:
            self._ws_manager.stop()
        self._ws_manager = FuturesWebSocketManager(self.client, symbols, db=self._db)
        self._ws_manager.start()

    def stop_websocket(self):
        """Stop WebSocket streams."""
        if self._ws_manager:
            self._ws_manager.stop()
            self._ws_manager = None

    def get_account_info(self) -> dict:
        """Return full futures account information (always REST)."""
        return self.client.account()

    def get_balance(self) -> list:
        """Return futures account balances. Reads from WebSocket cache when available."""
        if self._ws_manager:
            cached = self._ws_manager.get_cached_balance()
            if cached is not None:
                logger.debug("[Futures] get_balance → WebSocket cache")
                return cached
        return self.client.balance()

    def get_positions(self) -> list:
        """Return active positions. Reads from WebSocket cache when available."""
        active: Optional[list] = None
        if self._ws_manager:
            cached = self._ws_manager.get_cached_positions()
            if cached is not None:
                logger.debug("[Futures] get_positions → WebSocket cache")
                active = cached
        if active is None:
            try:
                positions = self.client.get_position_risk()
                active = [
                    p for p in positions
                    if float(p.get("positionAmt", 0)) != 0
                ]
            except Exception as e:
                logger.warning(
                    f"[Futures] get_position_risk failed ({e}), "
                    f"falling back to account()"
                )
                account = self.client.account()
                positions = account.get("positions", [])
                active = [
                    p for p in positions
                    if float(p.get("positionAmt", 0)) != 0
                ]
        for p in active:
            if "leverage" not in p or not p["leverage"]:
                try:
                    notional = abs(float(p.get("notional", 0)))
                    initial_margin = float(
                        p.get("initialMargin", 0)
                        or p.get("positionInitialMargin", 0)
                    )
                    if initial_margin > 0:
                        p["leverage"] = str(round(notional / initial_margin))
                    else:
                        p["leverage"] = "1"
                except (ValueError, ZeroDivisionError):
                    p["leverage"] = "1"
        return active

    def get_leverage(self, symbol: str) -> dict:
        """Return current leverage and margin type for a symbol."""
        if self._ws_manager:
            cached = self._ws_manager.get_cached_leverage(symbol)
            if cached is not None:
                logger.debug(f"[Futures] get_leverage({symbol}) → WebSocket cache")
                return cached
        try:
            positions = self.client.get_position_risk(symbol=symbol.upper())
            for p in positions:
                if p["symbol"] == symbol.upper():
                    lev = int(p.get("leverage", 0))
                    if lev == 0:
                        try:
                            notional = abs(float(p.get("notional", 0)))
                            initial_margin = float(
                                p.get("initialMargin", 0)
                                or p.get("positionInitialMargin", 0)
                            )
                            if initial_margin > 0:
                                lev = round(notional / initial_margin)
                        except (ValueError, ZeroDivisionError):
                            lev = 1
                    return {
                        "symbol": symbol.upper(),
                        "leverage": lev or 1,
                        "marginType": p.get("marginType", "cross"),
                        "isolated": p.get("isolated", False),
                    }
        except Exception:
            pass
        account = self.client.account()
        for p in account.get("positions", []):
            if p["symbol"] == symbol.upper():
                return {
                    "symbol": symbol.upper(),
                    "leverage": int(p.get("leverage", 1)),
                    "marginType": p.get("marginType", "cross"),
                    "isolated": p.get("isolated", False),
                }
        return {"symbol": symbol.upper(), "leverage": None, "marginType": None}

    def set_leverage(self, symbol: str, leverage: int) -> dict:
        """Change leverage for a symbol."""
        return self.client.change_leverage(symbol=symbol.upper(), leverage=leverage)

    def set_margin_type(self, symbol: str, margin_type: str) -> dict:
        """Change margin type (ISOLATED or CROSSED) for a symbol."""
        return self.client.change_margin_type(
            symbol=symbol.upper(), marginType=margin_type.upper()
        )

    # ── Algo (conditional) order helpers ─────────────────────
    # Since 2025-12-09 Binance migrated STOP_MARKET / TAKE_PROFIT_MARKET
    # to the Algo Service.  Must use /fapi/v1/algoOrder endpoints.

    def _algo_request(self, method: str, path: str, params: dict) -> dict:
        return self.client.sign_request(method, path, params)

    def place_conditional_order(
        self,
        symbol: str,
        side: str,
        order_type: str,
        trigger_price: float,
        quantity: Optional[float] = None,
        close_position: bool = False,
        position_side: str = "BOTH",
        price: Optional[float] = None,
        working_type: str = "CONTRACT_PRICE",
    ) -> dict:
        """Place a conditional (algo) order – STOP_MARKET / TAKE_PROFIT_MARKET.

        Uses POST /fapi/v1/algoOrder with algoType=CONDITIONAL.
        """
        params: dict = {
            "algoType": "CONDITIONAL",
            "symbol": symbol.upper(),
            "side": side,
            "type": order_type,
            "triggerPrice": trigger_price,
            "positionSide": position_side,
            "workingType": working_type,
        }
        if close_position:
            params["closePosition"] = "true"
        elif quantity is not None:
            params["quantity"] = quantity
        if price is not None:
            params["price"] = price
        return self._algo_request("POST", "/fapi/v1/algoOrder", params)

    def cancel_algo_order(self, algo_id: int) -> dict:
        """Cancel an algo order.  DELETE /fapi/v1/algoOrder."""
        return self._algo_request("DELETE", "/fapi/v1/algoOrder", {"algoId": algo_id})

    def get_open_algo_orders(self, symbol: Optional[str] = None) -> list:
        """Query open algo orders.  GET /fapi/v1/openAlgoOrders."""
        params: dict = {}
        if symbol:
            params["symbol"] = symbol.upper()
        resp = self._algo_request("GET", "/fapi/v1/openAlgoOrders", params)
        # Response may be a list or {"orders": [...]}
        if isinstance(resp, list):
            return resp
        if isinstance(resp, dict):
            return resp.get("orders", [])
        return []

    def _resolve_tp_sl_prices(
        self,
        req: FuturesOrderWithTPSLRequest,
        entry_price: float,
    ) -> tuple:
        """Convert TP/SL values to absolute trigger prices based on tp_sl_mode."""
        mode = req.tp_sl_mode
        is_long = req.side == OrderSide.BUY
        tp_price: Optional[float] = None
        sl_price: Optional[float] = None

        if mode == TPSLMode.PRICE:
            tp_price = req.take_profit
            sl_price = req.stop_loss
        elif mode == TPSLMode.ROI:
            lev_info = self.get_leverage(req.symbol)
            leverage = lev_info.get("leverage") or 1
            if req.take_profit is not None:
                roi = req.take_profit / 100.0
                if is_long:
                    tp_price = entry_price * (1 + roi / leverage)
                else:
                    tp_price = entry_price * (1 - roi / leverage)
            if req.stop_loss is not None:
                roi = req.stop_loss / 100.0
                # loss: use abs so SL is below entry (long) or above entry (short)
                drop = abs(roi) / leverage
                if is_long:
                    sl_price = entry_price * (1 - drop)
                else:
                    sl_price = entry_price * (1 + drop)
        elif mode == TPSLMode.PNL:
            qty = req.quantity
            if req.take_profit is not None:
                if is_long:
                    tp_price = entry_price + req.take_profit / qty
                else:
                    tp_price = entry_price - req.take_profit / qty
            if req.stop_loss is not None:
                # stop_loss is negative (e.g. -100 USDT); use abs so SL
                # is below entry (long) or above entry (short)
                loss = abs(req.stop_loss)
                if is_long:
                    sl_price = entry_price - loss / qty
                else:
                    sl_price = entry_price + loss / qty
        if tp_price is not None:
            tp_price = round(tp_price, 2)
        if sl_price is not None:
            sl_price = round(sl_price, 2)
        return tp_price, sl_price

    def _cancel_existing_tpsl(self, symbol: str, side: str) -> List[dict]:
        """Cancel all open algo TP/SL orders for *symbol* on the given *side*.

        Uses GET /fapi/v1/openAlgoOrders + DELETE /fapi/v1/algoOrder.
        """
        cancelled: List[dict] = []
        try:
            open_algos = self.get_open_algo_orders(symbol)
            for order in open_algos:
                order_side = order.get("side", "")
                order_type = order.get("orderType", "") or order.get("type", "")
                algo_id = order.get("algoId")
                if (
                    order_side == side
                    and order_type in ("STOP_MARKET", "TAKE_PROFIT_MARKET", "STOP", "TAKE_PROFIT")
                    and algo_id
                ):
                    try:
                        resp = self.cancel_algo_order(int(algo_id))
                        cancelled.append(resp)
                        logger.info(f"[Futures] Cancelled old algo TP/SL {algo_id} ({order_type} {order_side})")
                    except Exception as e:
                        logger.warning(f"[Futures] Failed to cancel algo {algo_id}: {e}")
        except Exception as e:
            logger.warning(f"[Futures] Failed to query open algo orders: {e}")
        return cancelled

    def place_order_with_tpsl(self, req: FuturesOrderWithTPSLRequest) -> dict:
        """Place a main order + optional TP / SL algo orders in one call."""
        is_reduce = req.reduce_only is True
        if is_reduce:
            cancelled = self._cancel_existing_tpsl(req.symbol, req.side.value)
        else:
            cancelled = self._cancel_existing_tpsl(req.symbol, "BUY") + \
                        self._cancel_existing_tpsl(req.symbol, "SELL")

        main_params: dict = {
            "symbol": req.symbol.upper(),
            "side": req.side.value,
            "type": req.order_type.value,
            "quantity": req.quantity,
        }
        if req.price is not None:
            main_params["price"] = req.price
        if req.time_in_force is not None:
            main_params["timeInForce"] = req.time_in_force
        if req.position_side is not None:
            main_params["positionSide"] = req.position_side.value
        if is_reduce:
            main_params["reduceOnly"] = "true"

        main_order = self.client.new_order(**main_params)

        result: dict = {
            "main_order": main_order,
            "tp_order": None,
            "sl_order": None,
            "cancelled_old_orders": cancelled,
            "entry_price": None,
            "tp_trigger_price": None,
            "sl_trigger_price": None,
            "tp_sl_mode": req.tp_sl_mode.value,
            "reduce_only": is_reduce,
        }

        if is_reduce:
            return result

        entry_price = float(main_order.get("avgPrice", 0))
        if entry_price == 0:
            entry_price = req.price or float(
                self.client.mark_price(symbol=req.symbol.upper()).get("markPrice", 0)
            )
        result["entry_price"] = entry_price

        tp_price, sl_price = self._resolve_tp_sl_prices(req, entry_price)
        result["tp_trigger_price"] = tp_price
        result["sl_trigger_price"] = sl_price
        pos_side = req.position_side.value if req.position_side else "BOTH"
        close_side = "SELL" if req.side == OrderSide.BUY else "BUY"

        if tp_price is not None:
            result["tp_order"] = self.place_conditional_order(
                symbol=req.symbol,
                side=close_side,
                order_type="TAKE_PROFIT_MARKET",
                trigger_price=tp_price,
                close_position=True,
                position_side=pos_side,
            )
        if sl_price is not None:
            result["sl_order"] = self.place_conditional_order(
                symbol=req.symbol,
                side=close_side,
                order_type="STOP_MARKET",
                trigger_price=sl_price,
                close_position=True,
                position_side=pos_side,
            )
        return result

    def cancel_order(self, symbol: str, order_id: int) -> dict:
        """Cancel a regular order."""
        return self.client.cancel_order(symbol=symbol.upper(), orderId=order_id)

    def get_open_orders(self, symbol: Optional[str] = None) -> list:
        """List all open orders (including TP/SL conditional orders)."""
        params = {}
        if symbol:
            params["symbol"] = symbol.upper()
        return self.client.get_orders(**params)

    def get_open_conditional_orders(self, symbol: Optional[str] = None) -> list:
        """List open conditional (TP/SL) algo orders."""
        orders = self.get_open_algo_orders(symbol)
        return [
            o for o in orders
            if (o.get("orderType", "") or o.get("type", ""))
            in ("STOP_MARKET", "TAKE_PROFIT_MARKET", "STOP", "TAKE_PROFIT")
        ]

    def get_funding_rate(self, symbol: str) -> dict:
        """获取指定交易对的当前资金费率。

        读取优先级（统一与模拟环境相同的逻辑）：
          1. 共享 DB — 由 WebSocket 实时写入，最新一条即当前费率
          2. WebSocket 内存缓存 — DB 不可用时的快速路径
          3. REST API — 最终兜底，并将结果回写 DB
        """
        sym = symbol.upper()
        now_str = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        # 1. DB (primary — same source as simulated client)
        if self._db is not None:
            try:
                rate = self._db.get_funding_rate_at(sym, now_str)
                if rate is not None:
                    cached = self._ws_manager.get_cached_mark_price(sym) if self._ws_manager else None
                    mark = float(cached.get("markPrice", 0)) if cached else 0.0
                    logger.debug(f"[Futures] get_funding_rate({sym}) → DB")
                    return {
                        "symbol": sym,
                        "funding_rate": rate,
                        "mark_price": mark,
                        "index_price": mark,
                        "next_funding_time": 0,
                        "time": 0,
                    }
            except Exception as e:
                logger.warning(f"[Futures] DB funding rate lookup failed: {e}")

        # 2. WebSocket memory cache
        if self._ws_manager:
            cached = self._ws_manager.get_cached_mark_price(sym)
            if cached:
                logger.debug(f"[Futures] get_funding_rate({sym}) → WebSocket cache")
                return {
                    "symbol": cached.get("symbol", sym),
                    "funding_rate": cached.get("lastFundingRate", 0.0),
                    "mark_price": cached.get("markPrice", 0.0),
                    "index_price": cached.get("indexPrice", 0.0),
                    "next_funding_time": cached.get("nextFundingTime", 0),
                    "time": cached.get("time", 0),
                }

        # 3. REST API fallback — also persist to DB for future reads
        data = self.client.mark_price(symbol=sym)
        funding_rate = float(data.get("lastFundingRate", 0.0))
        next_ft_ms = data.get("nextFundingTime", 0)
        if self._db is not None and next_ft_ms:
            try:
                ft_str = datetime.fromtimestamp(
                    next_ft_ms / 1000, tz=timezone.utc
                ).strftime("%Y-%m-%d %H:%M:%S")
                self._db.upsert_funding_rates(
                    sym,
                    [{
                        "funding_time": ft_str,
                        "funding_rate": funding_rate,
                        "mark_price": float(data.get("markPrice", 0.0)),
                    }],
                )
            except Exception as e:
                logger.warning(f"[Futures] Failed to persist REST funding rate: {e}")

        return {
            "symbol": data.get("symbol", sym),
            "funding_rate": funding_rate,
            "mark_price": float(data.get("markPrice", 0.0)),
            "index_price": float(data.get("indexPrice", 0.0)),
            "next_funding_time": next_ft_ms,
            "time": data.get("time", 0),
        }
