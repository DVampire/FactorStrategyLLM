"""
Binance API - Futures client wrapper (实盘)

与 BinanceFuturesSimulatedClient 接口一致:
- 市场数据（funding rate / OI 等）从 MarketDatabaseManager 读取
- 用户数据（equity / positions / trades）由 UserDatabaseManager 通过
  User Data Stream WebSocket 自动采集
- 仓位、余额等实时状态走 Binance REST API 查询
"""

import os
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.api.binance.market.manager import MarketDatabaseManager
    from src.api.binance.user.manager import UserDatabaseManager

from src.api.binance.types import (
    FuturesOrderWithTPSLRequest,
    OrderSide,
    OrderType,
    PositionSide,
    TPSLMode,
)
from src.logger import logger

try:
    from binance.um_futures import UMFutures
except ImportError:
    UMFutures = None


# ===========================================================================
# Futures client wrapper (实盘)
# ===========================================================================

class BinanceFuturesOnlineClient:
    """Thin wrapper around binance-connector UMFutures client.

    数据层:
      - market_db: MarketDatabaseManager — 读取 funding rate / OI 等市场数据
      - user_db:   UserDatabaseManager   — 通过 User Data Stream WS 自动采集
                   equity / positions / executed_trades
    """

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        market_db: Optional["MarketDatabaseManager"] = None,
        user_db: Optional["UserDatabaseManager"] = None,
    ):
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
        self._api_key = api_key
        self._api_secret = api_secret
        self.market_db: Optional["MarketDatabaseManager"] = market_db
        self.user_db: Optional["UserDatabaseManager"] = user_db

    # ------------------------------------------------------------------
    # WebSocket 生命周期 — 委托给 UserDatabaseManager
    # ------------------------------------------------------------------

    def start_websocket(self, symbols: List[str]):
        """启动 User Data Stream WebSocket（equity / positions / trades 自动采集）。"""
        if self.user_db:
            self.user_db.start_collecting(self._api_key, self._api_secret, symbols=symbols)

    def stop_websocket(self):
        """停止 User Data Stream WebSocket。"""
        if self.user_db:
            self.user_db.stop_collecting()

    # ------------------------------------------------------------------
    # 账户 / 余额 / 仓位（优先 user_db，REST 兜底）
    # ------------------------------------------------------------------

    def get_account_info(self) -> dict:
        """Return full futures account information (REST)."""
        return self.client.account()

    def get_balance(self) -> list:
        """Return futures account balances.

        优先从 user_db 读取最新权益快照（WS + REST poll 持续更新），
        user_db 无数据时 fallback 到 REST。
        """
        if self.user_db:
            try:
                latest = self.user_db.equity.get_current()
                if latest:
                    bal = latest.get("balance_usdt", 0)
                    equity = latest.get("equity", 0)
                    unrealized = latest.get("unrealized_pnl", 0)
                    return [{
                        "asset": "USDT",
                        "balance": str(round(bal, 4)),
                        "availableBalance": str(round(equity, 4)),
                        "crossWalletBalance": str(round(bal, 4)),
                        "crossUnPnl": str(round(unrealized, 4)),
                    }]
            except Exception as e:
                logger.debug("[Futures] get_balance from user_db failed: %s", e)
        return self.client.balance()

    def get_positions(self) -> list:
        """Return active positions.

        优先从 user_db 读取最新仓位快照（含 leverage, mark_price, liq_price），
        user_db 无数据时 fallback 到 REST。
        """
        if self.user_db:
            try:
                rows = self.user_db.positions.get_current()
                if rows:
                    active = []
                    for r in rows:
                        size = float(r.get("size", 0))
                        if size == 0:
                            continue
                        mark = float(r.get("mark_price", 0))
                        entry = float(r.get("entry_price", 0))
                        lev = int(r.get("leverage", 1))
                        notional = abs(size) * mark if mark > 0 else abs(size) * entry
                        active.append({
                            "symbol": r.get("symbol", ""),
                            "positionAmt": str(size),
                            "entryPrice": str(entry),
                            "breakEvenPrice": str(r.get("break_even_price", 0)),
                            "markPrice": str(mark),
                            "unRealizedProfit": str(r.get("pnl", 0)),
                            "liquidationPrice": str(r.get("liq_price", 0)),
                            "leverage": str(lev),
                            "marginType": r.get("margin_type", "cross"),
                            "notional": str(round(notional, 4)),
                            "initialMargin": str(round(notional / lev, 4)) if lev > 0 else "0",
                            "positionInitialMargin": str(round(notional / lev, 4)) if lev > 0 else "0",
                            "positionSide": "BOTH",
                        })
                    if active:
                        return active
            except Exception as e:
                logger.debug("[Futures] get_positions from user_db failed: %s", e)
        # Fallback to REST
        try:
            positions = self.client.get_position_risk()
            return [p for p in positions if float(p.get("positionAmt", 0)) != 0]
        except Exception as e:
            logger.warning("[Futures] get_position_risk failed: %s", e)
            account = self.client.account()
            return [
                p for p in account.get("positions", [])
                if float(p.get("positionAmt", 0)) != 0
            ]

    def get_leverage(self, symbol: str) -> dict:
        """Return current leverage and margin type for a symbol.

        优先从 user_db 最新仓位读取，fallback 到 account() REST。
        """
        sym = symbol.upper()
        if self.user_db:
            try:
                rows = self.user_db.positions.get_current(sym)
                if rows:
                    r = rows[0]
                    return {
                        "symbol": sym,
                        "leverage": int(float(r.get("leverage", 1))),
                        "marginType": r.get("margin_type", "cross"),
                        "isolated": r.get("margin_type", "").upper() == "ISOLATED",
                    }
            except Exception as e:
                logger.debug("[Futures] get_leverage from user_db failed: %s", e)
        # REST fallback: account() positions 包含所有 symbol 的 leverage
        try:
            account = self.client.account()
            for p in account.get("positions", []):
                if p.get("symbol") == sym:
                    return {
                        "symbol": sym,
                        "leverage": int(float(p.get("leverage", "1"))),
                        "marginType": "isolated" if p.get("isolated") else "cross",
                        "isolated": bool(p.get("isolated", False)),
                    }
        except Exception as e:
            logger.warning("[Futures] get_leverage REST failed: %s", e)
        return {"symbol": sym, "leverage": 1, "marginType": "cross"}

    def _apply_leverage(self, symbol: str, leverage: int) -> dict:
        """Set leverage for a symbol via Binance REST API."""
        try:
            return self.client.change_leverage(symbol=symbol.upper(), leverage=leverage)
        except Exception as e:
            if "No need to change" in str(e):
                return {"symbol": symbol.upper(), "leverage": leverage}
            raise

    def _apply_margin_type(self, symbol: str, margin_type: str) -> dict:
        """Set margin type via Binance REST API."""
        try:
            return self.client.change_margin_type(
                symbol=symbol.upper(), marginType=margin_type.upper()
            )
        except Exception as e:
            msg = str(e)
            if "No need to change" in msg or "4046" in msg or "4067" in msg:
                return {"symbol": symbol.upper(), "marginType": margin_type.upper()}
            logger.warning("[Futures] _apply_margin_type failed: %s", e)
            return {"symbol": symbol.upper(), "marginType": margin_type.upper()}

    # ------------------------------------------------------------------
    # Algo (conditional) order helpers
    # ------------------------------------------------------------------

    def _algo_request(self, method: str, path: str, params: dict) -> dict:
        return self.client.sign_request(method, path, params)

    def place_conditional_order(
        self,
        symbol: str,
        side: str,
        order_type: str,
        stop_price: float,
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
            "triggerPrice": stop_price,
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
        if isinstance(resp, list):
            return resp
        if isinstance(resp, dict):
            return resp.get("orders", [])
        return []

    # ------------------------------------------------------------------
    # TP/SL 价格解析（与 SimulatedClient 完全一致）
    # ------------------------------------------------------------------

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
            leverage = req.leverage or self.get_leverage(req.symbol).get("leverage") or 1
            if req.take_profit is not None:
                roi = req.take_profit / 100.0
                if is_long:
                    tp_price = entry_price * (1 + roi / leverage)
                else:
                    tp_price = entry_price * (1 - roi / leverage)
            if req.stop_loss is not None:
                roi = req.stop_loss / 100.0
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
        """Cancel all open algo TP/SL orders for *symbol* on the given *side*."""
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
                        logger.info("[Futures] Cancelled old algo TP/SL %s (%s %s)",
                                    algo_id, order_type, order_side)
                    except Exception as e:
                        logger.warning("[Futures] Failed to cancel algo %s: %s", algo_id, e)
        except Exception as e:
            logger.warning("[Futures] Failed to query open algo orders: %s", e)
        return cancelled

    # ------------------------------------------------------------------
    # 下单 + TP/SL
    # ------------------------------------------------------------------

    def place_order_with_tpsl(self, req: FuturesOrderWithTPSLRequest) -> dict:
        """Place a main order + optional TP / SL algo orders in one call.

        If req.leverage / req.margin_type is set, they are applied before placing the order
        (only for non-reduce orders).
        """
        is_reduce = req.reduce_only is True
        if not is_reduce:
            if req.margin_type is not None:
                self._apply_margin_type(req.symbol, req.margin_type)
            if req.leverage is not None:
                self._apply_leverage(req.symbol, req.leverage)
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
            fills = main_order.get("fills") or []
            if fills:
                total_qty = sum(float(f.get("qty", 0)) for f in fills)
                total_cost = sum(float(f.get("price", 0)) * float(f.get("qty", 0)) for f in fills)
                if total_qty > 0:
                    entry_price = total_cost / total_qty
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
                stop_price=tp_price,
                close_position=True,
                position_side=pos_side,
            )
        if sl_price is not None:
            result["sl_order"] = self.place_conditional_order(
                symbol=req.symbol,
                side=close_side,
                order_type="STOP_MARKET",
                stop_price=sl_price,
                close_position=True,
                position_side=pos_side,
            )
        return result

    # ------------------------------------------------------------------
    # 订单管理
    # ------------------------------------------------------------------

    def cancel_order(self, symbol: str, order_id: int) -> dict:
        """Cancel a regular order."""
        return self.client.cancel_order(symbol=symbol.upper(), orderId=order_id)

    def get_open_orders(self, symbol: Optional[str] = None) -> list:
        """List all open orders."""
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

    # ------------------------------------------------------------------
    # 通用市场数据接口（与 SimulatedClient 一致）
    # ------------------------------------------------------------------

    def get_market_data(self, symbol: str, window: int = 1) -> list:
        """从 market_db 查询最近 window 分钟的 enriched bars。"""
        sym = symbol.upper()
        if self.market_db is not None:
            try:
                return self.market_db.query_latest(sym, window=window)
            except Exception as e:
                logger.warning("[Futures] get_market_data failed: %s", e)
        return []
