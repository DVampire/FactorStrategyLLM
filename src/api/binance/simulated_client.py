"""
Binance API - Simulated (Paper) Futures client for backtesting

与 BinanceFuturesClient 接口完全一致，用于历史回测：
- OHLCV 从 database 读取（由回测引擎通过 set_current_bar 注入）
- 仓位、余额、PnL 由本 client 内部维护
- 订单成交、TP/SL 均按当前 bar 价格模拟
"""

import threading
from typing import Dict, List, Optional

from src.api.binance.database import OHLCVDatabase
from src.api.binance.models import (
    FuturesOrderWithTPSLRequest,
    OrderSide,
    TPSLMode,
)
from src.logger import logger


# ===========================================================================
# Binance Futures Simulated Client (与 BinanceFuturesOnlineClient 接口一致)
# ===========================================================================

class BinanceFuturesSimulatedClient:
    """永续合约模拟 Client，用于历史回测。

    接口与 BinanceFuturesOnlineClient 完全一致。OHLCV 由回测引擎通过 set_current_bar
    注入（通常从 db.query_range 读取），仓位、PnL 由本 client 内部维护。
    """

    def __init__(
        self,
        db: OHLCVDatabase,
        initial_balance_usdt: float = 10000.0,
        symbols: Optional[List[str]] = None,
        fee_rate: float = 0.0004,
        default_funding_rate: float = 0.0001,
    ):
        """default_funding_rate: 资金费率默认值，对应 Binance 典型 0.01%（无历史数据时使用）。"""
        self.db = db
        self._balance_usdt = initial_balance_usdt
        self._symbols = [s.upper() for s in (symbols or ["BTCUSDT"])]
        self._fee_rate = fee_rate
        self._default_funding_rate = default_funding_rate
        self._lock = threading.Lock()

        # 仓位: symbol -> {positionAmt, entryPrice, leverage, marginType, ...}
        self._positions: Dict[str, dict] = {}
        # 杠杆与保证金类型
        self._leverage: Dict[str, int] = {}
        self._margin_type: Dict[str, str] = {}
        # 当前 bar 缓存: symbol -> {timestamp, open, high, low, close, volume}
        self._current_bars: Dict[str, dict] = {}
        self._current_timestamp: Optional[str] = None
        # 待执行的 TP/SL algo 订单
        self._pending_algo_orders: List[dict] = []
        self._algo_id_counter = 1
        self._order_id_counter = 1
        # 手续费累计
        self._total_fee = 0.0
        # 已实现盈亏累计
        self._realized_pnl = 0.0

    # -------------------------------------------------------------------------
    # 回测专用接口（BinanceFuturesClient 无）
    # -------------------------------------------------------------------------

    def set_current_bar(self, symbol: str, bar: dict):
        """设置当前 bar，用于 get_funding_rate、订单成交价等。"""
        sym = symbol.upper()
        with self._lock:
            self._current_bars[sym] = dict(bar)
            self._current_timestamp = bar.get("timestamp", self._current_timestamp)

    def set_current_timestamp(self, ts: str):
        """设置当前回测时间戳。"""
        with self._lock:
            self._current_timestamp = ts

    def process_bar(self, symbol: str, bar: dict) -> List[dict]:
        """处理新 bar：检查 TP/SL 是否触发（SL 优先），若触发则平仓。返回本 bar 内成交的订单列表。"""
        sym = symbol.upper()
        self.set_current_bar(symbol, bar)
        high = float(bar.get("high", 0))
        low = float(bar.get("low", 0))

        filled: List[dict] = []
        with self._lock:
            pos = self._positions.get(sym)
            if not pos:
                return filled

            amt = float(pos.get("positionAmt", 0))
            if amt == 0:
                return filled

            entry = float(pos.get("entryPrice", 0))
            is_long = amt > 0
            triggered_algo_idx: Optional[int] = None
            sl_candidates: List[tuple] = []
            tp_candidates: List[tuple] = []

            for i, algo in enumerate(self._pending_algo_orders):
                if algo.get("symbol", "").upper() != sym:
                    continue
                trigger = float(algo.get("stopPrice", 0))
                order_type = algo.get("type", "")

                if order_type == "STOP_MARKET":
                    if (is_long and low <= trigger) or (not is_long and high >= trigger):
                        sl_candidates.append((i, algo))
                elif order_type == "TAKE_PROFIT_MARKET":
                    if (is_long and high >= trigger) or (not is_long and low <= trigger):
                        tp_candidates.append((i, algo))

            if sl_candidates:
                triggered_algo_idx = sl_candidates[0][0]
            elif tp_candidates:
                triggered_algo_idx = tp_candidates[0][0]

            if triggered_algo_idx is not None:
                algo = self._pending_algo_orders[triggered_algo_idx]
                fill_price = float(algo.get("stopPrice", 0))
                qty = abs(amt)
                fee = qty * fill_price * self._fee_rate
                pnl = (fill_price - entry) * amt if is_long else (entry - fill_price) * abs(amt)

                self._balance_usdt += pnl - fee
                self._total_fee += fee
                self._realized_pnl += pnl
                self._positions[sym] = {
                    "symbol": sym,
                    "positionAmt": 0,
                    "entryPrice": 0,
                    "markPrice": fill_price,
                    "unRealizedProfit": 0,
                    "leverage": pos.get("leverage", "1"),
                    "marginType": pos.get("marginType", "cross"),
                    "positionSide": algo.get("positionSide", "BOTH"),
                }

                filled.append({
                    "orderId": algo.get("orderId"),
                    "symbol": sym,
                    "side": "SELL" if is_long else "BUY",
                    "type": algo.get("type", ""),
                    "avgPrice": fill_price,
                    "executedQty": qty,
                    "realizedPnl": pnl,
                    "fee": fee,
                })
                self._pending_algo_orders.pop(triggered_algo_idx)

        return filled

    def reset(self, initial_balance_usdt: Optional[float] = None):
        """重置回测状态。"""
        with self._lock:
            self._balance_usdt = initial_balance_usdt or self._balance_usdt
            self._positions.clear()
            self._pending_algo_orders.clear()
            self._current_bars.clear()
            self._total_fee = 0.0
            self._realized_pnl = 0.0

    # -------------------------------------------------------------------------
    # 与 BinanceFuturesOnlineClient 完全一致的接口
    # -------------------------------------------------------------------------

    def start_websocket(self, symbols: List[str]):
        """模拟 client 无 WebSocket，空实现。"""
        pass

    def stop_websocket(self):
        """空实现。"""
        pass

    def get_account_info(self) -> dict:
        """返回模拟账户信息（Binance 格式）。"""
        with self._lock:
            used = 0.0
            for p in self._positions.values():
                amt = float(p.get("positionAmt", 0))
                if amt != 0:
                    lev = max(1, int(p.get("leverage", 1)))
                    notional = abs(amt) * float(p.get("entryPrice", 0))
                    used += notional / lev
            avail = max(0, self._balance_usdt - used)
            return {
                "totalWalletBalance": self._balance_usdt,
                "availableBalance": avail,
                "totalUnrealizedProfit": sum(
                    float(p.get("unRealizedProfit", 0)) for p in self._positions.values()
                ),
                "positions": list(self._positions.values()),
            }

    def get_balance(self) -> list:
        """返回余额列表（Binance 格式）。"""
        with self._lock:
            used = 0.0
            for p in self._positions.values():
                amt = float(p.get("positionAmt", 0))
                if amt != 0:
                    lev = max(1, int(p.get("leverage", 1)))
                    notional = abs(amt) * float(p.get("entryPrice", 0))
                    used += notional / lev
            avail = max(0, self._balance_usdt - used)
            return [{
                "asset": "USDT",
                "balance": str(self._balance_usdt),
                "availableBalance": str(avail),
                "crossWalletBalance": str(self._balance_usdt),
            }]

    def get_positions(self) -> list:
        """返回有仓位的列表（Binance 格式）。"""
        with self._lock:
            active = [
                dict(p) for p in self._positions.values()
                if float(p.get("positionAmt", 0)) != 0
            ]
        for p in active:
            if "leverage" not in p or not p["leverage"]:
                p["leverage"] = "1"
        return active

    def get_leverage(self, symbol: str) -> dict:
        """返回杠杆与保证金类型。"""
        sym = symbol.upper()
        with self._lock:
            lev = self._leverage.get(sym, 1)
            mt = self._margin_type.get(sym, "cross")
            pos = self._positions.get(sym)
            if pos and float(pos.get("positionAmt", 0)) != 0:
                lev = int(pos.get("leverage", lev))
        return {
            "symbol": sym,
            "leverage": lev,
            "marginType": mt,
            "isolated": mt.lower() == "isolated",
        }

    def set_leverage(self, symbol: str, leverage: int) -> dict:
        """设置杠杆。"""
        sym = symbol.upper()
        with self._lock:
            self._leverage[sym] = leverage
        return {"symbol": sym, "leverage": leverage}

    def set_margin_type(self, symbol: str, margin_type: str) -> dict:
        """设置保证金类型。"""
        sym = symbol.upper()
        with self._lock:
            self._margin_type[sym] = margin_type.upper()
        return {"symbol": sym, "marginType": margin_type.upper()}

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
        """下模拟 TP/SL 条件订单。"""
        sym = symbol.upper()
        with self._lock:
            oid = self._algo_id_counter
            self._algo_id_counter += 1
            qty = quantity
            if close_position:
                pos = self._positions.get(sym, {})
                qty = abs(float(pos.get("positionAmt", 0)))
            algo = {
                "orderId": oid,
                "symbol": sym,
                "side": side,
                "type": order_type,
                "stopPrice": stop_price,
                "positionSide": position_side,
                "quantity": qty,
                "status": "NEW",
                "closePosition": close_position,
            }
            self._pending_algo_orders.append(algo)
        return {"orderId": oid, "symbol": sym}

    def _resolve_tp_sl_prices(
        self,
        req: FuturesOrderWithTPSLRequest,
        entry_price: float,
    ) -> tuple:
        """与 BinanceFuturesOnlineClient 相同的 TP/SL 价格解析逻辑。"""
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
        """取消同方向的 TP/SL。"""
        sym = symbol.upper()
        cancelled: List[dict] = []
        with self._lock:
            to_remove = []
            for i, algo in enumerate(self._pending_algo_orders):
                if algo.get("symbol", "").upper() != sym:
                    continue
                algo_side = algo.get("side", "")
                order_type = algo.get("orderType", "") or algo.get("type", "")
                if (
                    algo_side == side
                    and order_type in ("STOP_MARKET", "TAKE_PROFIT_MARKET", "STOP", "TAKE_PROFIT")
                ):
                    cancelled.append({"orderId": algo.get("orderId")})
                    to_remove.append(i)
            for i in reversed(to_remove):
                self._pending_algo_orders.pop(i)
        return cancelled

    def place_order_with_tpsl(self, req: FuturesOrderWithTPSLRequest) -> dict:
        """下主单 + 可选 TP/SL，模拟成交。"""
        sym = req.symbol.upper()
        is_reduce = req.reduce_only is True

        if is_reduce:
            cancelled = self._cancel_existing_tpsl(req.symbol, req.side.value)
        else:
            cancelled = (
                self._cancel_existing_tpsl(req.symbol, "BUY")
                + self._cancel_existing_tpsl(req.symbol, "SELL")
            )

        with self._lock:
            fill_price = 0.0
            bar = self._current_bars.get(sym)
            if bar:
                fill_price = float(bar.get("close", 0))
                if fill_price <= 0:
                    fill_price = float(bar.get("open", 0))
            if fill_price <= 0:
                logger.warning("[SimFutures] No current bar set for %s, fill price=0", sym)

        main_order: dict = {
            "orderId": self._order_id_counter,
            "symbol": sym,
            "side": req.side.value,
            "type": req.order_type.value,
            "avgPrice": str(fill_price),
            "executedQty": str(req.quantity),
            "status": "FILLED",
        }

        with self._lock:
            self._order_id_counter += 1

            qty_signed = req.quantity if req.side == OrderSide.BUY else -req.quantity
            fee = req.quantity * fill_price * self._fee_rate
            self._total_fee += fee
            self._balance_usdt -= fee

            pos = self._positions.get(sym, {
                "symbol": sym,
                "positionAmt": 0,
                "entryPrice": 0,
                "unRealizedProfit": 0,
                "leverage": str(self._leverage.get(sym, 1)),
                "marginType": self._margin_type.get(sym, "cross"),
            })

            old_amt = float(pos.get("positionAmt", 0))
            old_entry = float(pos.get("entryPrice", 0))

            if is_reduce:
                reduce_amt = min(req.quantity, abs(old_amt)) * (1 if old_amt > 0 else -1)
                pnl = (fill_price - old_entry) * reduce_amt if old_amt > 0 else (old_entry - fill_price) * abs(reduce_amt)
                self._balance_usdt += pnl
                self._realized_pnl += pnl
                new_amt = old_amt - reduce_amt if old_amt > 0 else old_amt + abs(reduce_amt)
                new_entry = old_entry if new_amt != 0 else 0
            else:
                new_amt = old_amt + qty_signed
                if old_amt == 0:
                    new_entry = fill_price
                elif (old_amt > 0) == (new_amt > 0):
                    new_entry = (old_entry * old_amt + fill_price * qty_signed) / new_amt
                else:
                    closed_amt = old_amt if old_amt > 0 else -old_amt
                    pnl = (fill_price - old_entry) * old_amt if old_amt > 0 else (old_entry - fill_price) * abs(old_amt)
                    self._balance_usdt += pnl
                    self._realized_pnl += pnl
                    new_entry = fill_price if new_amt != 0 else 0

            pos["positionAmt"] = new_amt
            pos["entryPrice"] = new_entry
            pos["markPrice"] = fill_price
            pos["unRealizedProfit"] = 0
            self._positions[sym] = pos

        result: dict = {
            "main_order": main_order,
            "tp_order": None,
            "sl_order": None,
            "cancelled_old_orders": cancelled,
            "entry_price": fill_price,
            "tp_trigger_price": None,
            "sl_trigger_price": None,
            "tp_sl_mode": req.tp_sl_mode.value,
            "reduce_only": is_reduce,
        }

        if is_reduce:
            return result

        entry_price = fill_price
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

    def cancel_order(self, symbol: str, order_id: int) -> dict:
        """模拟取消订单（无挂单时返回成功）。"""
        return {"orderId": order_id, "symbol": symbol.upper()}

    def cancel_order(self, symbol: str, order_id: int) -> dict:
        """取消订单（含 TP/SL 条件订单）。"""
        sym = symbol.upper()
        with self._lock:
            for i, algo in enumerate(self._pending_algo_orders):
                if algo.get("orderId") == order_id and algo.get("symbol", "").upper() == sym:
                    self._pending_algo_orders.pop(i)
                    break
        return {"orderId": order_id, "symbol": sym}

    def get_open_orders(self, symbol: Optional[str] = None) -> list:
        """返回所有待执行订单（含 TP/SL 条件订单）。"""
        with self._lock:
            orders = [dict(a) for a in self._pending_algo_orders]
        if symbol:
            sym = symbol.upper()
            orders = [o for o in orders if o.get("symbol", "").upper() == sym]
        return orders

    def get_open_conditional_orders(self, symbol: Optional[str] = None) -> list:
        """返回待执行的 TP/SL 条件订单。"""
        all_orders = self.get_open_orders(symbol)
        return [
            o for o in all_orders
            if o.get("type", "") in ("STOP_MARKET", "TAKE_PROFIT_MARKET", "STOP", "TAKE_PROFIT")
        ]

    def get_funding_rate(self, symbol: str) -> dict:
        """返回资金费率。mark_price 取自当前 bar；funding_rate 优先用 bar 中的 funding_rate/lastFundingRate，否则用 default_funding_rate（0.01%）。"""
        sym = symbol.upper()
        with self._lock:
            bar = self._current_bars.get(sym)
            mark = float(bar.get("close", 0)) if bar else 0
            rate = self._default_funding_rate
            if bar:
                rate = float(
                    bar.get("funding_rate") or bar.get("lastFundingRate") or rate
                )
        return {
            "symbol": sym,
            "funding_rate": rate,
            "mark_price": mark,
            "index_price": mark,
            "next_funding_time": 0,
            "time": 0,
        }

    # -------------------------------------------------------------------------
    # 回测统计
    # -------------------------------------------------------------------------

    def get_simulated_stats(self) -> dict:
        """返回模拟交易统计（回测用）。"""
        with self._lock:
            return {
                "balance_usdt": self._balance_usdt,
                "realized_pnl": self._realized_pnl,
                "total_fee": self._total_fee,
                "net_pnl": self._realized_pnl - self._total_fee,
            }
