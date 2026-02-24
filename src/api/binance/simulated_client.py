"""
Binance API - Simulated (Paper) Futures client for backtesting

与 BinanceFuturesOnlineClient 接口完全一致，用于历史回测：
- 市场数据（funding rate / OI）从 MarketDatabaseManager 读取
- 仓位、余额、PnL 由本 client 内部维护
- 订单成交、TP/SL 均按当前 bar 价格模拟
- 带强制平仓 (liquidation) 机制，防止余额为负
- 当提供 UserDatabaseManager 时，自动同步 trades / equity / positions
"""

import threading
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from src.api.binance.market.manager import MarketDatabaseManager
    from src.api.binance.user.manager import UserDatabaseManager

from src.api.binance.types import (
    FuturesOrderWithTPSLRequest,
    OrderSide,
    TPSLMode,
)
from src.logger import logger


# Binance USDT-M BTC maintenance margin tiers (simplified flat rate).
# Real Binance uses position-notional tiers; we use Tier-1 rate for small accounts.
#   Tier 1 (notional < 50 BTC / ~$3.35M): 0.50%
#   Tier 2 (50-250 BTC):                  0.65%
#   ...
#   Tier 10 (>2500 BTC):                  4.0%
# Strategy backtest uses ~$3k notional → Tier 1 → 0.5%.
_MAINTENANCE_MARGIN_RATE = 0.005  # 0.5% — Binance Tier 1 BTC (notional < $3.35M)
_LIQUIDATION_FEE_RATE    = 0.005  # 0.5% — Binance insurance fund fee on liquidation


# ===========================================================================
# Binance Futures Simulated Client (与 BinanceFuturesOnlineClient 接口一致)
# ===========================================================================

class BinanceFuturesSimulatedClient:
    """永续合约模拟 Client，用于历史回测。

    接口与 BinanceFuturesOnlineClient 完全一致。OHLCV 由回测引擎通过 set_current_bar
    注入（通常从 MarketDatabaseManager.query_range 读取），仓位、PnL 由本 client
    内部维护。

    数据层:
      - market_db: MarketDatabaseManager — 读取 funding rate / OI 等市场数据
      - user_db:   UserDatabaseManager   — 自动同步 trades / equity / positions
                   （可选，为 None 时不同步）

    风控机制:
      - 下单前检查可用保证金是否足够
      - 每 bar 更新 mark price 和 unrealized PnL
      - 当保证金率不足时强制平仓 (liquidation)，防止余额为负
    """

    def __init__(
        self,
        market_db: "MarketDatabaseManager",
        initial_balance_usdt: float = 10000.0,
        symbols: Optional[List[str]] = None,
        fee_rate: float = 0.0004,
        default_funding_rate: float = 0.0001,
        slippage_bps_market: float = 0.0,
        slippage_bps_conditional: float = 0.0,
        user_db: Optional["UserDatabaseManager"] = None,
    ):
        """
        Args:
            market_db: 市场数据管理器，用于查询 funding rate / OI 等。
            user_db: 用户数据管理器（可选）。提供后自动同步 trades / equity / positions。
            default_funding_rate: 资金费率默认值，对应 Binance 典型 0.01%（无历史数据时使用）。
        """
        self.market_db = market_db
        self.user_db = user_db
        self._initial_balance = initial_balance_usdt
        self._balance_usdt = initial_balance_usdt
        self._symbols = [s.upper() for s in (symbols or ["BTCUSDT"])]
        self._fee_rate = fee_rate
        self._default_funding_rate = default_funding_rate
        self._slippage_bps_market = float(slippage_bps_market or 0.0)
        self._slippage_bps_conditional = float(slippage_bps_conditional or 0.0)
        self._lock = threading.Lock()

        # 仓位: symbol -> {positionAmt, entryPrice, leverage, marginType, markPrice, ...}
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
        # 资金费率结算累计（可能为负：支付；可能为正：收取）
        self._funding_pnl = 0.0
        # 资金费率结算去重：每个 symbol 记录最近一次已结算 funding_time
        # (UTC '%Y-%m-%d %H:%M:%S'，对应 00:00/08:00/16:00)
        self._last_funding_time: Dict[str, str] = {}
        # 强平次数
        self._liquidation_count = 0

    # -------------------------------------------------------------------------
    # Funding & slippage helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _parse_ts_utc(ts: Optional[str]) -> Optional[datetime]:
        if not ts:
            return None
        try:
            # Backtest bars use "%Y-%m-%d %H:%M:%S" in UTC
            return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        except Exception:
            try:
                return datetime.fromisoformat(ts).astimezone(timezone.utc)
            except Exception:
                return None

    @staticmethod
    def _funding_slot_start(dt: datetime) -> datetime:
        """Binance funding times: 00:00/08:00/16:00 UTC. Return current slot start <= dt."""
        hour = (dt.hour // 8) * 8
        return dt.replace(hour=hour, minute=0, second=0, microsecond=0)

    def _apply_slippage(self, side: str, price: float, bps: float) -> float:
        if price <= 0 or bps <= 0:
            return price
        m = bps / 10000.0
        if side.upper() == "BUY":
            return price * (1 + m)
        return price * (1 - m)

    def _maybe_settle_funding(self, sym: str, mark_price: float, ts: Optional[str]):
        """Settle funding at Binance settlement timestamps (00/08/16 UTC).

        Only settle when the current bar timestamp is a settlement time, and
        only if the position was opened strictly before the settlement time.
        """
        dt = self._parse_ts_utc(ts)
        if dt is None:
            return
        if not (dt.minute == 0 and dt.second == 0 and dt.hour in (0, 8, 16)):
            return

        funding_time_key = dt.strftime("%Y-%m-%d %H:%M:%S")
        if self._last_funding_time.get(sym) == funding_time_key:
            return

        pos = self._positions.get(sym)
        amt = float(pos.get("positionAmt", 0)) if pos else 0.0
        if amt == 0 or mark_price <= 0:
            self._last_funding_time[sym] = funding_time_key
            return

        open_ts = pos.get("openTime") if pos else None
        open_dt = self._parse_ts_utc(open_ts) if open_ts else None
        if open_dt is not None and open_dt >= dt:
            self._last_funding_time[sym] = funding_time_key
            return

        rate = self._default_funding_rate
        try:
            db_rate = self.market_db.get_funding_rate_at(sym, funding_time_key)
            if db_rate is not None:
                rate = float(db_rate)
        except Exception:
            pass

        notional = abs(amt) * mark_price
        sign = 1.0 if amt > 0 else -1.0
        funding_pnl = -notional * rate * sign

        self._balance_usdt += funding_pnl
        self._funding_pnl += funding_pnl
        self._last_funding_time[sym] = funding_time_key

    # -------------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------------

    def _compute_unrealized_pnl(self, pos: dict, mark_price: float) -> float:
        """计算单个仓位的未实现盈亏。"""
        amt = float(pos.get("positionAmt", 0))
        entry = float(pos.get("entryPrice", 0))
        if amt == 0 or entry == 0 or mark_price == 0:
            return 0.0
        if amt > 0:
            return (mark_price - entry) * amt
        else:
            return (entry - mark_price) * abs(amt)

    def _compute_initial_margin(self, pos: dict) -> float:
        """计算仓位的初始保证金 (名义价值 / 杠杆)。"""
        amt = float(pos.get("positionAmt", 0))
        if amt == 0:
            return 0.0
        entry = float(pos.get("entryPrice", 0))
        lev = max(1, int(pos.get("leverage", 1)))
        return abs(amt) * entry / lev

    def _compute_maintenance_margin(self, pos: dict, mark_price: float) -> float:
        """计算维持保证金。"""
        amt = float(pos.get("positionAmt", 0))
        if amt == 0:
            return 0.0
        notional = abs(amt) * mark_price
        return notional * _MAINTENANCE_MARGIN_RATE

    def _compute_liq_price(self, pos: dict) -> float:
        """估算强平价格 (simplified)。
        Real Binance uses wallet balance, but here we use per-position approximation.
        """
        amt = float(pos.get("positionAmt", 0))
        entry = float(pos.get("entryPrice", 0))
        lev = max(1, int(pos.get("leverage", 1)))
        if amt == 0 or entry == 0:
            return 0.0
        margin_per_unit = entry / lev
        if amt > 0:
            return max(0, entry - margin_per_unit * (1 - _MAINTENANCE_MARGIN_RATE))
        else:
            return entry + margin_per_unit * (1 - _MAINTENANCE_MARGIN_RATE)

    def _update_position_marks(self):
        """根据当前 bar 更新所有仓位的 markPrice / unRealizedProfit / liq_price。
        必须在持有 _lock 时调用。
        """
        for sym, pos in self._positions.items():
            amt = float(pos.get("positionAmt", 0))
            if amt == 0:
                pos["unRealizedProfit"] = 0
                continue
            bar = self._current_bars.get(sym)
            if not bar:
                continue
            mark = float(bar.get("close", 0))
            if mark <= 0:
                continue
            pos["markPrice"] = mark
            pos["unRealizedProfit"] = self._compute_unrealized_pnl(pos, mark)
            pos["liquidationPrice"] = self._compute_liq_price(pos)

    def _get_total_unrealized_pnl(self) -> float:
        """计算所有仓位未实现盈亏总和。必须在持有 _lock 时调用。"""
        total = 0.0
        for sym, pos in self._positions.items():
            amt = float(pos.get("positionAmt", 0))
            if amt == 0:
                continue
            bar = self._current_bars.get(sym)
            if not bar:
                continue
            mark = float(bar.get("close", 0))
            if mark > 0:
                total += self._compute_unrealized_pnl(pos, mark)
        return total

    def _get_total_initial_margin(self) -> float:
        """计算所有仓位的初始保证金总和。必须在持有 _lock 时调用。"""
        total = 0.0
        for pos in self._positions.values():
            total += self._compute_initial_margin(pos)
        return total

    def _get_available_balance(self) -> float:
        """可用余额 = 钱包余额 + 未实现盈亏 - 初始保证金。必须在持有 _lock 时调用。"""
        unrealized = self._get_total_unrealized_pnl()
        margin_used = self._get_total_initial_margin()
        return self._balance_usdt + unrealized - margin_used

    def _force_liquidate(self, sym: str, mark_price: float) -> Optional[dict]:
        """强制平仓（模拟 Binance 强平）。必须在持有 _lock 时调用。"""
        pos = self._positions.get(sym)
        if not pos:
            return None
        amt = float(pos.get("positionAmt", 0))
        if amt == 0:
            return None

        entry = float(pos.get("entryPrice", 0))
        is_long = amt > 0
        qty = abs(amt)

        pnl = self._compute_unrealized_pnl(pos, mark_price)
        liq_fee = qty * mark_price * _LIQUIDATION_FEE_RATE
        fee = qty * mark_price * self._fee_rate + liq_fee

        self._balance_usdt += pnl - fee
        if self._balance_usdt < 0:
            self._balance_usdt = 0.0
        self._total_fee += fee
        self._realized_pnl += pnl
        self._liquidation_count += 1

        # Clear position
        self._positions[sym] = {
            "symbol": sym,
            "positionAmt": 0,
            "entryPrice": 0,
            "markPrice": mark_price,
            "unRealizedProfit": 0,
            "leverage": pos.get("leverage", "1"),
            "marginType": pos.get("marginType", "cross"),
            "positionSide": pos.get("positionSide", "BOTH"),
        }

        # Cancel all pending algo orders for this symbol
        self._pending_algo_orders = [
            a for a in self._pending_algo_orders
            if a.get("symbol", "").upper() != sym
        ]

        side_str = "SELL" if is_long else "BUY"
        logger.warning(
            "[SimFutures] LIQUIDATION %s: %s %.4f @ %.2f, PnL=%.2f, Fee=%.4f",
            sym, side_str, qty, mark_price, pnl, fee,
        )

        liq_record = {
            "orderId": -1,
            "symbol": sym,
            "side": side_str,
            "type": "LIQUIDATION",
            "avgPrice": mark_price,
            "executedQty": qty,
            "realizedPnl": pnl,
            "fee": fee,
        }

        self._sync_trade({
            "timestamp": self._current_timestamp,
            "symbol": sym,
            "side": side_str,
            "signal": "CLOSE",
            "order_type": "LIQUIDATION",
            "quantity": qty,
            "price": mark_price,
            "entry_price": entry,
            "exit_price": mark_price,
            "realized_pnl": round(pnl, 4),
            "fee": round(fee, 4),
            "order_id": -1,
            "status": "FILLED",
            "note": "liquidation",
        })

        return liq_record

    # -------------------------------------------------------------------------
    # user_db 自动同步（trades / equity / positions）
    # -------------------------------------------------------------------------

    def _sync_trade(self, record: dict):
        """将成交记录同步到 user_db（静默跳过当 user_db 为 None）。"""
        if self.user_db is None:
            return
        try:
            self.user_db.insert_trade(record)
        except Exception as e:
            logger.debug("[SimFutures] _sync_trade 失败: %s", e)

    def _sync_equity(self, timestamp: Optional[str] = None):
        """将当前权益快照同步到 user_db。必须在持有 _lock 时调用。"""
        if self.user_db is None:
            return
        try:
            self._update_position_marks()
            unrealized = self._get_total_unrealized_pnl()
            wallet = self._balance_usdt
            equity = wallet + unrealized
            ret_pct = round(
                (equity - self._initial_balance) / self._initial_balance * 100
                if self._initial_balance > 0 else 0.0,
                4,
            )
            ts = timestamp or self._current_timestamp
            for sym in self._symbols:
                self.user_db.insert_equity_point({
                    "timestamp": ts,
                    "symbol": sym,
                    "balance_usdt": round(wallet, 4),
                    "equity": round(equity, 4),
                    "initial_equity": self._initial_balance,
                    "return_pct": ret_pct,
                    "unrealized_pnl": round(unrealized, 4),
                })
        except Exception as e:
            logger.debug("[SimFutures] _sync_equity 失败: %s", e)

    def _sync_positions(self, timestamp: Optional[str] = None):
        """将当前仓位快照同步到 user_db。必须在持有 _lock 时调用。"""
        if self.user_db is None:
            return
        try:
            ts = timestamp or self._current_timestamp
            has_open = False
            for sym, pos in self._positions.items():
                size = float(pos.get("positionAmt", 0))
                if size == 0:
                    continue
                has_open = True
                mark = float(pos.get("markPrice", 0) or 0)
                entry_p = float(pos.get("entryPrice", 0) or 0)
                unrealized = float(pos.get("unRealizedProfit", 0) or 0)
                lev_val = max(1, int(pos.get("leverage", 1) or 1))
                notional = abs(size) * mark if mark > 0 else abs(size) * entry_p
                margin = notional / lev_val if lev_val > 0 else 0.0
                roi_pct = round(unrealized / margin * 100, 4) if margin > 0 else 0.0
                self.user_db.insert_position({
                    "timestamp": ts,
                    "symbol": sym,
                    "size": size,
                    "entry_price": entry_p,
                    "break_even_price": entry_p,
                    "mark_price": mark,
                    "liq_price": float(pos.get("liquidationPrice", 0) or 0),
                    "margin": round(margin, 4),
                    "pnl": round(unrealized, 4),
                    "pnl_roi_pct": roi_pct,
                    "leverage": lev_val,
                    "margin_type": pos.get("marginType", "ISOLATED") or "ISOLATED",
                })
            if not has_open:
                for sym in self._symbols:
                    bar = self._current_bars.get(sym)
                    close_p = float(bar.get("close", 0)) if bar else 0.0
                    self.user_db.insert_position({
                        "timestamp": ts,
                        "symbol": sym,
                        "size": 0.0, "entry_price": 0.0, "break_even_price": 0.0,
                        "mark_price": close_p,
                        "liq_price": 0.0, "margin": 0.0,
                        "pnl": 0.0, "pnl_roi_pct": 0.0,
                        "leverage": 1, "margin_type": "ISOLATED",
                    })
        except Exception as e:
            logger.debug("[SimFutures] _sync_positions 失败: %s", e)

    # -------------------------------------------------------------------------
    # 回测专用接口（BinanceFuturesClient 无）
    # -------------------------------------------------------------------------

    def set_current_bar(self, symbol: str, bar: dict):
        """设置当前 bar，用于 get_funding_rate、订单成交价等。"""
        sym = symbol.upper()
        with self._lock:
            self._current_bars[sym] = dict(bar)
            self._current_timestamp = bar.get("timestamp", self._current_timestamp)
            self._update_position_marks()

    def set_current_timestamp(self, ts: str):
        """设置当前回测时间戳。"""
        with self._lock:
            self._current_timestamp = ts

    def process_bar(self, symbol: str, bar: dict) -> List[dict]:
        """处理新 bar:
        1. 更新 mark price
        2. 检查强平条件
        3. 检查 TP/SL 是否触发（SL 优先）

        返回本 bar 内成交的订单列表。
        """
        sym = symbol.upper()
        self.set_current_bar(symbol, bar)
        high = float(bar.get("high", 0))
        low = float(bar.get("low", 0))
        close = float(bar.get("close", 0))

        filled: List[dict] = []
        with self._lock:
            pos = self._positions.get(sym)
            ts = bar.get("timestamp", self._current_timestamp)

            if not pos or float(pos.get("positionAmt", 0)) == 0:
                self._sync_equity(ts)
                self._sync_positions(ts)
                return filled

            amt = float(pos.get("positionAmt", 0))
            entry = float(pos.get("entryPrice", 0))
            is_long = amt > 0
            # Funding settlement (once per 8h slot, best-effort)
            self._maybe_settle_funding(sym, close, ts)

            # ── Step 1: Liquidation check ──
            # Use the worst price in this bar for liquidation check
            worst_price = low if is_long else high
            if worst_price > 0:
                unrealized_at_worst = self._compute_unrealized_pnl(pos, worst_price)
                margin_used = self._compute_initial_margin(pos)
                maint_margin = self._compute_maintenance_margin(pos, worst_price)
                equity_at_worst = self._balance_usdt + unrealized_at_worst

                if equity_at_worst <= maint_margin:
                    liq_result = self._force_liquidate(sym, worst_price)
                    if liq_result:
                        filled.append(liq_result)
                    self._sync_equity(ts)
                    self._sync_positions(ts)
                    return filled

            # ── Step 2: Check TP/SL triggers (SL first) ──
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
                trigger_price = float(algo.get("stopPrice", 0))
                fill_price = trigger_price
                bar_open = float(bar.get("open", 0) or 0)
                order_type_algo = algo.get("type", "")

                if bar_open > 0:
                    if order_type_algo == "STOP_MARKET":
                        # Gap-aware: SL fills at WORSE price if bar opens past trigger
                        # Long SL: triggered when low <= trigger → gap down fills at bar_open
                        # Short SL: triggered when high >= trigger → gap up fills at bar_open
                        if is_long and bar_open < trigger_price:
                            fill_price = bar_open   # gap down → worse for long
                        elif not is_long and bar_open > trigger_price:
                            fill_price = bar_open   # gap up → worse for short

                    elif order_type_algo == "TAKE_PROFIT_MARKET":
                        # Gap-aware: TP fills at BETTER price if bar opens past trigger
                        # Long TP: gap up → bar_open > trigger → better fill
                        # Short TP: gap down → bar_open < trigger → better fill
                        if is_long and bar_open > trigger_price:
                            fill_price = bar_open   # gap up → better for long TP
                        elif not is_long and bar_open < trigger_price:
                            fill_price = bar_open   # gap down → better for short TP

                # Optional slippage on conditional fills (in the closing direction)
                close_side = "SELL" if is_long else "BUY"
                fill_price = self._apply_slippage(close_side, fill_price, self._slippage_bps_conditional)
                qty = abs(amt)
                fee = qty * fill_price * self._fee_rate
                pnl = self._compute_unrealized_pnl(pos, fill_price)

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

                tpsl_fill = {
                    "orderId": algo.get("orderId"),
                    "symbol": sym,
                    "side": "SELL" if is_long else "BUY",
                    "type": algo.get("type", ""),
                    "avgPrice": fill_price,
                    "executedQty": qty,
                    "realizedPnl": pnl,
                    "fee": fee,
                }
                filled.append(tpsl_fill)
                self._pending_algo_orders.pop(triggered_algo_idx)

                # Cancel remaining algo orders for this symbol
                self._pending_algo_orders = [
                    a for a in self._pending_algo_orders
                    if a.get("symbol", "").upper() != sym
                ]

                self._sync_trade({
                    "timestamp": ts,
                    "symbol": sym,
                    "side": "SELL" if is_long else "BUY",
                    "signal": "CLOSE",
                    "order_type": algo.get("type", "STOP_MARKET"),
                    "quantity": qty,
                    "price": fill_price,
                    "entry_price": entry,
                    "exit_price": fill_price,
                    "realized_pnl": round(pnl, 4),
                    "fee": round(fee, 4),
                    "order_id": algo.get("orderId"),
                    "status": "FILLED",
                    "note": f"TP/SL auto-close ({algo.get('type', '')})",
                })

            # 同步权益和仓位快照
            self._sync_equity(ts)
            self._sync_positions(ts)

        return filled

    def reset(self, initial_balance_usdt: Optional[float] = None):
        """重置回测状态（含资金费率结算记录）。"""
        with self._lock:
            self._balance_usdt = initial_balance_usdt if initial_balance_usdt is not None else self._initial_balance
            self._positions.clear()
            self._pending_algo_orders.clear()
            self._current_bars.clear()
            self._total_fee = 0.0
            self._realized_pnl = 0.0
            self._funding_pnl = 0.0
            self._last_funding_time.clear()
            self._liquidation_count = 0
            self._current_timestamp = None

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
            self._update_position_marks()
            unrealized = self._get_total_unrealized_pnl()
            margin_used = self._get_total_initial_margin()
            equity = self._balance_usdt + unrealized
            avail = max(0, equity - margin_used)
            return {
                "totalWalletBalance": round(self._balance_usdt, 4),
                "availableBalance": round(avail, 4),
                "totalUnrealizedProfit": round(unrealized, 4),
                "totalInitialMargin": round(margin_used, 4),
                "totalMaintMargin": round(
                    sum(
                        self._compute_maintenance_margin(
                            p, float(p.get("markPrice", 0))
                        )
                        for p in self._positions.values()
                    ),
                    4,
                ),
                "totalMarginBalance": round(equity, 4),
                "positions": list(self._positions.values()),
            }

    def get_balance(self) -> list:
        """返回余额列表（Binance 格式）。"""
        with self._lock:
            self._update_position_marks()
            unrealized = self._get_total_unrealized_pnl()
            margin_used = self._get_total_initial_margin()
            equity = self._balance_usdt + unrealized
            avail = max(0, equity - margin_used)
            return [{
                "asset": "USDT",
                "balance": str(round(self._balance_usdt, 4)),
                "availableBalance": str(round(avail, 4)),
                "crossWalletBalance": str(round(self._balance_usdt, 4)),
                "crossUnPnl": str(round(unrealized, 4)),
            }]

    def get_positions(self) -> list:
        """返回有仓位的列表（Binance 格式），含实时 PnL。"""
        with self._lock:
            self._update_position_marks()
            active = []
            for p in self._positions.values():
                amt = float(p.get("positionAmt", 0))
                if amt == 0:
                    continue
                d = dict(p)
                if "leverage" not in d or not d["leverage"]:
                    d["leverage"] = "1"
                lev = max(1, int(d.get("leverage", 1)))
                entry = float(d.get("entryPrice", 0))
                mark = float(d.get("markPrice", 0))
                notional = abs(amt) * mark if mark > 0 else abs(amt) * entry
                d["notional"] = str(round(notional, 4))
                d["initialMargin"] = str(round(notional / lev, 4))
                d["positionInitialMargin"] = d["initialMargin"]
                d["maintMargin"] = str(round(notional * _MAINTENANCE_MARGIN_RATE, 4))
                d["breakEvenPrice"] = str(entry)
                active.append(d)
        return active

    def get_leverage(self, symbol: str) -> dict:
        """返回杠杆与保证金类型。"""
        sym = symbol.upper()
        with self._lock:
            lev = self._leverage.get(sym, 1)
            mt = self._margin_type.get(sym, "ISOLATED")
            pos = self._positions.get(sym)
            if pos and float(pos.get("positionAmt", 0)) != 0:
                lev = int(pos.get("leverage", lev))
        return {
            "symbol": sym,
            "leverage": lev,
            "marginType": mt,
            "isolated": mt.lower() == "isolated",
        }

    def _apply_leverage(self, symbol: str, leverage: int) -> dict:
        """设置杠杆（内部调用）。"""
        sym = symbol.upper()
        with self._lock:
            self._leverage[sym] = leverage
        return {"symbol": sym, "leverage": leverage}

    def _apply_margin_type(self, symbol: str, margin_type: str) -> dict:
        """设置保证金类型（内部调用）。"""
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
        """下主单 + 可选 TP/SL，模拟成交。

        If req.leverage / req.margin_type is set, they are applied before placing the order
        (only for non-reduce orders).
        """
        sym = req.symbol.upper()
        is_reduce = req.reduce_only is True
        if not is_reduce:
            if req.margin_type is not None:
                self._apply_margin_type(req.symbol, req.margin_type)
            if req.leverage is not None:
                self._apply_leverage(req.symbol, req.leverage)
        # NOTE: TP/SL 取消放在 margin check 之后（Step 3），防止 reject 时丢失保护。
        # ── Step 1 + 2: 读取价格 + margin check ──
        with self._lock:
            fill_price = 0.0
            bar = self._current_bars.get(sym)
            if bar:
                fill_price = float(bar.get("close", 0))
                if fill_price <= 0:
                    fill_price = float(bar.get("open", 0))
            if fill_price <= 0:
                logger.warning("[SimFutures] No current bar set for %s, fill price=0", sym)

            # Apply market-order slippage here (inside lock, before margin check)
            if fill_price > 0 and self._slippage_bps_market > 0:
                fill_price = self._apply_slippage(req.side.value, fill_price, self._slippage_bps_market)

            # ── Margin check (only for non-reduce orders) ──
            if not is_reduce and fill_price > 0:
                # NOTE: 反向下单可能包含“平旧仓 + 反向开新仓”，此时真正新增的保证金需求
                # 只来自净新增方向的仓位部分（remaining），而不是整笔 req.quantity。
                pos0 = self._positions.get(sym)
                old_amt0 = float(pos0.get("positionAmt", 0)) if pos0 else 0.0
                old_side0 = 1 if old_amt0 > 0 else (-1 if old_amt0 < 0 else 0)
                new_side0 = 1 if req.side == OrderSide.BUY else -1
                lev = max(1, self._leverage.get(sym, 1))
                if old_side0 != 0 and old_side0 != new_side0:
                    remaining = max(req.quantity - abs(old_amt0), 0.0)
                    required_margin = remaining * fill_price / lev
                else:
                    required_margin = req.quantity * fill_price / lev
                fee_est = req.quantity * fill_price * self._fee_rate
                available = self._get_available_balance()

                if available < required_margin + fee_est:
                    logger.warning(
                        "[SimFutures] Insufficient margin for %s %s %.4f: "
                        "need %.2f (margin %.2f + fee %.2f), available %.2f",
                        req.side.value, sym, req.quantity,
                        required_margin + fee_est, required_margin, fee_est, available,
                    )
                    return {
                        "main_order": {
                            "orderId": -1,
                            "symbol": sym,
                            "side": req.side.value,
                            "type": req.order_type.value,
                            "status": "REJECTED",
                            "avgPrice": "0",
                            "executedQty": "0",
                            "msg": "Insufficient margin",
                        },
                        "tp_order": None,
                        "sl_order": None,
                        "cancelled_old_orders": [],
                        "entry_price": 0,
                        "tp_trigger_price": None,
                        "sl_trigger_price": None,
                        "reduce_only": is_reduce,
                    }

        # ── Step 3: margin 通过 → 才取消旧 TP/SL ──
        if is_reduce:
            cancelled = self._cancel_existing_tpsl(req.symbol, req.side.value)
        else:
            cancelled = (
                self._cancel_existing_tpsl(req.symbol, "BUY")
                + self._cancel_existing_tpsl(req.symbol, "SELL")
            )

        # ── Step 4: 仓位变更 + 费用（单次加锁）──
        with self._lock:
            oid = self._order_id_counter
            self._order_id_counter += 1

            qty_signed = req.quantity if req.side == OrderSide.BUY else -req.quantity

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
            old_open_time = pos.get("openTime")

            # Fee: charged on actual executed qty (capped for reduce_only)
            executed_qty = req.quantity
            if is_reduce:
                executed_qty = min(req.quantity, abs(old_amt)) if old_amt != 0 else 0.0
            fee = executed_qty * fill_price * self._fee_rate
            self._total_fee += fee
            self._balance_usdt -= fee

            pnl = 0.0
            if is_reduce:
                actual_reduce = min(req.quantity, abs(old_amt)) if old_amt != 0 else 0.0
                if actual_reduce > 0 and old_entry > 0:
                    if old_amt > 0:
                        pnl = (fill_price - old_entry) * actual_reduce
                        new_amt = old_amt - actual_reduce
                    else:
                        pnl = (old_entry - fill_price) * actual_reduce
                        new_amt = old_amt + actual_reduce
                    self._balance_usdt += pnl
                    self._realized_pnl += pnl
                else:
                    new_amt = old_amt
                new_entry = old_entry if abs(new_amt) > 1e-12 else 0
            else:
                # 非 reduce_only 的反向下单在合约里依然可能“先减仓/平仓，再反向开仓”。
                # 这里必须正确处理三种情况:
                #   1) 同向加仓 → 均价入场
                #   2) 反向减仓（未翻仓）→ 实现盈亏仅来自被减掉的部分，entryPrice 保持不变
                #   3) 反向翻仓 → 旧仓位全部平掉实现盈亏，新仓位 entryPrice=fill_price
                if old_amt != 0 and (old_amt > 0) != (qty_signed > 0):
                    close_qty = min(abs(old_amt), abs(qty_signed))
                    # realized pnl on the closed part
                    if old_amt > 0:
                        pnl = (fill_price - old_entry) * close_qty
                    else:
                        pnl = (old_entry - fill_price) * close_qty
                    self._balance_usdt += pnl
                    self._realized_pnl += pnl

                    remaining = abs(qty_signed) - close_qty
                    if remaining <= 1e-12:
                        # pure reduce / flat (no flip)
                        new_amt = old_amt + qty_signed
                        new_entry = old_entry if abs(new_amt) > 1e-12 else 0
                    else:
                        # flip: closed old completely, open remaining opposite
                        new_amt = remaining if qty_signed > 0 else -remaining
                        new_entry = fill_price
                else:
                    # Same direction: average entry (add / add after flat)
                    new_amt = old_amt + qty_signed
                    if old_amt == 0:
                        new_entry = fill_price
                    else:
                        new_entry = (old_entry * abs(old_amt) + fill_price * abs(qty_signed)) / abs(new_amt)

            pos["positionAmt"] = new_amt
            pos["entryPrice"] = new_entry
            pos["markPrice"] = fill_price
            pos["unRealizedProfit"] = 0
            pos["leverage"] = str(self._leverage.get(sym, 1))
            # Track position open timestamp for correct funding settlement behavior
            if abs(new_amt) <= 1e-12:
                pos.pop("openTime", None)
            else:
                if old_amt == 0:
                    pos["openTime"] = self._current_timestamp
                elif (old_amt > 0) != (new_amt > 0):
                    pos["openTime"] = self._current_timestamp
                else:
                    if old_open_time is not None:
                        pos["openTime"] = old_open_time
            self._positions[sym] = pos

        main_order: dict = {
            "orderId": oid,
            "symbol": sym,
            "side": req.side.value,
            "type": req.order_type.value,
            "avgPrice": str(fill_price),
            "executedQty": str(executed_qty),
            "status": "FILLED",
            "fee": fee,
            "realizedPnl": round(pnl, 4),
        }

        # Log TP/SL for dashboard/backtest reports.
        # - ROI: keep raw % values (matches user's ROI% expectation)
        # - PRICE/PNL: log resolved trigger prices
        tp_log = None
        sl_log = None
        if (not is_reduce) and (req.take_profit is not None or req.stop_loss is not None):
            if req.tp_sl_mode == TPSLMode.ROI:
                tp_log = req.take_profit
                sl_log = req.stop_loss
            else:
                entry_for_req = fill_price
                try:
                    pos_after0 = self._positions.get(sym)
                    if pos_after0 and float(pos_after0.get("positionAmt", 0)) != 0:
                        entry_for_req = float(pos_after0.get("entryPrice", fill_price) or fill_price)
                except Exception:
                    pass
                try:
                    tp_log, sl_log = self._resolve_tp_sl_prices(req, entry_for_req)
                except Exception:
                    tp_log, sl_log = None, None

        # 同步成交记录到 user_db
        self._sync_trade({
            "timestamp": self._current_timestamp,
            "symbol": sym,
            "side": req.side.value,
            "signal": "CLOSE" if is_reduce else ("CLOSE" if pnl != 0 and abs(new_amt) < 1e-12 else (req.signal or req.side.value)),
            "order_type": req.order_type.value,
            "quantity": executed_qty,
            "price": fill_price,
            "leverage": self._leverage.get(sym, 1),
            "notional": round(executed_qty * fill_price, 4),
            "take_profit": tp_log,
            "stop_loss": sl_log,
            "position_before": old_amt,
            "position_after": new_amt,
            "entry_price": old_entry if pnl != 0 else fill_price,
            "exit_price": fill_price if pnl != 0 else None,
            "realized_pnl": round(pnl, 4) if pnl != 0 else None,
            "fee": round(fee, 4),
            "order_id": oid,
            "status": "FILLED",
        })

        # 成交后立即同步 equity / positions
        with self._lock:
            self._sync_equity()
            self._sync_positions()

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

        # For ROI/PNL modes, TP/SL should be resolved from the position's entryPrice
        # (which may be old_entry when this order is effectively a reduce).
        entry_price = fill_price
        with self._lock:
            pos_after = self._positions.get(sym)
            if pos_after and float(pos_after.get("positionAmt", 0)) != 0:
                entry_price = float(pos_after.get("entryPrice", fill_price) or fill_price)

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

    def cancel_algo_order(self, algo_id: int) -> dict:
        """取消指定 algo 条件订单（与 online_client 接口一致）。"""
        return self.cancel_order("", algo_id)

    def get_open_algo_orders(self, symbol: Optional[str] = None) -> list:
        """返回待执行的 TP/SL 条件订单 (alias for compatibility)。"""
        return self.get_open_conditional_orders(symbol)

    def get_open_conditional_orders(self, symbol: Optional[str] = None) -> list:
        """返回待执行的 TP/SL 条件订单。"""
        all_orders = self.get_open_orders(symbol)
        return [
            o for o in all_orders
            if o.get("type", "") in ("STOP_MARKET", "TAKE_PROFIT_MARKET", "STOP", "TAKE_PROFIT")
        ]

    def get_market_data(self, symbol: str, window: int = 1) -> List[dict]:
        """通用市场数据接口：从 market_db 查询最近 window 分钟的 enriched bars。

        返回的每条 bar 包含全部辅助数据（funding_rate, open_interest,
        long_short_ratio, taker_buy_sell_ratio, basis, liq_long_usd 等）。

        策略可直接通过此接口获取所需的任何市场数据字段。
        """
        sym = symbol.upper()
        try:
            return self.market_db.query_latest(sym, window=window)
        except Exception:
            return []

    # -------------------------------------------------------------------------
    # 回测统计
    # -------------------------------------------------------------------------

    def get_simulated_stats(self) -> dict:
        """返回模拟交易统计（回测用）。

        net_pnl = realized_pnl + funding_pnl - total_fee
        （wallet balance 已包含全部：开平仓盈亏 + funding 结算 - fee）
        """
        with self._lock:
            self._update_position_marks()
            unrealized = self._get_total_unrealized_pnl()
            net = round(self._realized_pnl + self._funding_pnl - self._total_fee, 4)
            return {
                "balance_usdt":   round(self._balance_usdt, 4),
                "equity":         round(self._balance_usdt + unrealized, 4),
                "unrealized_pnl": round(unrealized, 4),
                "realized_pnl":   round(self._realized_pnl, 4),
                "funding_pnl":    round(self._funding_pnl, 4),
                "total_fee":      round(self._total_fee, 4),
                "net_pnl":        net,
                "liquidation_count": self._liquidation_count,
            }
