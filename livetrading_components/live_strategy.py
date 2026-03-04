"""
Live Trading Strategy Component for Langflow

持续后台循环组件：从 Live Data 的 API 获取实时 OHLCV 数据，
通过 strategy_manager 按名称获取策略并执行，根据信号自动提交订单。

工作流:
  Live Data → [api_url] → Live Trading Strategy → [strategy_status] → Chat Output

核心循环（后台线程）:
  1. GET /api/ohlcv/{symbol}?window={ohlcv_window} → DataFrame
  2. GET /api/account/positions → current_pos
  3. GET /api/account/balance → equity
  4. (funding_rate_arbitrage) GET /api/market_data/{symbol}?window=1 → funding_rate
  5. result = strategy(df, current_pos, equity, [funding_rate])
  6. 如果有订单且非 dry_run → POST /api/order/tpsl
  7. 追踪止损更新 → POST /api/order/tpsl
  8. 记录日志，更新状态
  9. 等待 interval_seconds 后重复

支持的策略（通过 strategy_name 参数选择）:
  - adaptive_trend_fusion: 保守趋势跟踪
  - mean_reversion: 均值回归
  - funding_rate_arbitrage: 资金费率套利（需要 funding_rate 入参）
  - momentum_breakout: 动量突破
  - volatility_grid: 波动率网格
  - multi_timeframe_confluence: 多时间框架共振
  - liquidation_cascade: 清算猎杀
  - agent_futures: LLM Agent 元策略（需要 funding_rate + LLM API Key）
"""

import os
import sys
import json
import asyncio
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List, Dict, Any
from argparse import Namespace

# Get project root from environment variable or fallback to relative path
ROOT_PATH = os.environ.get(
    "FACTOR_STRATEGY_LLM_ROOT",
    str(Path(__file__).resolve().parents[1])
)

if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

from langflow.custom import Component
from langflow.io import (
    HandleInput,
    StrInput,
    SecretStrInput,
    IntInput,
    FloatInput,
    BoolInput,
    DropdownInput,
    Output,
)
from langflow.schema import Data
from langflow.schema.message import Message


# ---------------------------------------------------------------------------
# 可用因子列表
# ---------------------------------------------------------------------------
AVAILABLE_FACTOR_NAMES = [
    'adx', 'atr', 'atr_percentile', 'bb', 'bb_width', 'beta', 'candle_shape',
    'cci', 'chop', 'cnt', 'cord', 'corr', 'ema', 'er', 'funding_percentile',
    'funding_volatility', 'hurst', 'imax', 'imin', 'imxd', 'kc', 'kdj',
    'klen', 'klow', 'kmid', 'ksft', 'kup', 'logvol', 'ma', 'macd', 'max',
    'mfi', 'min', 'obv', 'price_acceleration', 'qtld', 'qtlu', 'rank', 'roc',
    'rsi', 'rsv', 'sma', 'std', 'stoch_rsi', 'sum', 'ttm_squeeze', 'vma',
    'vstd', 'vsum', 'vwap', 'wvma', 'zscore_price', 'kama', 'hma', 'supertrend',
]
# ---------------------------------------------------------------------------
# 可用策略列表（与 src/strategy/futures/ 中的 name 字段一致）
# ---------------------------------------------------------------------------
AVAILABLE_STRATEGIES = [
    "adaptive_trend_fusion",
    "mean_reversion",
    "funding_rate_arbitrage",
    "momentum_breakout",
    "volatility_grid",
    "multi_timeframe_confluence",
    "liquidation_cascade",
    "agent_futures",
]

# 需要 funding_rate 入参的策略
_FUNDING_RATE_STRATEGIES = {
    "funding_rate_arbitrage",
    "agent_futures", 
}


# ---------------------------------------------------------------------------
# Strategy Loop
# ---------------------------------------------------------------------------

class _StrategyRunner:
    """后台策略执行器。在独立线程中持续运行策略循环。"""

    def __init__(
        self,
        api_url: str,
        strategy_name: str,
        symbol: str,
        interval_seconds: int,
        ohlcv_window: int,
        equity: float,
        dry_run: bool,
        max_log_entries: int = 50,
        session_id: str = "",
    ):
        self.api_url = api_url.rstrip("/")
        self.strategy_name = strategy_name
        self.symbol = symbol.upper()
        self.interval_seconds = interval_seconds
        self.ohlcv_window = ohlcv_window
        self.initial_equity = equity
        self.dry_run = dry_run
        self.max_log_entries = max_log_entries
        self.session_id = session_id
        self._headers = {"X-Session-Id": session_id} if session_id else {}

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._strategy = None
        self._managers_initialized = False
        self._log: List[Dict[str, Any]] = []
        self._last_result: Optional[Dict[str, Any]] = None
        self._total_decisions = 0
        self._total_orders = 0
        self._errors = 0
        self._running = False
        self._last_exit_price: Optional[float] = None

    def start(self):
        """启动策略循环线程。"""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._run_loop,
            daemon=True,
            name=f"strategy-{self.strategy_name}-{self.symbol}",
        )
        self._thread.start()

    def stop(self):
        """停止策略循环。"""
        self._stop_event.set()
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------------
    # Manager 初始化
    # ------------------------------------------------------------------

    async def _init_managers(self):
        """初始化 factor_manager 和 strategy_manager。

        参考 examples/run_strategy_backtest.py 的初始化流程，
        但只初始化当前策略所需的因子和策略。
        """
        from src.factor import factor_manager
        from src.strategy import strategy_manager
        from src.model import model_manager
        from src.logger import logger
        
        # 1. 初始化 logger
        log_path = os.path.join(ROOT_PATH, "livetrading/strategy.log")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        config = Namespace(log_path=log_path)
        logger.initialize(config=config)

        # 2. 初始化 model manager
        await model_manager.initialize()

        # 3. 初始化factor manager
        await factor_manager.initialize(factor_names=AVAILABLE_FACTOR_NAMES)

        # 4. 初始化 strategy_manager
        await strategy_manager.initialize(strategy_names=[self.strategy_name])

        # 5. 获取策略实例
        strategy = await strategy_manager.get(self.strategy_name)
        if strategy is None:
            raise ValueError(
                f"策略 '{self.strategy_name}' 未找到。"
                f"可用策略: {await strategy_manager.list()}"
            )

        self._strategy = strategy
        self._managers_initialized = True

    # ------------------------------------------------------------------
    # 资金费率获取
    # ------------------------------------------------------------------

    def _fetch_funding_rate(self, requests_mod) -> float:
        """从 API 获取当前资金费率。

        尝试顺序:
          1. {api_url}/api/market_data/{symbol}?window=1
          2. Binance fapi premiumIndex（公开接口）
          3. 返回 0.0
        """
        try:
            resp = requests_mod.get(
                f"{self.api_url}/api/market_data/{self.symbol}",
                params={"window": 1},
                headers=self._headers,
                timeout=5,
            )
            if resp.ok:
                rows = resp.json()
                if rows and isinstance(rows, list):
                    rate = rows[-1].get("funding_rate")
                    if rate is not None:
                        return float(rate)
        except Exception:
            pass

        # 回退: 直接从 Binance 获取
        try:
            resp = requests_mod.get(
                "https://fapi.binance.com/fapi/v1/premiumIndex",
                params={"symbol": self.symbol},
                timeout=5,
            )
            if resp.ok:
                data = resp.json()
                return float(data.get("lastFundingRate", 0.0001))
        except Exception:
            pass

        return 0.0001

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------

    def _run_loop(self):
        """主循环：初始化 manager → 获取数据 → 执行策略 → 提交订单。"""
        import requests
        import pandas as pd

        loop = asyncio.new_event_loop()

        # ── 延迟初始化 manager（只执行一次）─────────────────────
        if not self._managers_initialized:
            try:
                loop.run_until_complete(self._init_managers())
            except Exception as e:
                entry = {
                    "timestamp": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                    "symbol": self.symbol,
                    "status": "INIT_ERROR",
                    "note": f"Manager 初始化失败: {e}",
                }
                self._append_log(entry)
                self._errors += 1
                traceback.print_exc()
                self._running = False
                loop.close()
                return

        needs_funding_rate = self.strategy_name in _FUNDING_RATE_STRATEGIES

        while not self._stop_event.is_set():
            # ── 0. 检查 session 状态（暂停 / 已删除）───────────
            if self.session_id:
                try:
                    _st_resp = requests.get(
                        f"{self.api_url}/api/sessions/{self.session_id}/status",
                        timeout=5,
                    )
                    if _st_resp.status_code == 404:
                        self._append_log({
                            "timestamp": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                            "symbol": self.symbol,
                            "status": "SESSION_REMOVED",
                            "note": "Session 已被移除，策略循环终止",
                        })
                        break
                    if _st_resp.ok and _st_resp.json().get("paused"):
                        self._stop_event.wait(3)
                        continue
                except Exception:
                    pass

            tick_start = time.time()
            entry: Dict[str, Any] = {
                "timestamp": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "symbol": self.symbol,
                "strategy": self.strategy_name,
            }

            try:
                # ── 1. 获取 OHLCV 数据 (shared, 不需要 session header) ──
                ohlcv_resp = requests.get(
                    f"{self.api_url}/api/ohlcv/{self.symbol}",
                    params={"limit": self.ohlcv_window, "window": self.ohlcv_window},
                    timeout=10,
                )
                ohlcv_resp.raise_for_status()
                ohlcv_data = ohlcv_resp.json()
                bars = ohlcv_data.get("data", [])

                if len(bars) < 30:
                    entry["status"] = "SKIP"
                    entry["note"] = f"K 线数据不足 ({len(bars)} bars)"
                    self._append_log(entry)
                    self._stop_event.wait(self.interval_seconds)
                    continue

                df = pd.DataFrame(bars)
                # 确保列名正确
                for col in ["open", "high", "low", "close", "volume"]:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce")

                # ── 2. 获取当前仓位 ──────────────────────────────
                current_pos = 0.0
                position_info: Optional[Dict[str, Any]] = None
                position_entry_price: Optional[float] = None
                position_leverage: Optional[int] = None
                position_mark_price: Optional[float] = None
                position_unrealized_pnl: Optional[float] = None
                try:
                    pos_resp = requests.get(
                        f"{self.api_url}/api/account/positions",
                        headers=self._headers,
                        timeout=10,
                    )
                    if pos_resp.ok:
                        positions = pos_resp.json()
                        for p in positions:
                            if p.get("symbol", "").upper() == self.symbol:
                                current_pos = float(p.get("positionAmt", 0))
                                position_info = p
                                try:
                                    ep = p.get("entryPrice")
                                    if ep is not None:
                                        position_entry_price = float(ep)
                                except Exception:
                                    position_entry_price = None
                                try:
                                    lev = p.get("leverage")
                                    if lev is not None:
                                        position_leverage = int(float(lev))
                                except Exception:
                                    position_leverage = None
                                try:
                                    mp = p.get("markPrice")
                                    if mp is not None:
                                        position_mark_price = float(mp)
                                except Exception:
                                    position_mark_price = None
                                try:
                                    up = p.get("unrealizedProfit")
                                    if up is not None:
                                        position_unrealized_pnl = float(up)
                                except Exception:
                                    position_unrealized_pnl = None
                                break
                except Exception:
                    pass  # 使用默认 0

                # ── 3. 获取权益 ──────────────────────────────────
                # Backtest equity = wallet_balance + unrealized_pnl.
                # Compute the same way: balance + crossUnPnl.
                # (online_client maps user_db equity → availableBalance, but
                #  REST fallback returns Binance's availableBalance = equity − margin.)
                equity = self.initial_equity
                if equity <= 0:
                    try:
                        bal_resp = requests.get(
                            f"{self.api_url}/api/account/balance",
                            headers=self._headers,
                            timeout=10,
                        )
                        if bal_resp.ok:
                            balances = bal_resp.json()
                            for b in balances:
                                if b.get("asset", "").upper() == "USDT":
                                    wb = float(b.get("balance", 0) or 0)
                                    upnl = float(b.get("crossUnPnl", 0) or 0)
                                    equity = wb + upnl
                                    break
                    except Exception:
                        pass

                if equity <= 0:
                    entry["status"] = "SKIP"
                    entry["note"] = "无法获取账户权益"
                    self._append_log(entry)
                    self._stop_event.wait(self.interval_seconds)
                    continue

                # ── 4. 构建策略调用参数 ──────────────────────────
                call_kwargs: Dict[str, Any] = {
                    "current_pos": current_pos,
                    "equity": equity,
                    "last_exit_price": self._last_exit_price,
                    # 实盘重启安全：将交易所仓位关键字段传给策略用于对账/补全 TradeState
                    "position_entry_price": position_entry_price,
                    "position_leverage": position_leverage,
                    "position_mark_price": position_mark_price,
                    "position_unrealized_pnl": position_unrealized_pnl,
                    "position_info": position_info,
                }
                # Backtest resets last_exit_price per bar; consume it once here.
                self._last_exit_price = None

                # 资金费率策略需要额外的 funding_rate 参数
                if needs_funding_rate:
                    funding_rate = self._fetch_funding_rate(requests)
                    call_kwargs["funding_rate"] = funding_rate
                    entry["funding_rate"] = funding_rate

                # ── 5. 执行策略 ──────────────────────────────────
                result = loop.run_until_complete(
                    self._strategy(df, **call_kwargs)
                )
                self._last_result = result
                self._total_decisions += 1

                signal = result.get("signal", "HOLD")
                order = result.get("order")
                atr = result.get("atr", 0.0)
                leverage = result.get("leverage", 1)

                entry["signal"] = signal
                entry["price"] = float(df["close"].iloc[-1])
                entry["current_pos"] = current_pos
                if position_entry_price is not None:
                    entry["position_entry_price"] = round(float(position_entry_price), 4)
                if position_mark_price is not None:
                    entry["position_mark_price"] = round(float(position_mark_price), 4)
                if position_unrealized_pnl is not None:
                    entry["position_unrealized_pnl"] = round(float(position_unrealized_pnl), 4)
                entry["equity"] = round(equity, 2)
                entry["atr"] = round(atr, 4)
                entry["leverage"] = leverage
                entry["risk"] = result.get("risk", {})

                # 提取订单中的 quantity / tp / sl 供决策记录使用
                if order:
                    entry["order_quantity"] = order.get("quantity", 0.0)
                    entry["order_take_profit"] = order.get("take_profit")
                    entry["order_stop_loss"] = order.get("stop_loss")
                else:
                    entry["order_quantity"] = 0.0
                    entry["order_take_profit"] = None
                    entry["order_stop_loss"] = None

                # Agent 元策略额外信息（仅 agent_futures 有此字段）
                agent_meta = result.get("agent_meta")
                if agent_meta:
                    entry["agent_meta"] = agent_meta
                    # 覆盖 strategy 字段为实际运行的子策略，便于日志区分
                    active_sub = agent_meta.get("active_strategy")
                    if active_sub:
                        entry["strategy"] = f"agent→{active_sub}"

                # ── 6. 提交订单 ──────────────────────────────────
                if order and signal != "HOLD":
                    if self.dry_run:
                        entry["status"] = "DRY_RUN"
                        entry["order"] = order
                        entry["note"] = f"模拟模式 — 信号 {signal}，未实际下单"
                    else:
                        try:
                            # leverage 内置于 order body，下单时自动设置
                            if leverage > 0:
                                order["leverage"] = leverage

                            order_resp = requests.post(
                                f"{self.api_url}/api/order/tpsl",
                                json=order,
                                params={
                                    "strategy_name": self.strategy_name,
                                    "signal": signal,
                                    "position_before": current_pos,
                                    "note": f"auto-trade interval={self.interval_seconds}s",
                                },
                                headers=self._headers,
                                timeout=15,
                            )
                            order_resp.raise_for_status()
                            order_result = order_resp.json()

                            entry["status"] = "ORDERED"
                            entry["order_id"] = order_result.get("main_order", {}).get("orderId")
                            entry["trade_log_id"] = order_result.get("trade_log_id")
                            self._total_orders += 1

                            # Align with backtest: if this is an open (non-reduce) fill,
                            # update strategy internal trade_state with actual fill price.
                            try:
                                main_o = order_result.get("main_order", {}) or {}
                                fill_price = float(order_result.get("entry_price") or 0.0)
                                if fill_price <= 0:
                                    fill_price = float(main_o.get("avgPrice", 0) or 0)
                                if fill_price <= 0:
                                    cum_quote = float(main_o.get("cumQuote", 0) or 0)
                                    exec_qty = float(main_o.get("executedQty", 0) or 0)
                                    if cum_quote > 0 and exec_qty > 0:
                                        fill_price = cum_quote / exec_qty
                                if fill_price <= 0:
                                    fill_price = float(main_o.get("price", 0) or 0)

                                is_reduce = bool(order.get("reduce_only")) if isinstance(order, dict) else False
                                if fill_price > 0:
                                    if is_reduce or str(signal).upper() == "CLOSE":
                                        self._last_exit_price = float(fill_price)
                                    if (not is_reduce) and hasattr(self._strategy, "_trade_state"):
                                        self._strategy._trade_state.update_from_fill(fill_price, leverage)
                            except Exception:
                                pass

                        except Exception as e:
                            entry["status"] = "ORDER_ERROR"
                            entry["note"] = str(e)
                            self._errors += 1
                else:
                    entry["status"] = "HOLD"

                # ── 7. 追踪止损更新 ──────────────────────────────
                # Uses /api/order/conditional (cancel old + place new STOP_MARKET)
                # to mirror the backtest's _cancel_existing_tpsl + place_conditional_order flow.
                trailing = result.get("trailing_stop", {})
                if (
                    trailing.get("should_update")
                    and trailing.get("sl_price")
                    and not self.dry_run
                    and current_pos != 0
                ):
                    try:
                        ts_side = "SELL" if current_pos > 0 else "BUY"
                        ts_resp = requests.post(
                            f"{self.api_url}/api/order/conditional",
                            params={
                                "symbol": self.symbol,
                                "side": ts_side,
                                "order_type": "STOP_MARKET",
                                "stop_price": trailing["sl_price"],
                                "close_position": True,
                                "cancel_existing": True,
                            },
                            headers=self._headers,
                            timeout=10,
                        )
                        if ts_resp.ok:
                            entry["trailing_stop_updated"] = True
                    except Exception:
                        pass

            except Exception as e:
                entry["status"] = "ERROR"
                entry["note"] = f"{type(e).__name__}: {str(e)}"
                self._errors += 1
                traceback.print_exc()

            elapsed = time.time() - tick_start
            entry["elapsed_ms"] = round(elapsed * 1000, 1)
            self._append_log(entry)

            # ── 8. 上报决策记录到 API ─────────────────────────
            # strategy_decisions 表: 平铺结构，所有字段直接对应数据库列
            try:
                risk = entry.get("risk", {})
                order_qty = entry.get("order_quantity", 0.0)
                order_price = entry.get("price", 0)
                signal_str = entry.get("signal", entry.get("status", "UNKNOWN"))
                agent_entry = entry.get("agent_meta")

                decision_record = {
                    "timestamp": entry.get("timestamp", ""),
                    "symbol": self.symbol,
                    "selected_strategy": self.strategy_name,
                    "signal": signal_str,
                    "price": order_price,
                    "current_pos": entry.get("current_pos", 0),
                    "equity": entry.get("equity", 0),
                    "atr": entry.get("atr", 0),
                    "leverage": entry.get("leverage", 1),
                    "quantity": order_qty,
                    "notional": round(order_price * order_qty, 4) if order_qty else 0,
                    "take_profit": entry.get("order_take_profit"),
                    "stop_loss": entry.get("order_stop_loss"),
                    "score": risk.get("score", 0) if isinstance(risk, dict) else 0,
                    "hold_bars": risk.get("hold_bars", 0) if isinstance(risk, dict) else 0,
                    "cooldown": risk.get("cooldown_remaining", 0) if isinstance(risk, dict) else 0,
                    "consecutive_losses": risk.get("consecutive_losses", 0) if isinstance(risk, dict) else 0,
                    "status": entry.get("status", ""),
                    "note": str(entry.get("note", ""))[:200],
                    "reasoning": entry.get("reasoning", ""),
                }

                # Agent 模式额外字段
                if agent_entry:
                    decision_record["selected_strategy"] = (
                        f"agent→{agent_entry.get('active_strategy', '')}"
                        if agent_entry.get("active_strategy")
                        else self.strategy_name
                    )
                    agent_reason = str(agent_entry.get("last_reasoning", ""))[:500]
                    decision_record["agent_active_strategy"] = agent_entry.get("active_strategy", "")
                    decision_record["agent_reasoning"] = agent_reason
                    decision_record["agent_hold_bars_remaining"] = agent_entry.get("hold_bars_remaining", 0)
                    decision_record["agent_period_pnl_pct"] = agent_entry.get("period_pnl_pct", 0)
                    decision_record["agent_period_trades"] = agent_entry.get("period_trade_count", 0)
                    decision_record["agent_pending_switch"] = int(bool(agent_entry.get("pending_switch", False)))
                    # 同时写入 reasoning 列，作为 fallback
                    if agent_reason and not decision_record.get("reasoning"):
                        decision_record["reasoning"] = agent_reason

                # factors_json: 因子快照（用于 dashboard 因子分析页面）
                factors_json_str = result.get("factors_json", "")
                if factors_json_str:
                    decision_record["factors_json"] = factors_json_str

                factor_html = result.get("factor_analysis_html", "")
                if factor_html:
                    decision_record["factor_analysis_html"] = factor_html

                requests.post(
                    f"{self.api_url}/api/decisions",
                    json=decision_record,
                    headers=self._headers,
                    timeout=5,
                )
            except Exception:
                pass  # 不影响主循环

            # ── 9. 定期写入仓位快照（用于 dashboard equity_curve）──
            try:
                requests.post(
                    f"{self.api_url}/api/positions/snapshot",
                    headers=self._headers,
                    timeout=5,
                )
            except Exception:
                pass

            # Wait for next tick
            remaining = max(0, self.interval_seconds - elapsed)
            self._stop_event.wait(remaining)

        self._running = False
        loop.close()

    def _append_log(self, entry: dict):
        """添加日志条目，保持最大条数限制。"""
        self._log.append(entry)
        if len(self._log) > self.max_log_entries:
            self._log = self._log[-self.max_log_entries:]

    def get_status(self) -> dict:
        """返回当前策略状态摘要。"""
        status = {
            "running": self.is_running,
            "strategy": self.strategy_name,
            "symbol": self.symbol,
            "dry_run": self.dry_run,
            "interval_seconds": self.interval_seconds,
            "total_decisions": self._total_decisions,
            "total_orders": self._total_orders,
            "errors": self._errors,
            "last_signal": self._last_result.get("signal") if self._last_result else None,
            "last_atr": self._last_result.get("atr") if self._last_result else None,
            "last_risk": self._last_result.get("risk") if self._last_result else None,
            "recent_log": self._log[-10:] if self._log else [],
        }
        # Agent 元策略信息（仅 agent_futures 有）
        if self._last_result and self._last_result.get("agent_meta"):
            status["agent_meta"] = self._last_result["agent_meta"]
        return status

    def format_status_message(self) -> str:
        """生成格式化的状态信息文本。"""
        status = self.get_status()
        lines = [
            f"## Live Trading — {self.strategy_name} @ {self.symbol}",
            f"**状态**: {'运行中' if status['running'] else '已停止'} | "
            f"**模式**: {'模拟' if self.dry_run else '实盘'} | "
            f"**间隔**: {self.interval_seconds}s",
            "",
            f"**总决策**: {status['total_decisions']} | "
            f"**总下单**: {status['total_orders']} | "
            f"**错误**: {status['errors']}",
            "",
        ]

        if status["last_signal"]:
            lines.append(f"**最新信号**: {status['last_signal']} | "
                        f"**ATR**: {status['last_atr']:.2f}" if status['last_atr'] else "")

        risk = status.get("last_risk") or {}
        if risk:
            lines.append(
                f"**风控**: 冷却={risk.get('cooldown_remaining', 0)} | "
                f"连续亏损={risk.get('consecutive_losses', 0)} | "
                f"暂停={risk.get('loss_pause_bars', 0)}"
            )

        # ── Agent 元策略调度面板（仅 agent_futures 有）─────────
        agent = status.get("agent_meta")
        if agent:
            active_sub = agent.get("active_strategy", "N/A")
            hold_remain = agent.get("hold_bars_remaining", 0)
            period_pnl_pct = agent.get("period_pnl_pct", 0)
            period_bars = agent.get("period_bars_run", 0)
            period_trades = agent.get("period_trade_count", 0)
            reasoning = agent.get("last_reasoning", "")
            pending = agent.get("pending_switch", False)

            lines.append("")
            lines.append("### Agent 策略调度")
            lines.append(
                f"**当前子策略**: {active_sub} | "
                f"**剩余 bar**: {hold_remain} | "
                f"**周期 PnL**: {period_pnl_pct:+.2f}%"
            )
            lines.append(
                f"**周期运行**: {period_bars} bar | "
                f"**交易次数**: {period_trades} | "
                f"**待切换**: {'是' if pending else '否'}"
            )
            if reasoning:
                lines.append(f"**选择理由**: {reasoning[:120]}")

            # 上一周期总结
            last_summary = agent.get("last_period_summary")
            if last_summary:
                ls_name = last_summary.get("strategy", "?")
                ls_outcome = last_summary.get("outcome", "?")
                ls_pnl = last_summary.get("pnl_pct", 0)
                ls_trades = last_summary.get("trade_count", 0)
                ls_reason = last_summary.get("stop_reason", "")
                summary_line = f"**上周期**: {ls_name} → {ls_outcome} (PnL={ls_pnl:+.2f}%, {ls_trades}笔)"
                if ls_reason:
                    summary_line += f" | {ls_reason[:60]}"
                lines.append(summary_line)

            # 切换历史
            history = agent.get("switch_history", [])
            if history:
                lines.append("")
                lines.append("**近期切换记录**:")
                for h in history[-3:]:
                    h_from = h.get("from", "N/A") or "冷启动"
                    h_to = h.get("to", "?")
                    h_reason = h.get("reasoning", "")[:60]
                    h_bars = h.get("hold_bars", 0)
                    lines.append(f"- {h_from} → {h_to} ({h_bars}bar) — {h_reason}")

        # Recent log
        recent = status.get("recent_log", [])
        if recent:
            lines.append("")
            lines.append("### 最近决策记录")
            lines.append("| 时间 | 策略 | 信号 | 价格 | 仓位 | 状态 | 备注 |")
            lines.append("|------|------|------|------|------|------|------|")
            for entry in reversed(recent[-10:]):
                ts = entry.get("timestamp", "")[-8:]  # HH:MM:SS
                strat = entry.get("strategy", "-")
                sig = entry.get("signal", "-")
                price = f"{entry.get('price', 0):.2f}" if entry.get("price") else "-"
                pos = f"{entry.get('current_pos', 0)}"
                st = entry.get("status", "-")
                note = entry.get("note", "")[:30]
                lines.append(f"| {ts} | {strat} | {sig} | {price} | {pos} | {st} | {note} |")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Langflow Component
# ---------------------------------------------------------------------------

class LiveTradingStrategyComponent(Component):
    """
    Live Trading Strategy Component

    从 strategy_manager 按名称获取策略并持续后台运行：
    从 API 获取实时数据 → 生成交易信号 → 自动提交订单。

    连接 Live Data 的 API URL 输出即可启动。
    """

    display_name = "Live Trading Strategy"
    description = "持续运行交易策略：自动获取数据、生成信号、提交订单（支持所有 futures 策略）"
    icon = "trending-up"
    name = "LiveTradingStrategy"

    inputs = [
        HandleInput(
            name="api_data",
            display_name="API Data",
            info="连接 Live Data 组件的 API URL 输出",
            input_types=["Data"],
            required=False,
        ),
        StrInput(
            name="api_url",
            display_name="API URL",
            info="手动输入 API 地址（未连接 Live Data 时使用），如 http://localhost:8000",
            value="",
        ),
        DropdownInput(
            name="strategy_name",
            display_name="Strategy",
            info="选择交易策略",
            options=AVAILABLE_STRATEGIES,
            value="adaptive_trend_fusion",
        ),
        SecretStrInput(
            name="openrouter_api_key",
            display_name="OpenRouter API Key",
            info="OpenRouter API Key（留空则从 .env 的 OPENROUTER_API_KEY 读取）",
            value="",
        ),
        StrInput(
            name="symbol",
            display_name="Symbol",
            info="交易对",
            value="BTCUSDT",
        ),
        IntInput(
            name="interval_seconds",
            display_name="Interval (s)",
            info="策略决策间隔（秒）— 每隔 N 秒执行一次策略",
            value=60,
        ),
        IntInput(
            name="ohlcv_window",
            display_name="OHLCV Window (bars)",
            info="获取最新 N 根 K 线（count-based，尽量对齐回测滑窗逻辑；1m=400约6.7小时）",
            value=400,
        ),
        FloatInput(
            name="equity",
            display_name="Equity (USDT)",
            info="账户权益（0 = 自动从 API 获取）",
            value=0.0,
        ),
        BoolInput(
            name="dry_run",
            display_name="Dry Run",
            info="模拟模式 — 仅输出信号，不实际下单（关闭则实盘下单）",
            value=False,
        ),
    ]

    outputs = [
        Output(display_name="Strategy Status", name="strategy_status", method="get_strategy_status"),
        Output(display_name="Strategy Data", name="strategy_data", method="get_strategy_data"),
    ]

    # Class-level tracking to avoid duplicate runners
    _runners: dict = {}

    def _resolve_api_url(self) -> str:
        """从 HandleInput 连接或手动输入中解析 API URL。"""
        if hasattr(self, "api_data") and self.api_data is not None:
            data = self.api_data
            if hasattr(data, "data") and isinstance(data.data, dict):
                url = data.data.get("url", "")
                if url:
                    return url
            if isinstance(data, dict):
                url = data.get("url", "")
                if url:
                    return url
            if isinstance(data, str) and data.strip():
                return data.strip()

        if hasattr(self, "api_url") and self.api_url and self.api_url.strip():
            return self.api_url.strip()

        return ""

    def _resolve_session_id(self) -> str:
        """从 HandleInput 连接中解析 session_id。"""
        if hasattr(self, "api_data") and self.api_data is not None:
            data = self.api_data
            if hasattr(data, "data") and isinstance(data.data, dict):
                sid = data.data.get("session_id", "")
                if sid:
                    return sid
            if isinstance(data, dict):
                sid = data.get("session_id", "")
                if sid:
                    return sid
        return ""

    def _get_or_create_runner(self) -> _StrategyRunner:
        """获取或创建策略执行器。"""
        api_url = self._resolve_api_url()
        if not api_url:
            raise ValueError("未提供 API URL。请连接 Live Data 组件或手动输入 API 地址。")

        strategy_name = getattr(self, "strategy_name", "adaptive_trend_fusion")
        if strategy_name not in AVAILABLE_STRATEGIES:
            raise ValueError(
                f"未知策略 '{strategy_name}'。可用策略: {AVAILABLE_STRATEGIES}"
            )

        # 如果用户填写了 OpenRouter API Key，注入到环境变量
        if hasattr(self, "openrouter_api_key") and self.openrouter_api_key and self.openrouter_api_key.strip():
            os.environ["OPENROUTER_API_KEY"] = self.openrouter_api_key.strip()

        session_id = self._resolve_session_id()
        key = f"{strategy_name}_{self.symbol.upper()}_{api_url}_{session_id}"

        # Check if runner exists and is still alive
        if key in LiveTradingStrategyComponent._runners:
            runner = LiveTradingStrategyComponent._runners[key]
            if runner.is_running:
                return runner
            # Runner died, clean up
            del LiveTradingStrategyComponent._runners[key]

        runner = _StrategyRunner(
            api_url=api_url,
            strategy_name=strategy_name,
            symbol=self.symbol,
            interval_seconds=self.interval_seconds,
            ohlcv_window=self.ohlcv_window,
            equity=self.equity,
            dry_run=self.dry_run,
            session_id=session_id,
        )
        runner.start()

        # Wait a bit for first decision
        time.sleep(min(5, self.interval_seconds + 2))

        LiveTradingStrategyComponent._runners[key] = runner
        return runner

    def get_strategy_status(self) -> Message:
        """启动策略并返回格式化的状态信息。"""
        try:
            runner = self._get_or_create_runner()
            return Message(text=runner.format_status_message())
        except ValueError as e:
            return Message(text=f"**Error:** {str(e)}")

    def get_strategy_data(self) -> Data:
        """启动策略并返回结构化状态数据。"""
        try:
            runner = self._get_or_create_runner()
            status = runner.get_status()
            return Data(data=status)
        except ValueError as e:
            return Data(data={"error": str(e)})
