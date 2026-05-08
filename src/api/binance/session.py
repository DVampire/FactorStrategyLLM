"""
Binance API - Session manager

管理交易会话：市场数据（MarketDatabaseManager）共享，
用户数据（UserDatabaseManager）按 session 隔离。
"""

import json
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional, Union, TYPE_CHECKING

if TYPE_CHECKING:
    from src.api.binance.market.manager import MarketDatabaseManager

from src.api.binance.user.manager import UserDatabaseManager

logger = logging.getLogger(__name__)


@dataclass
class TradingSession:
    """Per-session runtime state."""

    session_id: str
    mode: Literal["online", "sim"]
    client: object  # BinanceFuturesOnlineClient | BinanceFuturesSimulatedClient
    user_db: UserDatabaseManager
    symbols: List[str] = field(default_factory=list)
    paused: bool = False


class SessionManager:
    """交易会话注册中心。

    管理 session 的注册、查找、移除和持久化。
    """

    def __init__(
        self,
        shared_db: "MarketDatabaseManager",
        data_dir: str,
        symbols: Optional[List[str]] = None,
    ):
        self._shared_db = shared_db
        self._data_dir = data_dir
        self._symbols = symbols or []
        self._sessions: Dict[str, TradingSession] = {}
        self._lock = threading.Lock()

        Path(data_dir).mkdir(parents=True, exist_ok=True)
        self._restore_sessions()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register_online(
        self,
        session_id: str,
        api_key: str,
        api_secret: str,
        symbols: Optional[List[str]] = None,
    ) -> TradingSession:
        """注册实盘交易 session。"""
        from src.api.binance.online_client import BinanceFuturesOnlineClient

        with self._lock:
            if session_id in self._sessions:
                raise ValueError(f"Session '{session_id}' already registered")

            user_db = UserDatabaseManager(
                self._session_db_path(session_id),
                api_key=api_key,
                api_secret=api_secret,
            )
            client = BinanceFuturesOnlineClient(
                api_key=api_key, api_secret=api_secret,
                market_db=self._shared_db,
                user_db=user_db,
            )
            syms = symbols or self._symbols

            session = TradingSession(
                session_id=session_id,
                mode="online",
                client=client,
                user_db=user_db,
                symbols=syms,
            )
            self._sessions[session_id] = session
            self._persist_config(session_id, "online", symbols=syms)
            logger.info("[SessionManager] Registered online session: %s", session_id)
            return session

    def register_sim(
        self,
        session_id: str,
        initial_balance: float = 10000.0,
        symbols: Optional[List[str]] = None,
        fee_rate: float = 0.0004,
        default_funding_rate: float = 0.0001,
        slippage_bps_market: float = 0.0,
        slippage_bps_conditional: float = 0.0,
    ) -> TradingSession:
        """注册模拟交易 session。"""
        from src.api.binance.simulated_client import BinanceFuturesSimulatedClient

        with self._lock:
            if session_id in self._sessions:
                raise ValueError(f"Session '{session_id}' already registered")

            syms = symbols or self._symbols
            user_db = UserDatabaseManager(self._session_db_path(session_id))
            client = BinanceFuturesSimulatedClient(
                market_db=self._shared_db,
                initial_balance_usdt=initial_balance,
                symbols=syms,
                fee_rate=float(fee_rate),
                default_funding_rate=float(default_funding_rate),
                slippage_bps_market=float(slippage_bps_market),
                slippage_bps_conditional=float(slippage_bps_conditional),
                user_db=user_db,
            )

            session = TradingSession(
                session_id=session_id,
                mode="sim",
                client=client,
                user_db=user_db,
                symbols=syms,
            )
            self._sessions[session_id] = session
            self._persist_config(
                session_id, "sim",
                symbols=syms,
                initial_balance=initial_balance,
                fee_rate=float(fee_rate),
                default_funding_rate=float(default_funding_rate),
                slippage_bps_market=float(slippage_bps_market),
                slippage_bps_conditional=float(slippage_bps_conditional),
            )
            logger.info("[SessionManager] Registered sim session: %s", session_id)
            return session

    def get_session(self, session_id: str) -> Optional[TradingSession]:
        """Return a trading session, or None if not registered."""
        with self._lock:
            return self._sessions.get(session_id)

    def remove_session(self, session_id: str) -> bool:
        """Unregister a session (stops WebSocket if running). DB files are kept."""
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            return False
        if session.mode == "online" and hasattr(session.client, "stop_websocket"):
            try:
                session.client.stop_websocket()
            except Exception as e:
                logger.warning("[SessionManager] stop_websocket failed for %s: %s", session_id, e)
        logger.info("[SessionManager] Removed session: %s", session_id)
        return True

    def list_sessions(self) -> List[dict]:
        """Return a summary of all registered sessions."""
        with self._lock:
            return [
                {
                    "session_id": s.session_id,
                    "mode": s.mode,
                    "symbols": s.symbols,
                    "paused": s.paused,
                }
                for s in self._sessions.values()
            ]

    @property
    def shared_db(self) -> "MarketDatabaseManager":
        return self._shared_db

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def _session_db_path(self, session_id: str) -> str:
        return os.path.join(self._data_dir, f"{session_id}.db")

    def _config_path(self, session_id: str) -> str:
        return os.path.join(self._data_dir, f"{session_id}_config.json")

    def _persist_config(self, session_id: str, mode: str, **extra):
        """Save session config to a JSON file (excluding secrets)."""
        cfg = {"session_id": session_id, "mode": mode, **extra}
        try:
            with open(self._config_path(session_id), "w") as f:
                json.dump(cfg, f, indent=2)
        except Exception as e:
            logger.warning("[SessionManager] Failed to persist config for %s: %s", session_id, e)

    def _restore_sessions(self):
        """Re-register sessions from persisted config files on startup.

        Online sessions need env-level API keys (cannot persist secrets),
        so only sim sessions are auto-restored.
        """
        data_dir = Path(self._data_dir)
        if not data_dir.exists():
            return
        for cfg_file in data_dir.glob("*_config.json"):
            try:
                with open(cfg_file) as f:
                    cfg = json.load(f)
                sid = cfg.get("session_id", "") or cfg.get("user_id", "")
                mode = cfg.get("mode", "")
                if not sid or sid in self._sessions:
                    continue
                if mode == "sim":
                    syms = cfg.get("symbols", self._symbols)
                    balance = cfg.get("initial_balance", 10000.0)
                    self.register_sim(sid, initial_balance=balance, symbols=syms)
                    logger.info("[SessionManager] Restored sim session from config: %s", sid)
            except Exception as e:
                logger.warning("[SessionManager] Failed to restore %s: %s", cfg_file, e)
