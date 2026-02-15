"""
Binance API - Session manager

Manages per-session trading clients and databases.
Market data (OHLCV) is shared; trading state is isolated per session.
Each Langflow flow session gets its own trading client + DB.
"""

import json
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional, Union

from src.api.binance.database import OHLCVDatabase
from src.api.binance.session_database import SessionDatabase

logger = logging.getLogger(__name__)


@dataclass
class TradingSession:
    """Per-session runtime state."""

    session_id: str
    mode: Literal["online", "sim"]
    client: object  # BinanceFuturesOnlineClient | BinanceFuturesSimulatedClient
    session_db: SessionDatabase
    symbols: List[str] = field(default_factory=list)


class SessionManager:
    """Central registry for trading sessions.

    Provides registration, lookup, removal, and persistence of session configs.
    """

    def __init__(
        self,
        shared_db: OHLCVDatabase,
        data_dir: str,
        symbols: Optional[List[str]] = None,
    ):
        self._shared_db = shared_db
        self._data_dir = data_dir
        self._symbols = symbols or []
        self._sessions: Dict[str, TradingSession] = {}
        self._lock = threading.Lock()

        # Ensure data directory exists
        Path(data_dir).mkdir(parents=True, exist_ok=True)

        # Restore persisted sessions on startup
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
        """Register an online (live trading) session."""
        from src.api.binance.online_client import BinanceFuturesOnlineClient

        with self._lock:
            if session_id in self._sessions:
                raise ValueError(f"Session '{session_id}' already registered")

            client = BinanceFuturesOnlineClient(
                api_key=api_key, api_secret=api_secret,
            )
            session_db = SessionDatabase(self._session_db_path(session_id))
            syms = symbols or self._symbols

            session = TradingSession(
                session_id=session_id,
                mode="online",
                client=client,
                session_db=session_db,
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
    ) -> TradingSession:
        """Register a simulated (paper trading) session."""
        from src.api.binance.simulated_client import BinanceFuturesSimulatedClient

        with self._lock:
            if session_id in self._sessions:
                raise ValueError(f"Session '{session_id}' already registered")

            syms = symbols or self._symbols
            client = BinanceFuturesSimulatedClient(
                db=self._shared_db,
                initial_balance_usdt=initial_balance,
                symbols=syms,
            )
            session_db = SessionDatabase(self._session_db_path(session_id))

            session = TradingSession(
                session_id=session_id,
                mode="sim",
                client=client,
                session_db=session_db,
                symbols=syms,
            )
            self._sessions[session_id] = session
            self._persist_config(
                session_id, "sim",
                symbols=syms,
                initial_balance=initial_balance,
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
        # Stop WebSocket for online sessions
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
                {"session_id": s.session_id, "mode": s.mode, "symbols": s.symbols}
                for s in self._sessions.values()
            ]

    @property
    def shared_db(self) -> OHLCVDatabase:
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
                # Online sessions are NOT auto-restored (secrets not stored)
            except Exception as e:
                logger.warning("[SessionManager] Failed to restore %s: %s", cfg_file, e)
