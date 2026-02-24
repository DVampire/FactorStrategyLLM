from src.api.binance.market.manager import MarketDatabaseManager
from src.api.binance.user.manager import UserDatabaseManager
from src.api.binance.session import SessionManager, TradingSession
from src.api.binance.simulated_client import BinanceFuturesSimulatedClient
from src.api.binance.fast_simulated_client import FastSimClient

try:
    from src.api.binance.online_client import BinanceFuturesOnlineClient
except ImportError:
    BinanceFuturesOnlineClient = None  # type: ignore[misc,assignment]

try:
    from src.api.binance.app import create_app
except ImportError:
    create_app = None  # type: ignore[misc,assignment]

try:
    from src.api.binance.dashboard import DASHBOARD_HTML
except ImportError:
    DASHBOARD_HTML = ""

__all__ = [
    "create_app",
    "MarketDatabaseManager",
    "UserDatabaseManager",
    "SessionManager",
    "TradingSession",
    "BinanceFuturesOnlineClient",
    "BinanceFuturesSimulatedClient",
    "FastSimClient",
    "DASHBOARD_HTML",
]
