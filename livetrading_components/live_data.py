"""
Live Data Component for Langflow

启动 Binance API 服务（OHLCV 数据采集 + 账户/订单管理），纯数据 API，与 Dashboard 解耦。
对外输出 API URL + session_id 供 Live Dashboard 和 Live Trading Strategy 使用。

多 Session 架构:
  - OHLCV 市场数据为所有 session 共享 (shared.db)
  - 每个 session 拥有独立的交易数据 (sessions/{session_id}.db)
  - 通过 X-Session-Id header 标识 session

职责:
  - 调用 src.api.binance.create_app() 创建 FastAPI 实例
  - 后台线程启动 uvicorn
  - 自动注册 session (POST /api/sessions/register)
  - 类级别防止重复启动

输出:
  - api_url  → Data({"url": "...", "symbols": [...], "session_id": "...", "mode": "..."})
  - server_status → Data({"running": True, ...})
"""

import os
import sys
import hashlib
import threading
import time
from pathlib import Path

# Get project root from environment variable or fallback to relative path
ROOT_PATH = os.environ.get(
    "FACTOR_STRATEGY_LLM_ROOT",
    str(Path(__file__).resolve().parents[1])
)

# Add the project root to path BEFORE any other imports
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

from langflow.custom import Component
from langflow.io import (
    StrInput,
    SecretStrInput,
    IntInput,
    DropdownInput,
    FloatInput,
    Output,
)
from langflow.schema import Data


def _derive_session_id(component: Component) -> str:
    """从 Langflow 组件上下文中派生 session_id。

    session_id = "ses_" + md5(user_id + ":" + flow_id)[:12]

    规则:
      - 同一 flow 每次 run 都得到相同 session_id（稳定 — DB 数据持续积累）
      - 不同 flow（不同账号）得到不同 session_id（隔离）
      - 不同 Langflow 用户的同名 flow 也不会冲突（user_id 不同）
      - 完全取不到任何标识时 fallback 到 "default_session"
    """
    parts = []
    try:
        uid = getattr(component, "user_id", None)
        if uid:
            parts.append(str(uid))
    except Exception:
        pass
    try:
        graph = getattr(component, "graph", None)
        flow_id = getattr(graph, "flow_id", None) if graph is not None else None
        if flow_id:
            parts.append(str(flow_id))
    except Exception:
        pass
    if parts:
        return "ses_" + hashlib.md5(":".join(parts).encode()).hexdigest()[:12]
    return "default_session"


# ---------------------------------------------------------------------------
# Langflow Component
# ---------------------------------------------------------------------------

class LiveDataComponent(Component):
    """
    Live Data Component

    启动 Binance API 服务（OHLCV 数据采集 + 合约账户/订单管理），
    自动注册当前 session 并输出 API URL + session_id 供下游组件使用。
    """

    display_name = "Live Data"
    description = "启动 Binance API 服务并提供 OHLCV 数据、账户信息、订单管理（按 session 隔离）"
    icon = "database"
    name = "LiveData"

    inputs = [
        StrInput(
            name="custom_session_id",
            display_name="Session ID（可选）",
            info=(
                "会话标识，用于隔离不同账号的交易数据。"
                "留空则自动基于 flow_id 生成 — 不同 flow 天然隔离，无需手动填写。"
                "仅在需要跨重启保持固定 ID 或自定义名称时才手动指定。"
            ),
            value="",
            advanced=True,
        ),
        DropdownInput(
            name="mode",
            display_name="Trading Mode",
            info="交易模式: online = 实盘, sim = 模拟",
            options=["online", "sim"],
            value="online",
        ),
        SecretStrInput(
            name="binance_api_key",
            display_name="Binance API Key",
            info="Binance API Key（online 模式必填，留空则从 .env 的 BINANCE_API_KEY 读取）",
            value="",
        ),
        SecretStrInput(
            name="binance_api_secret",
            display_name="Binance API Secret",
            info="Binance API Secret（online 模式必填，留空则从 .env 的 BINANCE_API_SECRET 读取）",
            value="",
        ),
        FloatInput(
            name="sim_initial_balance",
            display_name="Sim Initial Balance",
            info="模拟模式初始余额 (USDT)",
            value=10000.0,
            advanced=True,
        ),
        StrInput(
            name="symbols",
            display_name="Symbols",
            info="逗号分隔的交易对 (如 BTCUSDT,ETHUSDT)",
            value="BTCUSDT",
        ),
        IntInput(
            name="port",
            display_name="Port",
            info="API 服务端口",
            value=8000,
        ),
        IntInput(
            name="poll_interval",
            display_name="Poll Interval (s)",
            info="OHLCV 数据采集间隔（秒）",
            value=60,
        ),
        StrInput(
            name="api_base_url",
            display_name="API Base URL",
            info="如果 API 已在外部启动，直接填写 URL 跳过内部启动（留空则自动启动）",
            value="",
            advanced=True,
        ),
    ]

    outputs = [
        Output(display_name="API URL", name="api_url", method="get_api_url"),
        Output(display_name="Server Status", name="server_status", method="get_server_status"),
    ]

    # Class-level: {port: {"thread": t, "app": app, "server": srv}}
    _running_servers: dict = {}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._server_thread = None
        self._app = None

    def _resolve_session_id(self) -> str:
        """解析最终使用的 session_id。

        优先级:
          1. custom_session_id（手动固定，适合调试或指定名称）
          2. 自动派生：ses_ + md5(user_id + flow_id)[:12]
             → 同一 flow 始终相同（数据持续积累）
             → 不同 flow / 不同用户 均互相隔离
        """
        custom = getattr(self, "custom_session_id", "")
        if custom and custom.strip():
            return custom.strip()
        return _derive_session_id(self)

    def _start_server(self):
        """在后台线程启动 Binance API 服务。"""
        # 如果用户指定了外部 URL，跳过内部启动
        if hasattr(self, "api_base_url") and self.api_base_url and self.api_base_url.strip():
            return

        import uvicorn
        import socket

        port = self.port

        # Check if already running on this port
        if port in LiveDataComponent._running_servers:
            info = LiveDataComponent._running_servers[port]
            if info["thread"].is_alive():
                # Also verify the port is actually bound (guards against stale state
                # after a previous process died without clearing _running_servers)
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        self._app = info["app"]
                        self._server_thread = info["thread"]
                        return
                except OSError:
                    pass  # port not reachable — fall through and restart
            del LiveDataComponent._running_servers[port]

        # Parse symbols
        symbols = [s.strip().upper() for s in self.symbols.split(",") if s.strip()]

        # Resolve data directory (fixed internal path)
        data_dir = os.path.join(ROOT_PATH, "workdir", "binance_data")

        # Import and create app
        from src.api.binance import create_app

        app = create_app(
            symbols=symbols,
            data_dir=data_dir,
            poll_interval=self.poll_interval,
            ohlcv_market="spot",
        )

        self._app = app

        # Start uvicorn in background thread
        config = uvicorn.Config(
            app,
            host="0.0.0.0",
            port=port,
            log_level="info",
        )
        server = uvicorn.Server(config)

        thread = threading.Thread(
            target=server.run,
            daemon=True,
            name=f"live-data-{port}",
        )
        thread.start()

        self._server_thread = thread
        LiveDataComponent._running_servers[port] = {
            "thread": thread,
            "app": app,
            "server": server,
        }

    def _resolve_binance_keys(self) -> tuple:
        """解析 Binance API Key / Secret：组件输入优先，其次环境变量。

        注意：不再将 key 写回 os.environ，避免多个 flow 同时运行时互相覆盖
        彼此的 Binance API Key（进程级环境变量是所有 flow 共享的）。
        """
        api_key = getattr(self, "binance_api_key", "") or ""
        api_secret = getattr(self, "binance_api_secret", "") or ""
        if not api_key.strip():
            api_key = os.environ.get("BINANCE_API_KEY", "")
        if not api_secret.strip():
            api_secret = os.environ.get("BINANCE_API_SECRET", "")
        return api_key.strip(), api_secret.strip()

    def _register_session(self, base_url: str, session_id: str):
        """向 API 注册当前 session（每次都重新注册，确保 key/symbols 最新）。

        若 session 已存在则先删除再重新注册，保证 WS 和 key 是最新的。
        """
        import requests as req_lib

        mode = getattr(self, "mode", "online")
        api_key, api_secret = "", ""
        if mode == "online":
            api_key, api_secret = self._resolve_binance_keys()

        payload: dict = {
            "session_id": session_id,
            "mode": mode,
        }

        if mode == "online":
            payload["api_key"] = api_key
            payload["api_secret"] = api_secret
        else:
            payload["initial_balance"] = getattr(self, "sim_initial_balance", 10000.0)

        symbols = [s.strip().upper() for s in self.symbols.split(",") if s.strip()]
        payload["symbols"] = symbols

        try:
            resp = req_lib.post(f"{base_url}/api/sessions/register", json=payload, timeout=10)
            if resp.ok:
                return
            body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
            detail = str(body.get("detail", "")).lower()
            if "already" in detail or "exists" in detail:
                req_lib.delete(f"{base_url}/api/sessions/{session_id}", timeout=5)
                resp2 = req_lib.post(f"{base_url}/api/sessions/register", json=payload, timeout=10)
                if not resp2.ok:
                    import sys
                    print(f"[LiveData] 重新注册 session 失败: {resp2.status_code} {resp2.text}", file=sys.stderr)
            else:
                import sys
                print(f"[LiveData] 注册 session 失败: {resp.status_code} {body}", file=sys.stderr)
        except Exception as e:
            import sys
            print(f"[LiveData] 注册 session 异常: {e}", file=sys.stderr)

    def _get_base_url(self) -> str:
        """获取 API 基础 URL。"""
        if hasattr(self, "api_base_url") and self.api_base_url and self.api_base_url.strip():
            return self.api_base_url.strip().rstrip("/")
        return f"http://localhost:{self.port}"

    def get_api_url(self) -> Data:
        """启动服务、注册 session，返回 API URL + session_id（供下游组件使用）。"""
        self._start_server()
        time.sleep(1)  # brief wait for server startup

        base_url = self._get_base_url()
        session_id = self._resolve_session_id()
        mode = getattr(self, "mode", "online")

        self._register_session(base_url, session_id)

        symbols = [s.strip().upper() for s in self.symbols.split(",") if s.strip()]
        return Data(data={
            "url": base_url,
            "symbols": symbols,
            "port": self.port,
            "session_id": session_id,
            "mode": mode,
        })

    def get_server_status(self) -> Data:
        """返回服务状态信息。"""
        self._start_server()

        base_url = self._get_base_url()
        session_id = self._resolve_session_id()
        mode = getattr(self, "mode", "online")

        self._register_session(base_url, session_id)

        symbols = [s.strip().upper() for s in self.symbols.split(",") if s.strip()]
        is_alive = self._server_thread is not None and self._server_thread.is_alive()
        return Data(data={
            "url": base_url,
            "running": is_alive or bool(self.api_base_url and self.api_base_url.strip()),
            "port": self.port,
            "symbols": symbols,
            "poll_interval": self.poll_interval,
            "data_dir": os.path.join(ROOT_PATH, "workdir", "binance_data"),
            "session_id": session_id,
            "mode": mode,
        })
