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


def _get_flow_key(component: Component) -> str:
    """获取当前 flow 的稳定唯一标识（user_id + flow_id 的 hash）。

    同一用户的同一 flow 始终返回相同的 key，不同 flow 返回不同 key。
    用于追踪"上一次 run 留下的 session"以便清理。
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
        return "flow_" + hashlib.md5(":".join(parts).encode()).hexdigest()[:16]
    return "flow_default"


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
            display_name="Session ID（多账号必填）",
            info=(
                "会话标识，用于隔离不同账号的交易数据。"
                "⚠️ 如果你在同一个 Langflow 用户下运行多个 flow（对应不同 Binance 账号），"
                "必须为每个 flow 填写不同的唯一 ID（如 account_a / account_b），"
                "否则多个 flow 会共用同一个 session，导致账号互相覆盖！"
                "留空则由系统自动生成（仅单账号场景下安全）。"
            ),
            value="",
            advanced=False,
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
            value="BTCUSDT,ETHUSDT",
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

    # Class-level tracking of running servers to avoid double-start
    _running_servers: dict = {}
    # Class-level tracking of registered sessions per port
    _registered_sessions: dict = {}  # {(port, session_id): True}
    # 每次 Run Flow 生成新 UUID，通过 (flow_key, langflow_run_id) 缓存，
    # 保证同一次运行内多个组件调用拿到相同的 session_id。
    _run_session_cache: dict = {}  # {cache_key: trading_session_id}
    # 记录每个 flow_key 最近一次活跃的 trading_session_id，用于新 run 时清理旧 session。
    _flow_last_session: dict = {}  # {flow_key: trading_session_id}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._server_thread = None
        self._app = None

    def _resolve_session_id(self) -> str:
        """解析最终使用的 session_id。

        优先级:
          1. custom_session_id（手动固定 ID，适合多账号明确区分的场景）
          2. 自动生成：每次 Run Flow 产生新 UUID，同一次运行内复用同一 ID
             → 不同 run / 不同 flow / 不同用户 均互相隔离
        """
        custom = getattr(self, "custom_session_id", "")
        if custom and custom.strip():
            return custom.strip()
        return self._get_or_create_run_session()

    def _get_or_create_run_session(self) -> str:
        """每次 Run Flow 生成新的 UUID session_id，同一次运行内保持稳定。

        Langflow 每次点击 Run Flow 会产生新的 _session_id（run 级唯一标识）。
        以 (flow_key, langflow_run_id) 为 cache key：
          - 相同 run 内多次调用 → 命中缓存 → 返回同一 session_id
          - 新 run → cache miss → 生成新 UUID → 返回新 session_id
        """
        import uuid

        flow_key = _get_flow_key(self)

        # Langflow 的 run-level session ID（每次 Run Flow 不同）
        langflow_run_id = getattr(self, "_session_id", None)

        if langflow_run_id:
            cache_key = f"{flow_key}:{langflow_run_id}"
        else:
            # 无法区分 run（非 playground 触发）→ 使用 flow_key 作为 stable session
            cache_key = flow_key

        if cache_key in LiveDataComponent._run_session_cache:
            return LiveDataComponent._run_session_cache[cache_key]

        # 新 run → 生成新 UUID session
        new_sid = "ses_" + uuid.uuid4().hex[:12]
        LiveDataComponent._run_session_cache[cache_key] = new_sid

        # 记录旧 session（供 _cleanup_prev_session 使用），再更新为新 session
        old_sid = LiveDataComponent._flow_last_session.get(flow_key)
        LiveDataComponent._flow_last_session[flow_key] = new_sid

        # 将旧 session_id 附到实例，供 get_api_url 调用时清理
        self._prev_session_id = old_sid if old_sid != new_sid else None

        return new_sid

    def _cleanup_prev_session(self, base_url: str):
        """向后端 API 删除上一次 run 遗留的旧 session（如有）。

        旧 session 删除后，其对应的 StrategyRunner 会在下一次心跳时
        检测到 404 → 自动停止循环，避免多个 runner 并发运行同一账号。
        """
        import requests as req_lib
        old_sid = getattr(self, "_prev_session_id", None)
        if not old_sid:
            return
        try:
            req_lib.delete(f"{base_url}/api/sessions/{old_sid}", timeout=5)
        except Exception:
            pass
        self._prev_session_id = None

    def _start_server(self):
        """在后台线程启动 Binance API 服务。"""
        # 如果用户指定了外部 URL，跳过内部启动
        if hasattr(self, "api_base_url") and self.api_base_url and self.api_base_url.strip():
            return

        import uvicorn

        port = self.port

        # Check if already running on this port
        if port in LiveDataComponent._running_servers:
            info = LiveDataComponent._running_servers[port]
            if info["thread"].is_alive():
                self._app = info["app"]
                self._server_thread = info["thread"]
                return
            else:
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
        """向 API 注册当前 session（若已注册则先移除旧 session 再重新注册）。"""
        import requests as req_lib

        port = self.port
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

        key = (port, session_id)
        try:
            resp = req_lib.post(f"{base_url}/api/sessions/register", json=payload, timeout=10)
            if resp.ok:
                LiveDataComponent._registered_sessions[key] = True
            else:
                body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
                detail = str(body.get("detail", "")).lower()
                if "already" in detail or "exists" in detail:
                    req_lib.delete(
                        f"{base_url}/api/sessions/{session_id}",
                        timeout=5,
                    )
                    resp2 = req_lib.post(
                        f"{base_url}/api/sessions/register",
                        json=payload, timeout=10,
                    )
                    if resp2.ok:
                        LiveDataComponent._registered_sessions[key] = True
        except Exception:
            pass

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

        # 清理上一次 run 留下的旧 session（新 run 才会有 _prev_session_id）
        self._cleanup_prev_session(base_url)

        # 注册当前 session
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

        # 注册 session（get_api_url 已做了清理，这里直接注册）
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
