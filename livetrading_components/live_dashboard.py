"""
Live Dashboard Component for Langflow

独立 Dashboard 应用：接收 Live Data 输出的 API URL，启动独立的 Web 服务提供看板页面。
Dashboard 内置反向代理，浏览器所有请求只走 Dashboard 端口 (8001)，
API 端口 (8000) 无需对外开放。

架构:
  浏览器 → (ngrok 8001) → Dashboard /dashboard  → 返回 HTML
  浏览器 → (ngrok 8001) → Dashboard /api/*       → 内部转发 → localhost:8000

用法（Langflow 工作流）:
  Live Data → [api_url] → Live Dashboard → [dashboard_url] → Live Web View → Chat Output

远程访问配置:
  ngrok 只需隧道 Dashboard 端口 (8001):
    编辑 ~/.config/ngrok/ngrok.yml:
      tunnels:
        langflow:
          addr: 7860
          proto: http
        dashboard:
          addr: 8001
          proto: http
    启动: ngrok start --all

  组件会自动从 ngrok API 获取 8001 端口的公网 URL。
"""

import os
import sys
import json
from pathlib import Path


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
    IntInput,
    Output,
)
from langflow.schema import Data
from langflow.schema.message import Message

def _query_ngrok_tunnel(port):
    """查询 ngrok 本地 API，获取指定端口的公网 URL。

    ngrok 运行时会在 localhost:4040 暴露管理 API，
    GET /api/tunnels 返回所有活跃隧道信息。

    Returns:
        公网 URL (str) 或 None
    """
    try:
        from urllib.request import urlopen, Request
        req = Request("http://localhost:4040/api/tunnels")
        resp = urlopen(req, timeout=3)
        data = json.loads(resp.read().decode())

        for tunnel in data.get("tunnels", []):
            # tunnel["config"]["addr"] 形如 "http://localhost:8000"
            addr = tunnel.get("config", {}).get("addr", "")
            tunnel_url = tunnel.get("public_url", "")

            # 匹配端口号
            if str(port) in addr and tunnel_url:
                # 优先 HTTPS
                if tunnel_url.startswith("http://"):
                    tunnel_url = tunnel_url.replace("http://", "https://", 1)
                return tunnel_url

    except Exception:
        pass

    return None


class LiveDashboardComponent(Component):
    """
    Live Dashboard Component

    接收 Live Data 的 API URL，启动独立 Dashboard 服务（内置反向代理），
    输出 Dashboard URL 给 Live Web View 展示。
    自动检测 ngrok 隧道，让远程浏览器可访问服务器上的页面。
    """

    display_name = "Live Dashboard"
    description = "构造实时交易看板 URL 并转发给 Web View 展示（自动检测 ngrok 公网地址）"
    icon = "activity"
    name = "LiveDashboard"

    # Class-level: track running dashboard servers {key: (thread, port)}
    _servers: dict = {}

    inputs = [
        HandleInput(
            name="api_data",
            display_name="API / Strategy Data",
            info="连接 Live Strategy 的 Strategy Data 输出（含 url, session_id, strategy_name）",
            input_types=["Data"],
            required=False,
        ),
        StrInput(
            name="api_url",
            display_name="API URL",
            info="手动输入 API 地址（未连接 Live Data 时使用），如 http://localhost:8000",
            value="",
        ),
        IntInput(
            name="height",
            display_name="Height (px)",
            info="Dashboard iframe 高度（像素）",
            value=750,
        ),
    ]

    outputs = [
        Output(display_name="Dashboard URL", name="dashboard_url", method="get_dashboard_url"),
        Output(display_name="Dashboard Page", name="dashboard_page", method="get_dashboard_page"),
    ]

    def _resolve_api_url(self) -> str:
        """解析数据 API 地址（Live Data 输出或手动输入）。"""
        if hasattr(self, "api_data") and self.api_data is not None:
            data = self.api_data
            if hasattr(data, "data") and isinstance(data.data, dict):
                url = data.data.get("url", "")
                if url:
                    return url.strip().rstrip("/")
            if isinstance(data, dict):
                url = data.get("url", "")
                if url:
                    return url.strip().rstrip("/")
            if isinstance(data, str) and data.strip():
                return data.strip().rstrip("/")

        if hasattr(self, "api_url") and self.api_url and self.api_url.strip():
            return self.api_url.strip().rstrip("/")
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

    def _resolve_strategy_name(self) -> str:
        """从 HandleInput 连接中解析 strategy_name（Live Strategy 输出）。"""
        if hasattr(self, "api_data") and self.api_data is not None:
            data = self.api_data
            if hasattr(data, "data") and isinstance(data.data, dict):
                name = data.data.get("strategy_name", "")
                if name:
                    return name
            if isinstance(data, dict):
                name = data.get("strategy_name", "")
                if name:
                    return name
        return ""

    @classmethod
    def _create_dashboard_app(cls, api_internal_url: str, strategy_name: str = ""):
        """创建 Dashboard FastAPI 应用，内置反向代理到内部 API。

        Session 路由方案：
          - GET /dashboard?session_id=ses_xxx → 返回 HTML（SESSION_ID 从 URL param 动态读取）
          - /api/* 反向代理：从请求的 X-Session-Id header 或 ?session_id= query param 注入
            session header，确保不同账号的请求打到正确的后端 session。
        """
        import httpx
        from fastapi import FastAPI, Request
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import HTMLResponse, Response
        from src.api.binance import DASHBOARD_HTML

        app = FastAPI(title="Live Trading Dashboard", docs_url=None, redoc_url=None)
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        # 缓存 dashboard.py 路径（用于开发热重载）
        _dashboard_src_path = str(
            Path(__file__).resolve().parent.parent / "src" / "api" / "binance" / "dashboard.py"
        )
        backend_base = api_internal_url.rstrip("/")

        def _load_html(session_id: str = "") -> str:
            """从磁盘重新读取 DASHBOARD_HTML（开发时热重载），
            并注入 session_id / strategy_name 为 JS 常量。
            """
            import re as _re
            raw = DASHBOARD_HTML
            try:
                with open(_dashboard_src_path, "r", encoding="utf-8") as fh:
                    src = fh.read()
                m = _re.search(r'DASHBOARD_HTML\s*=\s*r"""(.*?)"""', src, _re.DOTALL)
                if m:
                    raw = m.group(1)
            except Exception:
                pass
            h = raw.replace("__API_BASE__", "")
            h = h.replace("__SESSION_ID__", session_id)
            h = h.replace("__STRATEGY_NAME__", strategy_name)
            return h

        @app.get("/", response_class=HTMLResponse)
        @app.get("/dashboard", response_class=HTMLResponse)
        async def serve_dashboard(session_id: str = ""):
            """返回注入了 session_id 的 Dashboard HTML。
            session_id 从 URL query param 读取并直接嵌入 HTML，
            不依赖浏览器端 JS 解析 URL，在 iframe / ngrok 场景下均可靠。
            """
            return HTMLResponse(content=_load_html(session_id))

        # 反向代理: /api/* → localhost:8000/api/*
        # session_id 注入优先级：
        #   1. 请求已携带 X-Session-Id header（JS 发送）
        #   2. URL query param ?session_id=xxx（API 请求时带上的 fallback）
        @app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
        async def reverse_proxy(request: Request, path: str):
            target_url = f"{backend_base}/api/{path}"
            # 构建 query string，去掉 session_id（不传给后端，后端用 header）
            params = dict(request.query_params)
            sid_from_param = params.pop("session_id", "")
            if params:
                from urllib.parse import urlencode
                target_url += f"?{urlencode(params)}"

            fwd_headers = {
                k: v for k, v in request.headers.items()
                if k.lower() not in ("host", "content-length")
            }
            # 如果 JS 未发送 X-Session-Id，从 query param 补充
            if "x-session-id" not in {k.lower() for k in fwd_headers} and sid_from_param:
                fwd_headers["X-Session-Id"] = sid_from_param

            body = await request.body()
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.request(
                    method=request.method,
                    url=target_url,
                    headers=fwd_headers,
                    content=body,
                )
            excluded = {"content-encoding", "content-length", "transfer-encoding"}
            resp_headers = {
                k: v for k, v in resp.headers.items()
                if k.lower() not in excluded
            }
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                headers=resp_headers,
            )

        @app.get("/health")
        async def dashboard_health():
            return {"status": "ok", "service": "dashboard", "backend": backend_base}

        return app

    @classmethod
    def _run_server(cls, api_url: str, port: int = 8001, strategy_name: str = "") -> int:
        """在后台线程启动 Dashboard 服务。同一 api_url 只启动一个服务实例。

        多个 session 共享同一个 Dashboard server，通过 URL ?session_id= 路由区分。
        """
        import threading
        import time

        key = api_url.strip().rstrip("/")
        if key in cls._servers:
            info = cls._servers[key]
            if info["thread"].is_alive():
                return info["port"]
            del cls._servers[key]

        import uvicorn
        app = cls._create_dashboard_app(api_url.strip().rstrip("/"), strategy_name=strategy_name)

        def _run():
            uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")

        t = threading.Thread(target=_run, daemon=True, name=f"dashboard-{port}")
        t.start()
        cls._servers[key] = {"thread": t, "port": port}
        time.sleep(0.8)
        return port

    def _start_dashboard(self) -> tuple:
        """启动 Dashboard 服务，返回 (port, session_id)。"""
        api_url = self._resolve_api_url()
        if not api_url:
            return 0, ""
        session_id = self._resolve_session_id()
        strategy_name = self._resolve_strategy_name()
        port = self._run_server(api_url, strategy_name=strategy_name)
        return port, session_id

    def _get_dashboard_url(self) -> str:
        """获取 Dashboard 的对外访问 URL（含 ?session_id= 参数）。

        优先查询 ngrok 隧道（dashboard 端口 8001），
        如果有隧道返回公网地址，否则返回 localhost。
        URL 中携带 session_id，JS 从 search params 读取以发送正确的 X-Session-Id header。
        """
        port, session_id = self._start_dashboard()
        if not port:
            return ""

        public_url = _query_ngrok_tunnel(port)
        base = public_url if public_url else f"http://127.0.0.1:{port}"

        if session_id:
            return f"{base}/dashboard?session_id={session_id}"
        return f"{base}/dashboard"

    def get_dashboard_url(self) -> Data:
        """输出 Dashboard URL 为 Data（供 Live Web View 连接）。

        自动检测 ngrok 隧道：如果 dashboard 端口 (8001) 有 ngrok 隧道，
        输出公网地址；否则输出 localhost。URL 已包含 ?session_id= 参数。
        """
        url = self._get_dashboard_url()
        if not url:
            return Data(data={
                "url": "",
                "title": "Live Trading Dashboard",
                "error": "未提供 API URL，请连接 Live Data 或手动输入 API 地址",
            })

        return Data(data={
            "url": url,
            "title": "Live Trading Dashboard",
        })

    def get_dashboard_page(self) -> Message:
        """输出 Dashboard 为内嵌 iframe 的 Message（可直连 Chat Output）。"""
        url = self._get_dashboard_url()
        if not url:
            return Message(
                text="**Error:** 未提供 API URL。请连接 Live Data 组件或手动输入 API 地址。"
            )

        height = self.height or 750
        html = f'<iframe src="{url}" title="Live Trading Dashboard" height="{height}" width="100%"></iframe>'
        return Message(text=html)
