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

    @classmethod
    def _create_dashboard_app(cls, api_internal_url: str, session_id: str = ""):
        """创建 Dashboard FastAPI 应用，内置反向代理到内部 API。"""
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

        # 动态读取 HTML: 每次请求从文件重新加载，开发时无需重启即可看到更改
        _dashboard_py_path = str(Path(__file__).resolve())
        _sid = session_id
        backend_base = api_internal_url.rstrip("/")

        def _load_html() -> str:
            """从磁盘重新读取 DASHBOARD_HTML 并替换占位符。"""
            import re as _re
            try:
                with open(_dashboard_py_path, "r", encoding="utf-8") as fh:
                    src = fh.read()
                # 提取 DASHBOARD_HTML = r"""..."""  之间的内容
                m = _re.search(r'DASHBOARD_HTML\s*=\s*r"""(.*?)"""', src, _re.DOTALL)
                if m:
                    raw = m.group(1)
                else:
                    raw = DASHBOARD_HTML
            except Exception:
                raw = DASHBOARD_HTML
            h = raw.replace("__API_BASE__", "")
            h = h.replace("__SESSION_ID__", _sid)
            return h

        @app.get("/", response_class=HTMLResponse)
        @app.get("/dashboard", response_class=HTMLResponse)
        async def serve_dashboard():
            return HTMLResponse(content=_load_html())

        # 反向代理: /api/* → localhost:8000/api/*
        @app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
        async def reverse_proxy(request: Request, path: str):
            target_url = f"{backend_base}/api/{path}"
            if request.url.query:
                target_url += f"?{request.url.query}"
            fwd_headers = {
                k: v for k, v in request.headers.items()
                if k.lower() not in ("host", "content-length")
            }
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
    def _run_server(cls, api_url: str, session_id: str = "", port: int = 8001) -> int:
        """在后台线程启动 Dashboard 服务。同一 api_url + session_id 只启动一次。"""
        import threading
        import time

        key = api_url.strip().rstrip("/") + "|" + session_id
        if key in cls._servers:
            _, p = cls._servers[key]
            return p

        import uvicorn
        app = cls._create_dashboard_app(api_url.strip().rstrip("/"), session_id=session_id)

        def _run():
            uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        cls._servers[key] = (t, port)
        time.sleep(0.8)
        return port

    def _start_dashboard(self) -> int:
        """启动 Dashboard 服务，返回端口号。"""
        api_url = self._resolve_api_url()
        if not api_url:
            return 0
        session_id = self._resolve_session_id()
        return self._run_server(api_url, session_id=session_id)

    def _get_dashboard_url(self) -> str:
        """获取 Dashboard 的对外访问 URL。

        优先查询 ngrok 隧道（dashboard 端口 8001），
        如果有隧道返回公网地址，否则返回 localhost。
        """
        port = self._start_dashboard()
        if not port:
            return ""

        public_url = _query_ngrok_tunnel(port)
        if public_url:
            return public_url

        return f"http://127.0.0.1:{port}"

    def get_dashboard_url(self) -> Data:
        """输出 Dashboard URL 为 Data（供 Live Web View 连接）。

        自动检测 ngrok 隧道：如果 dashboard 端口 (8001) 有 ngrok 隧道，
        输出公网地址；否则输出 localhost。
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
