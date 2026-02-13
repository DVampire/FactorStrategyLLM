"""
Live Dashboard Component for Langflow

轻量级组件：接收 Live Data 输出的 API URL，构造 Dashboard 页面 URL，
转发给 Live Web View 进行 iframe 展示。

自动检测 ngrok 隧道：通过 ngrok 本地 API (localhost:4040) 自动获取
API 端口对应的公网 URL，无需手动填写。

用法（Langflow 工作流）:
  Live Data → [api_url] → Live Dashboard → [dashboard_url] → Live Web View → Chat Output

远程访问配置:
  在服务器上配置 ngrok 同时隧道 Langflow 和 API 两个端口:
    编辑 ~/.config/ngrok/ngrok.yml:
      tunnels:
        langflow:
          addr: 7860
          proto: http
        api:
          addr: 8000
          proto: http
    启动: ngrok start --all

  组件会自动从 ngrok API 获取 8000 端口的公网 URL。
"""

import os
import sys
import json
from pathlib import Path
from urllib.parse import urlparse, urlunparse

try:
    from urllib.request import urlopen, Request
    from urllib.error import URLError
except ImportError:
    urlopen = None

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
    if urlopen is None:
        return None

    try:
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

    接收 Live Data 的 API URL，构造 Dashboard 页面 URL，
    输出给 Live Web View 展示，或直接输出 iframe Message。
    自动检测 ngrok 隧道，让远程浏览器可访问服务器上的页面。
    """

    display_name = "Live Dashboard"
    description = "构造实时交易看板 URL 并转发给 Web View 展示（自动检测 ngrok 公网地址）"
    icon = "activity"
    name = "LiveDashboard"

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

    def _resolve_local_url(self) -> str:
        """解析本地 API URL。"""
        if hasattr(self, "api_data") and self.api_data is not None:
            data = self.api_data
            if hasattr(data, "data") and isinstance(data.data, dict):
                dashboard_url = data.data.get("dashboard_url", "")
                if dashboard_url:
                    return dashboard_url
                url = data.data.get("url", "")
                if url:
                    return f"{url.rstrip('/')}/dashboard"
            if isinstance(data, dict):
                dashboard_url = data.get("dashboard_url", "")
                if dashboard_url:
                    return dashboard_url
                url = data.get("url", "")
                if url:
                    return f"{url.rstrip('/')}/dashboard"
            if isinstance(data, str) and data.strip():
                return f"{data.strip().rstrip('/')}/dashboard"

        if hasattr(self, "api_url") and self.api_url and self.api_url.strip():
            base = self.api_url.strip().rstrip("/")
            return f"{base}/dashboard"

        return ""

    def _to_public_url(self, local_url: str) -> str:
        """自动检测 ngrok 隧道，将 localhost URL 替换为公网地址。

        1. 解析 local_url 的端口
        2. 查询 ngrok API 获取该端口的公网 URL
        3. 替换 scheme + host，保留 path/query/fragment

        如果 ngrok 未运行或端口没有隧道，原样返回 localhost URL。
        """
        parsed = urlparse(local_url)
        host = parsed.hostname or ""

        # 只对 localhost 地址做转换
        if host not in ("localhost", "127.0.0.1", "0.0.0.0", "::1"):
            return local_url

        port = parsed.port
        if not port:
            return local_url

        # 查询 ngrok 本地 API
        public_base = _query_ngrok_tunnel(port)
        if not public_base:
            return local_url

        # 替换 scheme + host + port，保留 path / query / fragment
        base = urlparse(public_base)
        return urlunparse(parsed._replace(scheme=base.scheme, netloc=base.netloc))

    def get_dashboard_url(self) -> Data:
        """输出 Dashboard URL 为 Data（供 Live Web View 连接）。

        自动检测 ngrok 隧道，如果 API 端口有 ngrok 隧道，
        输出的 url 就是公网地址；否则输出 localhost。
        """
        url = self._resolve_local_url()
        if not url:
            return Data(data={
                "url": "",
                "title": "Live Trading Dashboard",
                "error": "未提供 API URL，请连接 Live Data 或手动输入 API 地址",
            })

        public_url = self._to_public_url(url)
        return Data(data={
            "url": public_url,
            "title": "Live Trading Dashboard",
        })

    def get_dashboard_page(self) -> Message:
        """输出 Dashboard 为内嵌 iframe 的 Message（可直连 Chat Output）。"""
        url = self._resolve_local_url()
        if not url:
            return Message(
                text="**Error:** 未提供 API URL。请连接 Live Data 组件或手动输入 API 地址。"
            )

        public_url = self._to_public_url(url)
        height = self.height or 750
        html = f'<iframe src="{public_url}" title="Live Trading Dashboard" height="{height}" width="100%"></iframe>'
        return Message(text=html)
