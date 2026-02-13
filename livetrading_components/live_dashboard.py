"""
Live Dashboard Component for Langflow

轻量级组件：接收 Live Data 输出的 API URL，构造 Dashboard 页面 URL，
转发给 Live Web View 进行 iframe 展示。

支持 ngrok 隧道：将 localhost URL 自动转为公网可访问地址，
这样远程浏览器的 iframe 可以正常加载服务器上的 Dashboard。

用法（Langflow 工作流）:
  Live Data → [api_url] → Live Dashboard → [dashboard_url] → Live Web View → Chat Output
"""

import os
import sys
from pathlib import Path
from urllib.parse import urlparse, urlunparse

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
    BoolInput,
    Output,
)
from langflow.schema import Data
from langflow.schema.message import Message


class LiveDashboardComponent(Component):
    """
    Live Dashboard Component

    接收 Live Data 的 API URL，构造 Dashboard 页面 URL，
    输出给 Live Web View 展示，或直接输出 iframe Message。
    支持 ngrok 公网隧道，让远程浏览器可访问服务器上的页面。
    """

    # Class-level cache: port → ngrok public URL
    # Prevents duplicate tunnels when component is rebuilt
    _ngrok_tunnels: dict = {}

    display_name = "Live Dashboard"
    description = "构造实时交易看板 URL 并转发给 Web View 展示（支持 ngrok 公网隧道）"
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
        BoolInput(
            name="enable_ngrok",
            display_name="Enable ngrok",
            info="启用 ngrok 公网隧道，将 localhost URL 转为远程可访问的公网地址（需要 pip install pyngrok）",
            value=True,
        ),
        SecretStrInput(
            name="ngrok_auth_token",
            display_name="ngrok Auth Token",
            info="ngrok 认证 token（https://dashboard.ngrok.com/get-started/your-authtoken，留空则使用 NGROK_AUTHTOKEN 环境变量）",
            value="",
        ),
    ]

    outputs = [
        Output(display_name="Dashboard URL", name="dashboard_url", method="get_dashboard_url"),
        Output(display_name="Dashboard Page", name="dashboard_page", method="get_dashboard_page"),
    ]

    def _resolve_api_url(self) -> str:
        """从 HandleInput 连接或手动输入中解析 API URL（原始 localhost URL）。"""
        # Priority 1: connected Data from Live Data component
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

        # Priority 2: manual URL text input
        if hasattr(self, "api_url") and self.api_url and self.api_url.strip():
            base = self.api_url.strip().rstrip("/")
            return f"{base}/dashboard"

        return ""

    # ------------------------------------------------------------------
    # ngrok 隧道管理
    # ------------------------------------------------------------------

    @staticmethod
    def _is_local_url(url: str) -> bool:
        """判断 URL 是否指向本地服务。"""
        parsed = urlparse(url)
        host = parsed.hostname or ""
        return host in ("localhost", "127.0.0.1", "0.0.0.0", "::1")

    @staticmethod
    def _get_port_from_url(url: str) -> int | None:
        """从 URL 中提取端口号。"""
        parsed = urlparse(url)
        if parsed.port:
            return parsed.port
        return 443 if parsed.scheme == "https" else 80

    @staticmethod
    def _replace_base_url(original_url: str, new_base: str) -> str:
        """替换 URL 的 scheme+host+port，保留 path/query/fragment。

        Example:
            original: http://localhost:8000/dashboard
            new_base: https://abcd1234.ngrok-free.app
            result:   https://abcd1234.ngrok-free.app/dashboard
        """
        orig = urlparse(original_url)
        base = urlparse(new_base)
        return urlunparse(orig._replace(scheme=base.scheme, netloc=base.netloc))

    def _to_public_url(self, local_url: str) -> str:
        """如果启用了 ngrok，将 localhost URL 转为公网 URL；否则原样返回。"""
        if not self.enable_ngrok:
            return local_url

        if not self._is_local_url(local_url):
            return local_url  # 已经是公网地址

        port = self._get_port_from_url(local_url)
        if port is None:
            return local_url

        # 复用已有隧道
        if port in LiveDashboardComponent._ngrok_tunnels:
            return self._replace_base_url(local_url, LiveDashboardComponent._ngrok_tunnels[port])

        # 创建新隧道
        try:
            from pyngrok import ngrok, conf

            auth_token = ""
            if hasattr(self, "ngrok_auth_token") and self.ngrok_auth_token:
                auth_token = self.ngrok_auth_token.strip()
            if not auth_token:
                auth_token = os.environ.get("NGROK_AUTHTOKEN", "")
            if auth_token:
                conf.get_default().auth_token = auth_token

            tunnel = ngrok.connect(port, "http")
            public_url = tunnel.public_url
            if public_url.startswith("http://"):
                public_url = public_url.replace("http://", "https://", 1)

            LiveDashboardComponent._ngrok_tunnels[port] = public_url
            print(f"[Live Dashboard] ngrok tunnel established: {public_url} -> localhost:{port}")
            return self._replace_base_url(local_url, public_url)

        except ImportError:
            print("[Live Dashboard] pyngrok not installed. Run: pip install pyngrok")
            return local_url
        except Exception as e:
            print(f"[Live Dashboard] Failed to start ngrok: {e}")
            return local_url

    # ------------------------------------------------------------------
    # 输出
    # ------------------------------------------------------------------

    def get_dashboard_url(self) -> Data:
        """输出 Dashboard URL 为 Data（供 Live Web View 连接）。

        如果启用了 ngrok，输出的 url 已经是公网地址，Web View 直接用即可。
        """
        url = self._resolve_api_url()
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
        url = self._resolve_api_url()
        if not url:
            return Message(
                text="**Error:** 未提供 API URL。请连接 Live Data 组件或手动输入 API 地址。"
            )

        public_url = self._to_public_url(url)
        height = self.height or 750
        html = f'<iframe src="{public_url}" title="Live Trading Dashboard" height="{height}" width="100%"></iframe>'
        return Message(text=html)
