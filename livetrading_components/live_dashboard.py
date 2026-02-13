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


# ---------------------------------------------------------------------------
# ngrok 隧道管理（独立函数，避免 Langflow exec 沙箱的作用域问题）
# ---------------------------------------------------------------------------

def _is_local(url):
    parsed = urlparse(url)
    host = parsed.hostname or ""
    return host in ("localhost", "127.0.0.1", "0.0.0.0", "::1")


def _get_port(url):
    parsed = urlparse(url)
    if parsed.port:
        return parsed.port
    return 443 if parsed.scheme == "https" else 80


def _replace_base(original_url, new_base):
    """替换 URL 的 scheme+host+port，保留 path/query/fragment。"""
    orig = urlparse(original_url)
    base = urlparse(new_base)
    return urlunparse(orig._replace(scheme=base.scheme, netloc=base.netloc))


# 隧道缓存放在函数属性上，exec 沙箱中也可访问
def _get_or_create_tunnel(port, auth_token=""):
    """获取或创建 ngrok 隧道，返回公网 URL。失败返回 None。"""
    if not hasattr(_get_or_create_tunnel, "_cache"):
        _get_or_create_tunnel._cache = {}

    if port in _get_or_create_tunnel._cache:
        return _get_or_create_tunnel._cache[port]

    try:
        from pyngrok import ngrok, conf

        if auth_token:
            conf.get_default().auth_token = auth_token

        tunnel = ngrok.connect(port, "http")
        public_url = tunnel.public_url
        if public_url.startswith("http://"):
            public_url = public_url.replace("http://", "https://", 1)

        _get_or_create_tunnel._cache[port] = public_url
        print(f"[Live Dashboard] ngrok tunnel: {public_url} -> localhost:{port}")
        return public_url

    except ImportError:
        print("[Live Dashboard] pyngrok not installed. Run: pip install pyngrok")
        return None
    except Exception as e:
        print(f"[Live Dashboard] Failed to start ngrok: {e}")
        return None


def _to_public_url(local_url, enable, auth_token=""):
    """将 localhost URL 转公网 URL。不启用或非 localhost 则原样返回。"""
    if not enable or not _is_local(local_url):
        return local_url

    port = _get_port(local_url)
    if port is None:
        return local_url

    public_base = _get_or_create_tunnel(port, auth_token)
    if public_base:
        return _replace_base(local_url, public_base)
    return local_url


# ---------------------------------------------------------------------------
# Langflow Component
# ---------------------------------------------------------------------------

class LiveDashboardComponent(Component):
    """
    Live Dashboard Component

    接收 Live Data 的 API URL，构造 Dashboard 页面 URL，
    输出给 Live Web View 展示，或直接输出 iframe Message。
    支持 ngrok 公网隧道，让远程浏览器可访问服务器上的页面。
    """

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

    def _get_auth_token(self) -> str:
        """获取 ngrok auth token。"""
        token = ""
        if hasattr(self, "ngrok_auth_token") and self.ngrok_auth_token:
            token = self.ngrok_auth_token.strip()
        if not token:
            token = os.environ.get("NGROK_AUTHTOKEN", "")
        return token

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

        public_url = _to_public_url(url, self.enable_ngrok, self._get_auth_token())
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

        public_url = _to_public_url(url, self.enable_ngrok, self._get_auth_token())
        height = self.height or 750
        html = f'<iframe src="{public_url}" title="Live Trading Dashboard" height="{height}" width="100%"></iframe>'
        return Message(text=html)
