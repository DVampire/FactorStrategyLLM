"""
Live Dashboard Component for Langflow

轻量级组件：接收 Live Data 输出的 API URL，构造 Dashboard 页面 URL，
转发给 Live Web View 进行 iframe 展示。

支持公网访问：当服务运行在远程服务器上时，可填入 API 服务的 ngrok 公网 URL，
iframe 会使用该 URL 让远程浏览器正常加载 Dashboard。

用法（Langflow 工作流）:
  Live Data → [api_url] → Live Dashboard → [dashboard_url] → Live Web View → Chat Output

远程访问配置:
  1. 在服务器上配置 ngrok 同时隧道 Langflow 和 API 两个端口:
     编辑 ~/.config/ngrok/ngrok.yml:
       tunnels:
         langflow:
           addr: 7860
           proto: http
         api:
           addr: 8000
           proto: http
     启动: ngrok start --all

  2. 在 Live Dashboard 组件的 "Public API URL" 中填入 API 隧道的公网 URL
     如: https://xxxx-xx-xx-xx-xx.ngrok-free.app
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
    IntInput,
    Output,
)
from langflow.schema import Data
from langflow.schema.message import Message


class LiveDashboardComponent(Component):
    """
    Live Dashboard Component

    接收 Live Data 的 API URL，构造 Dashboard 页面 URL，
    输出给 Live Web View 展示，或直接输出 iframe Message。
    支持填入公网 URL 让远程浏览器可访问。
    """

    display_name = "Live Dashboard"
    description = "构造实时交易看板 URL 并转发给 Web View 展示（支持 ngrok 公网访问）"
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
        StrInput(
            name="public_api_url",
            display_name="Public API URL (ngrok)",
            info="API 服务的公网地址（如 https://xxxx.ngrok-free.app）。填入后 iframe 将使用此地址，让远程浏览器可以访问。留空则使用 localhost。",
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
        """解析本地 API URL（localhost）。"""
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
        """如果配置了公网 URL，将 localhost URL 替换为公网地址；否则原样返回。

        Example:
            local_url:      http://localhost:8000/dashboard
            public_api_url: https://abcd1234.ngrok-free.app
            result:         https://abcd1234.ngrok-free.app/dashboard
        """
        public_base = ""
        if hasattr(self, "public_api_url") and self.public_api_url:
            public_base = self.public_api_url.strip().rstrip("/")

        if not public_base:
            return local_url

        # 替换 scheme + host + port，保留 path / query / fragment
        orig = urlparse(local_url)
        base = urlparse(public_base)
        return urlunparse(orig._replace(scheme=base.scheme, netloc=base.netloc))

    def get_dashboard_url(self) -> Data:
        """输出 Dashboard URL 为 Data（供 Live Web View 连接）。"""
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
