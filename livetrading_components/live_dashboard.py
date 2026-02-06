"""
Live Dashboard Component for Langflow

轻量级组件：接收 Live Data 输出的 API URL，构造 Dashboard 页面 URL，
转发给 Live Web View 进行 iframe 展示。

也可直连 Chat Output，输出内嵌 iframe 的 Message。

用法（Langflow 工作流）:
  Live Data → [api_url] → Live Dashboard → [dashboard_url] → Live Web View → Chat Output
"""

import os
import sys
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


class LiveDashboardComponent(Component):
    """
    Live Dashboard Component

    接收 Live Data 的 API URL，构造 Dashboard 页面 URL，
    输出给 Live Web View 展示，或直接输出 iframe Message。
    """

    display_name = "Live Dashboard"
    description = "构造实时交易看板 URL 并转发给 Web View 展示"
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

    def _resolve_api_url(self) -> str:
        """从 HandleInput 连接或手动输入中解析 API URL。"""
        # Priority 1: connected Data from Live Data component
        if hasattr(self, "api_data") and self.api_data is not None:
            data = self.api_data
            if hasattr(data, "data") and isinstance(data.data, dict):
                # 优先使用 dashboard_url（Live Data 直接提供）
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

    def get_dashboard_url(self) -> Data:
        """输出 Dashboard URL 为 Data（供 Live Web View 连接）。"""
        url = self._resolve_api_url()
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
        url = self._resolve_api_url()
        if not url:
            return Message(
                text="**Error:** 未提供 API URL。请连接 Live Data 组件或手动输入 API 地址。"
            )

        height = self.height or 750
        html = f'<iframe src="{url}" title="Live Trading Dashboard" height="{height}" width="100%"></iframe>'
        return Message(text=html)
