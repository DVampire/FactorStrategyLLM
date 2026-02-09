"""
Live Web View Component for Langflow

通用 iframe 渲染组件：将任意 URL 以内嵌浏览器方式展示在 Langflow 输出面板中。

用法（Langflow 工作流）:
  - 连接 Live Dashboard 的 "Dashboard URL" 输出 → Live Web View 的 "URL Data" 输入
  - 或手动输入 URL
  - 连接 "Web Page" 输出 → Chat Output 即可在聊天中看到内嵌页面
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


class LiveWebViewComponent(Component):
    """
    Live Web View Component

    将 URL 渲染为内嵌 iframe 展示在 Langflow 输出面板中。
    适用于展示 Dashboard、API 文档或任意网页。
    """

    display_name = "Live Web View"
    description = "将 URL 以内嵌浏览器 iframe 方式展示在输出面板中"
    icon = "globe"
    name = "LiveWebView"

    inputs = [
        HandleInput(
            name="url_data",
            display_name="URL Data",
            info="连接 Live Dashboard 或其他组件的 Data 输出（需包含 'url' key）",
            input_types=["Data"],
            required=False,
        ),
        StrInput(
            name="url",
            display_name="URL",
            info="手动输入 URL（未连接 URL Data 时使用）",
            value="",
        ),
        StrInput(
            name="title",
            display_name="Title",
            info="浏览器框架标题",
            value="Live Web View",
        ),
        IntInput(
            name="height",
            display_name="Height (px)",
            info="内嵌浏览器框架高度（像素）",
            value=650,
        ),
    ]

    outputs = [
        Output(display_name="Web Page", name="webpage", method="render_page"),
    ]

    def _resolve_url(self) -> str:
        """从 HandleInput 连接或手动输入中解析 URL。"""
        # Priority 1: connected URL Data from another component
        if hasattr(self, "url_data") and self.url_data is not None:
            data = self.url_data
            # Handle Data object
            if hasattr(data, "data") and isinstance(data.data, dict):
                return data.data.get("url", "")
            # Handle raw dict
            if isinstance(data, dict):
                return data.get("url", "")
            # Handle string
            if isinstance(data, str):
                return data
        # Priority 2: manual URL text input
        if hasattr(self, "url") and self.url:
            return self.url.strip()
        return ""

    def _resolve_title(self) -> str:
        """解析标题，优先使用连接数据中的 title。"""
        if hasattr(self, "url_data") and self.url_data is not None:
            data = self.url_data
            if hasattr(data, "data") and isinstance(data.data, dict):
                t = data.data.get("title", "")
                if t:
                    return t
        return self.title or "Live Web View"

    def render_page(self) -> Message:
        """将 URL 渲染为内嵌 iframe。"""
        url = self._resolve_url()
        if not url:
            return Message(
                text="**Error:** 未提供 URL。请连接 URL Data 输入或手动输入 URL。"
            )

        title = self._resolve_title()
        height = self.height or 650

        # Output a Message containing an iframe tag.
        # The Langflow frontend's custom IframeRenderer will pick this up
        # and render it as a beautiful embedded browser frame.
        html = f'<iframe src="{url}" title="{title}" height="{height}" width="100%"></iframe>'

        return Message(text=html)
