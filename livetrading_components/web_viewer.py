"""
Web Viewer Component for Langflow

A reusable component that renders any URL as an embedded iframe
inside Langflow's output panel. Connect any component's URL output
to this component to display a web page inline.

Usage:
  - Connect Live Dashboard's "URL" output → Web Viewer's "URL Data" input
  - Or manually enter a URL in the "URL" text field
  - Connect "Web Page" output → Chat Output to see the embedded page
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


class WebViewerComponent(Component):
    """
    Web Viewer Component

    Renders a URL as an embedded browser iframe in the Langflow output.
    Use this to display any web page, dashboard, or API documentation
    directly within a workflow output.

    Connect the "URL" output from Live Dashboard (or any Data with a "url" key)
    to the "URL Data" input, OR manually type a URL into the "URL" text field.
    """

    display_name = "Web Viewer"
    description = "Display any URL as an embedded web page in the output"
    icon = "globe"
    name = "WebViewer"

    inputs = [
        HandleInput(
            name="url_data",
            display_name="URL Data",
            info="Connect from Live Dashboard or other component that outputs Data with a 'url' key",
            input_types=["Data"],
            required=False,
        ),
        StrInput(
            name="url",
            display_name="URL",
            info="Manually enter a URL (used if URL Data is not connected)",
            value="",
        ),
        StrInput(
            name="title",
            display_name="Title",
            info="Title displayed in the browser frame header",
            value="Web Viewer",
        ),
        IntInput(
            name="height",
            display_name="Height (px)",
            info="Height of the embedded browser frame in pixels",
            value=650,
        ),
    ]

    outputs = [
        Output(display_name="Web Page", name="webpage", method="render_page"),
    ]

    def _resolve_url(self) -> str:
        """Resolve the URL from either HandleInput connection or manual StrInput."""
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
        """Resolve title, preferring connected data's title."""
        if hasattr(self, "url_data") and self.url_data is not None:
            data = self.url_data
            if hasattr(data, "data") and isinstance(data.data, dict):
                t = data.data.get("title", "")
                if t:
                    return t
        return self.title or "Web Viewer"

    def render_page(self) -> Message:
        """Render the URL as an embedded iframe in the output."""
        url = self._resolve_url()
        if not url:
            return Message(text="**Error:** No URL provided. Connect a URL Data source or enter a URL manually.")

        title = self._resolve_title()
        height = self.height or 650

        # Output a Message containing an iframe tag.
        # The Langflow frontend's custom IframeRenderer will pick this up
        # and render it as a beautiful embedded browser frame.
        html = f'<iframe src="{url}" title="{title}" height="{height}" width="100%"></iframe>'

        return Message(text=html)
