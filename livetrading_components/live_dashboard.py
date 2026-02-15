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

    def _start_dashboard(self) -> int:
        """启动 Dashboard 服务，返回端口号。"""
        api_url = self._resolve_api_url()
        if not api_url:
            return 0
        session_id = self._resolve_session_id()
        return run_dashboard_server(api_url, session_id=session_id)

    def _get_dashboard_url(self) -> str:
        """获取 Dashboard 的对外访问 URL。

        优先查询 ngrok 隧道（dashboard 端口 8001），
        如果有隧道返回公网地址，否则返回 localhost。
        """
        port = self._start_dashboard()
        if not port:
            return ""

        # 检查 dashboard 端口是否有 ngrok 隧道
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


# ===== DASHBOARD_HTML =====
# Dashboard 前端 HTML，由独立 FastAPI 应用 serve，与 binance API 完全解耦
# ===============================================================================
DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Live Trading Dashboard</title>
<script src="https://cdn.tailwindcss.com"></script>
<script src="https://unpkg.com/lightweight-charts@4.1.0/dist/lightweight-charts.standalone.production.js"></script>
<script>
tailwind.config = {
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        surface: { DEFAULT: '#0f1419', 100: '#151b23', 200: '#1c2432', 300: '#232d3f' },
        accent: { DEFAULT: '#22d3ee', dim: '#0891b2' },
        profit: '#10b981',
        loss: '#ef4444',
      }
    }
  }
}
</script>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { font-family: 'Inter', sans-serif; background: #0f1419; color: #e2e8f0; overflow-x: hidden; }
  .mono { font-family: 'JetBrains Mono', monospace; }
  .glass { background: rgba(21, 27, 35, 0.8); backdrop-filter: blur(12px); border: 1px solid rgba(255,255,255,0.06); }
  .card { background: #151b23; border: 1px solid rgba(255,255,255,0.06); border-radius: 12px; transition: border-color 0.2s; }
  .card:hover { border-color: rgba(34,211,238,0.2); }
  .glow { box-shadow: 0 0 20px rgba(34,211,238,0.08); }
  .fade-in { animation: fadeIn 0.4s ease-out; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
  @keyframes pulse-dot { 0%, 100% { opacity: 1; } 50% { opacity: 0.4; } }
  .pulse-dot { animation: pulse-dot 2s infinite; }
  .scrollbar-thin::-webkit-scrollbar { width: 4px; }
  .scrollbar-thin::-webkit-scrollbar-track { background: transparent; }
  .scrollbar-thin::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 2px; }
  #chart-container { width: 100%; height: 420px; border-radius: 12px; overflow: hidden; }
  #returns-chart, #price-trades-chart { width: 100%; }
  .trade-tooltip-row { display: flex; justify-content: space-between; gap: 12px; }
  .trade-tooltip-label { color: #64748b; font-size: 0.72rem; }
  .trade-tooltip-value { font-family: 'JetBrains Mono', monospace; color: #e2e8f0; font-weight: 500; }
  .stat-value { font-size: 1.5rem; font-weight: 700; line-height: 1.2; }
  .tab-btn { padding: 6px 16px; border-radius: 8px; font-size: 0.8rem; font-weight: 500; transition: all 0.2s; cursor: pointer; border: 1px solid transparent; }
  .tab-btn.active { background: rgba(34,211,238,0.12); color: #22d3ee; border-color: rgba(34,211,238,0.3); }
  .tab-btn:not(.active):hover { background: rgba(255,255,255,0.04); }
  table { width: 100%; border-collapse: collapse; }
  th { padding: 10px 12px; text-align: left; font-size: 0.7rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: #64748b; border-bottom: 1px solid rgba(255,255,255,0.06); }
  td { padding: 10px 12px; font-size: 0.82rem; border-bottom: 1px solid rgba(255,255,255,0.03); }
  tr:hover td { background: rgba(255,255,255,0.02); }
  .symbol-chip { display: inline-flex; align-items: center; gap: 4px; padding: 2px 8px; border-radius: 6px; font-size: 0.75rem; font-weight: 600; }
  .long-chip { background: rgba(16,185,129,0.12); color: #10b981; }
  .short-chip { background: rgba(239,68,68,0.12); color: #ef4444; }
  select { appearance: none; background: #1c2432 url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' fill='%2394a3b8' viewBox='0 0 16 16'%3E%3Cpath d='M8 11L3 6h10z'/%3E%3C/svg%3E") no-repeat right 10px center; padding: 6px 28px 6px 12px; border: 1px solid rgba(255,255,255,0.1); border-radius: 8px; color: #e2e8f0; font-size: 0.82rem; cursor: pointer; }
  select:focus { outline: none; border-color: rgba(34,211,238,0.4); }
</style>
</head>
<body class="dark">

<!-- Header -->
<header class="glass sticky top-0 z-50 border-b border-white/5">
  <div class="max-w-[1800px] mx-auto px-6 h-14 flex items-center justify-between">
    <div class="flex items-center gap-3">
      <div class="w-8 h-8 rounded-lg bg-gradient-to-br from-cyan-400 to-blue-600 flex items-center justify-center">
        <svg width="16" height="16" fill="none" stroke="white" stroke-width="2.5" viewBox="0 0 24 24"><path d="M3 17l6-6 4 4 8-8"/><path d="M17 7h4v4"/></svg>
      </div>
      <span class="text-base font-semibold tracking-tight">Live Trading</span>
      <span class="text-xs text-slate-500 font-medium ml-1">Dashboard</span>
      <span class="text-[0.6rem] text-slate-600 font-mono ml-2 px-1.5 py-0.5 rounded bg-white/[0.03] border border-white/[0.04]">v1.0.0</span>
    </div>
    <div class="flex items-center gap-4">
      <div class="flex items-center gap-2">
        <label class="text-xs text-slate-400">Symbol</label>
        <select id="symbolSelect" onchange="switchSymbol(this.value)"></select>
      </div>
      <div class="flex items-center gap-2">
        <label class="text-xs text-slate-400">Window</label>
        <select id="windowSelect" onchange="switchWindow(this.value)">
          <option value="60">1H</option>
          <option value="240" selected>4H</option>
          <option value="720">12H</option>
          <option value="1440">1D</option>
          <option value="4320">3D</option>
          <option value="10080">7D</option>
        </select>
      </div>
      <div id="statusDot" class="flex items-center gap-1.5 text-xs text-slate-400">
        <span class="w-2 h-2 rounded-full bg-emerald-500 pulse-dot"></span>
        <span id="statusText">Connected</span>
      </div>
      <span id="clock" class="mono text-xs text-slate-500"></span>
    </div>
  </div>
</header>

<!-- Main -->
<main class="max-w-[1800px] mx-auto px-6 py-5 space-y-5">

  <!-- Row 1: Stats Cards -->
  <div id="statsRow" class="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-3 fade-in">
    <div class="card p-4"><div class="text-xs text-slate-400 mb-1">Total Balance</div><div id="totalBalance" class="stat-value mono text-white">--</div><div class="text-xs text-slate-500 mt-1">USDT</div></div>
    <div class="card p-4"><div class="text-xs text-slate-400 mb-1">Available</div><div id="availBalance" class="stat-value mono text-cyan-400">--</div><div class="text-xs text-slate-500 mt-1">USDT</div></div>
    <div class="card p-4"><div class="text-xs text-slate-400 mb-1">Unrealized PnL</div><div id="unrealizedPnl" class="stat-value mono">--</div><div class="text-xs text-slate-500 mt-1">USDT</div></div>
    <div class="card p-4"><div class="text-xs text-slate-400 mb-1">Margin Used</div><div id="marginUsed" class="stat-value mono text-amber-400">--</div><div class="text-xs text-slate-500 mt-1">USDT</div></div>
    <div class="card p-4"><div class="text-xs text-slate-400 mb-1">Open Positions</div><div id="posCount" class="stat-value mono text-white">--</div><div class="text-xs text-slate-500 mt-1">Active</div></div>
    <div class="card p-4"><div class="text-xs text-slate-400 mb-1">Open Orders</div><div id="orderCount" class="stat-value mono text-white">--</div><div class="text-xs text-slate-500 mt-1">Pending</div></div>
  </div>

  <!-- Row 2: Chart + Account Detail -->
  <div class="grid grid-cols-1 lg:grid-cols-3 gap-5">
    <!-- Chart -->
    <div class="lg:col-span-2 card p-4 fade-in">
      <div class="flex items-center justify-between mb-3">
        <div class="flex items-center gap-3">
          <span id="chartSymbol" class="text-sm font-semibold">BTCUSDT</span>
          <span class="text-xs text-slate-500">1m Interval</span>
        </div>
        <div id="chartPrice" class="flex items-center gap-2">
          <span id="lastPrice" class="mono text-lg font-bold text-white">--</span>
          <span id="priceChange" class="mono text-xs px-2 py-0.5 rounded-md"></span>
        </div>
      </div>
      <div id="chart-container"></div>
    </div>

    <!-- Account Balance Breakdown -->
    <div class="card p-4 fade-in">
      <div class="text-sm font-semibold mb-4 flex items-center gap-2">
        <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" class="text-cyan-400"><path d="M21 12V7H5a2 2 0 010-4h14v4"/><path d="M3 5v14a2 2 0 002 2h16v-5"/><path d="M18 12a2 2 0 100 4 2 2 0 000-4z"/></svg>
        Asset Balances
      </div>
      <div id="balanceList" class="space-y-2 max-h-[380px] overflow-y-auto scrollbar-thin">
        <div class="text-xs text-slate-500 text-center py-8">Loading...</div>
      </div>
    </div>
  </div>

  <!-- Row 2.5: Performance Charts (Returns + Price with Trade Markers) -->
  <div class="grid grid-cols-1 lg:grid-cols-2 gap-5 fade-in">
    <!-- Cumulative Returns Chart -->
    <div class="card p-4">
      <div class="flex items-center justify-between mb-3">
        <div class="flex items-center gap-2">
          <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" class="text-emerald-400"><path d="M16 3h5v5"/><path d="M8 3H3v5"/><path d="M12 22V8"/><path d="M21 3l-9 9"/><path d="M3 3l9 9"/></svg>
          <span class="text-sm font-semibold">Cumulative Returns</span>
        </div>
        <div id="returnsLatest" class="flex items-center gap-2">
          <span class="mono text-sm font-bold text-slate-400">--</span>
        </div>
      </div>
      <div id="returns-chart" style="height: 320px; border-radius: 8px; overflow: hidden;"></div>
    </div>

    <!-- Price + Trade Markers Chart -->
    <div class="card p-4" style="position: relative;">
      <div class="flex items-center justify-between mb-3">
        <div class="flex items-center gap-2">
          <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" class="text-cyan-400"><path d="M3 17l6-6 4 4 8-8"/><path d="M17 7h4v4"/></svg>
          <span class="text-sm font-semibold">Price &amp; Trade Signals</span>
        </div>
        <div id="priceTradesLatest" class="flex items-center gap-2">
          <span class="mono text-sm font-bold text-slate-400">--</span>
        </div>
      </div>
      <div id="price-trades-chart" style="height: 320px; border-radius: 8px; overflow: hidden;"></div>
      <!-- Trade info tooltip -->
      <div id="tradeTooltip" style="display:none; position:absolute; z-index:30; pointer-events:none; min-width:200px; padding:12px 16px; border-radius:12px; background:rgba(15,20,25,0.92); backdrop-filter:blur(16px); border:1px solid rgba(255,255,255,0.08); box-shadow:0 8px 32px rgba(0,0,0,0.5); font-size:0.78rem; line-height:1.7; transition:opacity 0.15s ease;"></div>
    </div>
  </div>

  <!-- Row 3: Positions & Orders -->
  <div class="grid grid-cols-1 lg:grid-cols-2 gap-5">
    <!-- Positions (Binance-style) -->
    <div class="card fade-in">
      <div class="p-4 pb-2 flex items-center justify-between">
        <div class="text-sm font-semibold flex items-center gap-2">
          <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" class="text-emerald-400"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>
          Positions
          <span id="posCountBadge" class="text-xs bg-white/5 px-2 py-0.5 rounded-full text-slate-400">0</span>
        </div>
      </div>
      <div class="overflow-x-auto">
        <table>
          <thead>
            <tr><th>Symbol</th><th>Size &#x21C5;</th><th>Entry Price</th><th>Break Even Price</th><th>Mark Price</th><th>Liq.Price</th><th>Margin Ratio</th><th>Margin</th><th>PNL(ROI %)</th></tr>
          </thead>
          <tbody id="positionsBody">
            <tr><td colspan="9" class="text-center text-xs text-slate-500 py-8">Loading...</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- Open Orders -->
    <div class="card fade-in">
      <div class="p-4 pb-2 flex items-center justify-between">
        <div class="text-sm font-semibold flex items-center gap-2">
          <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" class="text-amber-400"><path d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2"/><path d="M9 5a2 2 0 012-2h2a2 2 0 012 2v0a2 2 0 01-2 2h-2a2 2 0 01-2-2z"/><path d="M9 12h6"/><path d="M9 16h6"/></svg>
          Open Orders
          <span id="orderCountBadge" class="text-xs bg-white/5 px-2 py-0.5 rounded-full text-slate-400">0</span>
        </div>
        <div class="flex gap-1">
          <button class="tab-btn active" onclick="switchOrderTab('regular',this)">Regular</button>
          <button class="tab-btn" onclick="switchOrderTab('algo',this)">Algo/TP-SL</button>
        </div>
      </div>
      <div class="overflow-x-auto">
        <table id="ordersTable">
          <thead>
            <tr><th>Symbol</th><th>Side</th><th>Type</th><th>Price</th><th>Quantity</th><th>Filled</th><th>Time</th></tr>
          </thead>
          <tbody id="ordersBody">
            <tr><td colspan="7" class="text-center text-xs text-slate-500 py-8">Loading...</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- Row 4: Trade Stats -->
  <div id="tradeStatsRow" class="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-7 gap-3 fade-in">
    <div class="card p-4"><div class="text-xs text-slate-400 mb-1">Total Trades</div><div id="statTotalTrades" class="stat-value mono text-white" style="font-size:1.2rem">--</div></div>
    <div class="card p-4"><div class="text-xs text-slate-400 mb-1">Win Rate</div><div id="statWinRate" class="stat-value mono text-cyan-400" style="font-size:1.2rem">--</div></div>
    <div class="card p-4"><div class="text-xs text-slate-400 mb-1">Total PnL</div><div id="statTotalPnl" class="stat-value mono" style="font-size:1.2rem">--</div></div>
    <div class="card p-4"><div class="text-xs text-slate-400 mb-1">Net PnL</div><div id="statNetPnl" class="stat-value mono" style="font-size:1.2rem">--</div></div>
    <div class="card p-4"><div class="text-xs text-slate-400 mb-1">Max Win</div><div id="statMaxWin" class="stat-value mono text-emerald-400" style="font-size:1.2rem">--</div></div>
    <div class="card p-4"><div class="text-xs text-slate-400 mb-1">Max Loss</div><div id="statMaxLoss" class="stat-value mono text-red-400" style="font-size:1.2rem">--</div></div>
    <div class="card p-4"><div class="text-xs text-slate-400 mb-1">Total Fee</div><div id="statTotalFee" class="stat-value mono text-amber-400" style="font-size:1.2rem">--</div></div>
  </div>

  <!-- Row 5: Trade History -->
  <div class="card fade-in">
    <div class="p-4 pb-2 flex items-center justify-between">
      <div class="text-sm font-semibold flex items-center gap-2">
        <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" class="text-purple-400"><path d="M12 8v4l3 3"/><circle cx="12" cy="12" r="10"/></svg>
        Trade History
        <span id="tradeCountBadge" class="text-xs bg-white/5 px-2 py-0.5 rounded-full text-slate-400">0</span>
      </div>
    </div>
    <div class="overflow-x-auto scrollbar-thin" style="max-height:400px; overflow-y:auto;">
      <table>
        <thead>
          <tr><th>Time</th><th>Symbol</th><th>Signal</th><th>Side</th><th>Price</th><th>Qty</th><th>Leverage</th><th>TP</th><th>SL</th><th>PnL</th><th>PnL%</th><th>Fee</th><th>Strategy</th><th>Status</th></tr>
        </thead>
        <tbody id="tradeHistoryBody">
          <tr><td colspan="14" class="text-center text-xs text-slate-500 py-8">Loading...</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <!-- Row 6: Agent Strategy Panel (auto-hidden when not agent_futures) -->
  <div id="agentPanel" class="card fade-in" style="display:none;">
    <div class="p-4">
      <div class="text-sm font-semibold flex items-center gap-2 mb-3">
        <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" class="text-violet-400"><path d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z"/></svg>
        Agent 策略调度
        <span id="agentSubStrategy" class="text-xs bg-violet-500/15 text-violet-400 px-2 py-0.5 rounded-full mono">--</span>
      </div>
      <div class="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3 mb-3">
        <div class="bg-surface-200/50 rounded-lg p-3"><div class="text-[0.65rem] text-slate-400 mb-1">当前子策略</div><div id="agentActive" class="mono text-sm font-semibold text-white">--</div></div>
        <div class="bg-surface-200/50 rounded-lg p-3"><div class="text-[0.65rem] text-slate-400 mb-1">剩余 Bar</div><div id="agentHoldBars" class="mono text-sm font-semibold text-cyan-400">--</div></div>
        <div class="bg-surface-200/50 rounded-lg p-3"><div class="text-[0.65rem] text-slate-400 mb-1">周期 PnL</div><div id="agentPeriodPnl" class="mono text-sm font-semibold">--</div></div>
        <div class="bg-surface-200/50 rounded-lg p-3"><div class="text-[0.65rem] text-slate-400 mb-1">周期交易</div><div id="agentPeriodTrades" class="mono text-sm font-semibold text-white">--</div></div>
        <div class="bg-surface-200/50 rounded-lg p-3"><div class="text-[0.65rem] text-slate-400 mb-1">待切换</div><div id="agentPending" class="mono text-sm font-semibold">--</div></div>
        <div class="bg-surface-200/50 rounded-lg p-3"><div class="text-[0.65rem] text-slate-400 mb-1">策略</div><div id="agentStrategyLabel" class="mono text-sm font-semibold text-violet-400">agent_futures</div></div>
      </div>
      <div id="agentReasoning" class="text-xs text-slate-300 bg-surface-200/50 rounded-lg p-3" style="display:none;">
        <span class="text-violet-400 font-semibold mr-1">LLM 选择理由:</span><span id="agentReasoningText"></span>
      </div>
    </div>
  </div>

  <!-- Row 7: Strategy Decisions (Live) -->
  <div class="card fade-in">
    <div class="p-4 pb-2 flex items-center justify-between">
      <div class="text-sm font-semibold flex items-center gap-2">
        <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" class="text-cyan-400"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>
        Strategy Decisions (Live)
        <span id="decisionCountBadge" class="text-xs bg-white/5 px-2 py-0.5 rounded-full text-slate-400">0</span>
        <span id="decisionRunning" class="text-xs text-slate-500 ml-2"></span>
      </div>
    </div>
    <div class="overflow-x-auto scrollbar-thin" style="max-height:350px; overflow-y:auto;">
      <table>
        <thead>
          <tr><th>Time</th><th>Sub-Strategy</th><th>Signal</th><th>Price</th><th>Position</th><th>Equity</th><th>ATR</th><th>Lev</th><th>Score</th><th>Hold</th><th>CD</th><th>Losses</th><th>Status</th><th>Note</th></tr>
        </thead>
        <tbody id="decisionsBody">
          <tr><td colspan="14" class="text-center text-xs text-slate-500 py-8">Loading...</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <!-- Row 7: Collector Status -->
  <div class="card p-4 fade-in">
    <div class="flex items-center justify-between">
      <div class="text-sm font-semibold flex items-center gap-2">
        <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" class="text-blue-400"><circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/></svg>
        Data Collector Status
      </div>
      <div id="collectorStatus" class="flex items-center gap-3 text-xs text-slate-400"></div>
    </div>
    <div id="collectorTimestamps" class="mt-3 grid grid-cols-2 md:grid-cols-4 gap-2"></div>
  </div>

</main>

<!-- Footer -->
<footer class="border-t border-white/5 mt-8">
  <div class="max-w-[1800px] mx-auto px-6 py-4 flex items-center justify-between text-xs text-slate-500">
    <span>FactorStrategyLLM &middot; Live Trading Dashboard</span>
    <span>Auto-refresh: <span id="refreshInterval" class="mono text-slate-400">5s</span></span>
  </div>
</footer>

<script>
// Config (injected by dashboard server)
const API_BASE = "__API_BASE__";
const SESSION_ID = "__SESSION_ID__";
const SESSION_HEADERS = SESSION_ID ? { "X-Session-Id": SESSION_ID } : {};
let currentSymbol = 'BTCUSDT';
let currentWindow = 240;
let chart = null;
let candleSeries = null;
let volumeSeries = null;
let currentOrderTab = 'regular';
let refreshTimer = null;
const REFRESH_MS = 5000;
let returnsChart = null;
let returnsSeries = null;
let priceTradesChart = null;
let priceTradesSeries = null;
let tradeMarkersData = [];

// Init
document.addEventListener('DOMContentLoaded', async () => {
  updateClock();
  setInterval(updateClock, 1000);
  await loadSymbols();
  initChart();
  initReturnsChart();
  initPriceTradesChart();
  await refreshAll();
  refreshTimer = setInterval(refreshAll, REFRESH_MS);
});

function updateClock() {
  document.getElementById('clock').textContent = new Date().toLocaleTimeString('en-US', { hour12: false });
}

// Symbols
async function loadSymbols() {
  try {
    const res = await fetch(`${API_BASE}/api/symbols`);
    const data = await res.json();
    const sel = document.getElementById('symbolSelect');
    sel.innerHTML = '';
    (data.symbols || []).forEach(s => {
      const opt = document.createElement('option');
      opt.value = s; opt.textContent = s;
      if (s === currentSymbol) opt.selected = true;
      sel.appendChild(opt);
    });
    if (data.symbols && data.symbols.length > 0 && !data.symbols.includes(currentSymbol)) {
      currentSymbol = data.symbols[0];
      sel.value = currentSymbol;
    }
  } catch(e) { console.error('loadSymbols', e); }
}

function switchSymbol(s) { currentSymbol = s; document.getElementById('chartSymbol').textContent = s; refreshAll(); }
function switchWindow(w) { currentWindow = parseInt(w); refreshAll(); }

// Chart
function initChart() {
  const container = document.getElementById('chart-container');
  chart = LightweightCharts.createChart(container, {
    layout: { background: { color: '#151b23' }, textColor: '#64748b', fontSize: 11, fontFamily: "'Inter', sans-serif" },
    grid: { vertLines: { color: 'rgba(255,255,255,0.03)' }, horzLines: { color: 'rgba(255,255,255,0.03)' } },
    crosshair: { mode: LightweightCharts.CrosshairMode.Normal, vertLine: { color: 'rgba(34,211,238,0.3)', labelBackgroundColor: '#1c2432' }, horzLine: { color: 'rgba(34,211,238,0.3)', labelBackgroundColor: '#1c2432' } },
    rightPriceScale: { borderColor: 'rgba(255,255,255,0.06)', scaleMargins: { top: 0.1, bottom: 0.25 } },
    timeScale: { borderColor: 'rgba(255,255,255,0.06)', timeVisible: true, secondsVisible: false },
    handleScroll: { vertTouchDrag: false },
  });

  candleSeries = chart.addCandlestickSeries({
    upColor: '#10b981', downColor: '#ef4444', borderUpColor: '#10b981', borderDownColor: '#ef4444',
    wickUpColor: '#10b981', wickDownColor: '#ef4444',
  });

  volumeSeries = chart.addHistogramSeries({
    priceFormat: { type: 'volume' },
    priceScaleId: 'volume',
  });
  chart.priceScale('volume').applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });

  new ResizeObserver(entries => {
    const { width, height } = entries[0].contentRect;
    chart.applyOptions({ width, height });
  }).observe(container);
}

async function refreshChart() {
  try {
    const res = await fetch(`${API_BASE}/api/ohlcv/${currentSymbol}?window=${currentWindow}`);
    const data = await res.json();
    if (!data.data || data.data.length === 0) return;

    const candles = data.data.map(d => ({
      time: Math.floor(new Date(d.timestamp + 'Z').getTime() / 1000),
      open: d.open, high: d.high, low: d.low, close: d.close,
    }));
    const volumes = data.data.map(d => ({
      time: Math.floor(new Date(d.timestamp + 'Z').getTime() / 1000),
      value: d.volume,
      color: d.close >= d.open ? 'rgba(16,185,129,0.25)' : 'rgba(239,68,68,0.25)',
    }));

    candleSeries.setData(candles);
    volumeSeries.setData(volumes);

    const last = data.data[data.data.length - 1];
    const first = data.data[0];
    const change = ((last.close - first.open) / first.open * 100);
    document.getElementById('lastPrice').textContent = formatNum(last.close);
    const changeEl = document.getElementById('priceChange');
    changeEl.textContent = (change >= 0 ? '+' : '') + change.toFixed(2) + '%';
    changeEl.className = `mono text-xs px-2 py-0.5 rounded-md ${change >= 0 ? 'bg-emerald-500/15 text-emerald-400' : 'bg-red-500/15 text-red-400'}`;
  } catch(e) { console.error('refreshChart', e); }
}

// Account
async function refreshAccount() {
  try {
    const [accRes, balRes] = await Promise.all([
      fetch(`${API_BASE}/api/account`, {headers: SESSION_HEADERS}).then(r => r.ok ? r.json() : null).catch(() => null),
      fetch(`${API_BASE}/api/account/balance`, {headers: SESSION_HEADERS}).then(r => r.ok ? r.json() : null).catch(() => null),
    ]);

    if (accRes) {
      const totalBal = parseFloat(accRes.totalWalletBalance || 0);
      const availBal = parseFloat(accRes.availableBalance || 0);
      const unrealPnl = parseFloat(accRes.totalUnrealizedProfit || 0);
      const marginBal = parseFloat(accRes.totalInitialMargin || 0);

      document.getElementById('totalBalance').textContent = formatNum(totalBal);
      document.getElementById('availBalance').textContent = formatNum(availBal);

      const pnlEl = document.getElementById('unrealizedPnl');
      pnlEl.textContent = (unrealPnl >= 0 ? '+' : '') + formatNum(unrealPnl);
      pnlEl.className = `stat-value mono ${unrealPnl >= 0 ? 'text-emerald-400' : 'text-red-400'}`;

      document.getElementById('marginUsed').textContent = formatNum(marginBal);
    }

    if (balRes && Array.isArray(balRes)) {
      const nonZero = balRes.filter(b => parseFloat(b.balance || 0) > 0.001);
      const list = document.getElementById('balanceList');
      if (nonZero.length === 0) {
        list.innerHTML = '<div class="text-xs text-slate-500 text-center py-4">No balances</div>';
      } else {
        list.innerHTML = nonZero.map(b => {
          const bal = parseFloat(b.balance || 0);
          const avail = parseFloat(b.availableBalance || 0);
          const pct = bal > 0 ? (avail / bal * 100) : 0;
          return `
            <div class="bg-surface-200/50 rounded-lg p-3">
              <div class="flex items-center justify-between mb-1">
                <span class="text-xs font-semibold">${b.asset}</span>
                <span class="mono text-xs text-white font-medium">${formatNum(bal)}</span>
              </div>
              <div class="w-full h-1.5 bg-surface-300 rounded-full overflow-hidden">
                <div class="h-full bg-gradient-to-r from-cyan-500 to-blue-500 rounded-full" style="width:${Math.min(pct,100)}%"></div>
              </div>
              <div class="flex justify-between mt-1">
                <span class="text-[0.65rem] text-slate-500">Available: ${formatNum(avail)}</span>
                <span class="text-[0.65rem] text-slate-500">${pct.toFixed(1)}%</span>
              </div>
            </div>`;
        }).join('');
      }
    }
  } catch(e) { console.error('refreshAccount', e); }
}

// Positions (Binance-style)
async function refreshPositions() {
  try {
    const res = await fetch(`${API_BASE}/api/account/positions`, {headers: SESSION_HEADERS});
    if (!res.ok) { setStatusError(); return; }
    const positions = await res.json();
    const body = document.getElementById('positionsBody');
    document.getElementById('posCount').textContent = positions.length;
    document.getElementById('posCountBadge').textContent = positions.length;

    if (positions.length === 0) {
      body.innerHTML = '<tr><td colspan="9" class="text-center text-xs text-slate-500 py-6">No active positions</td></tr>';
      return;
    }

    body.innerHTML = positions.map(p => {
      const amt = parseFloat(p.positionAmt || 0);
      const isLong = amt > 0;
      const entry = parseFloat(p.entryPrice || p.entry_price || 0);
      const mark = parseFloat(p.markPrice || p.mark_price || 0);
      const pnl = parseFloat(p.unRealizedProfit || p.unrealizedProfit || p.unrealized_profit || 0);
      const lev = parseInt(p.leverage || 1);
      const liq = parseFloat(p.liquidationPrice || p.liquidation_price || 0);
      const marginType = (p.marginType || p.margin_type || 'cross').toLowerCase();
      const notional = Math.abs(parseFloat(p.notional || 0));
      // Break Even Price: Binance may return it; otherwise approximate
      const breakEven = parseFloat(p.breakEvenPrice || p.break_even_price || 0) || entry;
      // Margin = initialMargin or notional/leverage
      const initialMargin = parseFloat(p.initialMargin || p.positionInitialMargin || 0) || (lev > 0 ? notional / lev : 0);
      // Maintenance margin
      const maintMargin = parseFloat(p.maintMargin || p.maintenanceMargin || 0);
      // Margin Ratio = maintMargin / marginBalance (account level; approximate with maintMargin / initialMargin)
      const marginRatio = initialMargin > 0 ? (maintMargin / initialMargin * 100) : 0;
      // ROI% = pnl / initialMargin * 100
      const roi = initialMargin > 0 ? (pnl / initialMargin * 100) : 0;
      const sideColor = isLong ? 'text-emerald-400' : 'text-red-400';
      const sideLabel = isLong ? 'Long' : 'Short';

      return `<tr>
        <td>
          <div class="font-semibold text-white text-xs">${p.symbol}</div>
          <div class="text-[0.65rem] text-slate-500">${marginType} ${lev}x</div>
        </td>
        <td class="mono text-xs">
          <span class="${sideColor} font-medium">${Math.abs(amt)}</span>
          <span class="text-[0.6rem] ${sideColor} ml-1">${sideLabel}</span>
        </td>
        <td class="mono text-xs">${formatNum(entry)}</td>
        <td class="mono text-xs text-slate-300">${formatNum(breakEven)}</td>
        <td class="mono text-xs text-white font-medium">${formatNum(mark)}</td>
        <td class="mono text-xs text-slate-400">${liq > 0 ? formatNum(liq) : '--'}</td>
        <td class="mono text-xs ${marginRatio > 80 ? 'text-red-400' : marginRatio > 50 ? 'text-amber-400' : 'text-slate-400'}">${marginRatio > 0 ? marginRatio.toFixed(2) + '%' : '--'}</td>
        <td class="mono text-xs">${formatNum(initialMargin)}<span class="text-slate-500 text-[0.6rem] ml-0.5">USDT</span></td>
        <td class="mono text-xs font-medium">
          <span class="${pnl >= 0 ? 'text-emerald-400' : 'text-red-400'}">${pnl >= 0 ? '+' : ''}${formatNum(pnl)}</span>
          <span class="text-[0.6rem] ${roi >= 0 ? 'text-emerald-400' : 'text-red-400'} ml-1">(${roi >= 0 ? '+' : ''}${roi.toFixed(2)}%)</span>
        </td>
      </tr>`;
    }).join('');
  } catch(e) { console.error('refreshPositions', e); setStatusError(); }
}

// Orders
let orderTabBtns = null;
function switchOrderTab(tab, btn) {
  currentOrderTab = tab;
  if (!orderTabBtns) orderTabBtns = document.querySelectorAll('.tab-btn');
  orderTabBtns.forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  refreshOrders();
}

async function refreshOrders() {
  try {
    const endpoint = currentOrderTab === 'algo' ? '/api/orders/algo/open' : '/api/orders/open';
    const res = await fetch(`${API_BASE}${endpoint}`, {headers: SESSION_HEADERS});
    if (!res.ok) return;
    let orders = await res.json();
    if (!Array.isArray(orders)) orders = orders.orders || [];

    const body = document.getElementById('ordersBody');
    const totalOrders = orders.length;
    document.getElementById('orderCount').textContent = totalOrders;
    document.getElementById('orderCountBadge').textContent = totalOrders;

    if (orders.length === 0) {
      body.innerHTML = '<tr><td colspan="7" class="text-center text-xs text-slate-500 py-6">No open orders</td></tr>';
      return;
    }

    if (currentOrderTab === 'algo') {
      body.innerHTML = orders.map(o => {
        const side = o.side || '';
        return `<tr>
          <td class="font-semibold text-white">${o.symbol || '--'}</td>
          <td><span class="symbol-chip ${side === 'BUY' ? 'long-chip' : 'short-chip'}">${side}</span></td>
          <td class="mono text-xs">${o.orderType || o.type || '--'}</td>
          <td class="mono">${formatNum(parseFloat(o.triggerPrice || o.stopPrice || 0))}</td>
          <td class="mono">${o.origQty || o.quantity || 'Close All'}</td>
          <td class="mono text-slate-400">--</td>
          <td class="mono text-xs text-slate-400">${o.bookTime ? new Date(parseInt(o.bookTime)).toLocaleString() : '--'}</td>
        </tr>`;
      }).join('');
    } else {
      body.innerHTML = orders.map(o => {
        const side = o.side || '';
        return `<tr>
          <td class="font-semibold text-white">${o.symbol || '--'}</td>
          <td><span class="symbol-chip ${side === 'BUY' ? 'long-chip' : 'short-chip'}">${side}</span></td>
          <td class="mono text-xs">${o.type || '--'}</td>
          <td class="mono">${formatNum(parseFloat(o.price || 0))}</td>
          <td class="mono">${o.origQty || '--'}</td>
          <td class="mono text-slate-400">${o.executedQty || '0'}</td>
          <td class="mono text-xs text-slate-400">${o.time ? new Date(o.time).toLocaleString() : '--'}</td>
        </tr>`;
      }).join('');
    }
  } catch(e) { console.error('refreshOrders', e); }
}

// Collector Status
async function refreshCollector() {
  try {
    const res = await fetch(`${API_BASE}/api/collector/status`);
    if (!res.ok) return;
    const data = await res.json();

    const statusEl = document.getElementById('collectorStatus');
    statusEl.innerHTML = `
      <span class="flex items-center gap-1"><span class="w-1.5 h-1.5 rounded-full ${data.running ? 'bg-emerald-500' : 'bg-red-500'}"></span>${data.running ? 'Running' : 'Stopped'}</span>
      <span>Poll: ${data.poll_interval_seconds}s</span>
      <span>Symbols: ${(data.symbols || []).join(', ')}</span>
    `;

    const tsEl = document.getElementById('collectorTimestamps');
    const timestamps = data.latest_timestamps || {};
    tsEl.innerHTML = Object.entries(timestamps).map(([sym, ts]) => `
      <div class="bg-surface-200/50 rounded-lg px-3 py-2 flex items-center justify-between">
        <span class="text-xs font-semibold">${sym}</span>
        <span class="mono text-[0.7rem] text-slate-400">${ts || 'N/A'}</span>
      </div>
    `).join('');
  } catch(e) { console.error('refreshCollector', e); }
}

// Trade Stats
async function refreshTradeStats() {
  try {
    const res = await fetch(`${API_BASE}/api/trades/stats?symbol=${currentSymbol}`, {headers: SESSION_HEADERS});
    if (!res.ok) return;
    const s = await res.json();

    document.getElementById('statTotalTrades').textContent = s.total_trades || 0;

    const wr = s.win_rate || 0;
    const wrEl = document.getElementById('statWinRate');
    wrEl.textContent = wr.toFixed(1) + '%';
    wrEl.className = `stat-value mono ${wr >= 50 ? 'text-emerald-400' : 'text-red-400'}`;
    wrEl.style.fontSize = '1.2rem';

    const tpnl = s.total_pnl || 0;
    const tpEl = document.getElementById('statTotalPnl');
    tpEl.textContent = (tpnl >= 0 ? '+' : '') + formatNum(tpnl);
    tpEl.className = `stat-value mono ${tpnl >= 0 ? 'text-emerald-400' : 'text-red-400'}`;
    tpEl.style.fontSize = '1.2rem';

    const npnl = s.net_pnl || 0;
    const npEl = document.getElementById('statNetPnl');
    npEl.textContent = (npnl >= 0 ? '+' : '') + formatNum(npnl);
    npEl.className = `stat-value mono ${npnl >= 0 ? 'text-emerald-400' : 'text-red-400'}`;
    npEl.style.fontSize = '1.2rem';

    document.getElementById('statMaxWin').textContent = '+' + formatNum(s.max_win || 0);
    document.getElementById('statMaxLoss').textContent = formatNum(s.max_loss || 0);
    document.getElementById('statTotalFee').textContent = formatNum(s.total_fee || 0);
  } catch(e) { console.error('refreshTradeStats', e); }
}

// Trade History
async function refreshTradeHistory() {
  try {
    const res = await fetch(`${API_BASE}/api/trades?symbol=${currentSymbol}&limit=50`, {headers: SESSION_HEADERS});
    if (!res.ok) return;
    const trades = await res.json();
    const body = document.getElementById('tradeHistoryBody');
    document.getElementById('tradeCountBadge').textContent = trades.length;

    if (!trades || trades.length === 0) {
      body.innerHTML = '<tr><td colspan="14" class="text-center text-xs text-slate-500 py-6">No trade records</td></tr>';
      return;
    }

    body.innerHTML = trades.map(t => {
      const pnl = t.realized_pnl;
      const pnlPct = t.pnl_pct;
      const sig = t.signal || '';
      const sigClass = sig === 'BUY' ? 'long-chip' : sig === 'SELL' ? 'short-chip' : sig === 'CLOSE' ? 'bg-amber-500/15 text-amber-400' : 'bg-white/5 text-slate-400';
      const sideClass = t.side === 'BUY' ? 'long-chip' : 'short-chip';
      const isTrailing = t.mode === 'trailing_stop';
      // 价格显示：优先 price，兜底 entry_price
      const displayPrice = (t.price && t.price > 0) ? t.price : (t.entry_price || 0);
      // TP 显示：trailing_stop 模式显示 Trail 标记
      const tpDisplay = t.take_profit ? formatNum(t.take_profit)
        : (isTrailing ? '<span style="font-size:0.6rem;padding:1px 4px;border-radius:3px;background:rgba(34,211,238,0.1);color:#22d3ee;">Trail</span>' : '--');
      return `<tr>
        <td class="mono text-xs text-slate-400">${(t.timestamp || '').slice(5)}</td>
        <td class="font-semibold text-white text-xs">${t.symbol || '--'}</td>
        <td><span class="symbol-chip ${sigClass}" style="font-size:0.7rem">${sig || '--'}</span></td>
        <td><span class="symbol-chip ${sideClass}" style="font-size:0.7rem">${t.side || '--'}</span></td>
        <td class="mono text-xs">${formatNum(displayPrice)}</td>
        <td class="mono text-xs">${t.quantity || '--'}</td>
        <td class="mono text-xs">${t.leverage || 1}x</td>
        <td class="mono text-xs text-emerald-400/70">${tpDisplay}</td>
        <td class="mono text-xs text-red-400/70">${t.stop_loss ? formatNum(t.stop_loss) : '--'}</td>
        <td class="mono text-xs font-medium ${pnl != null ? (pnl >= 0 ? 'text-emerald-400' : 'text-red-400') : 'text-slate-500'}">${pnl != null ? ((pnl >= 0 ? '+' : '') + formatNum(pnl)) : '--'}</td>
        <td class="mono text-xs ${pnlPct != null ? (pnlPct >= 0 ? 'text-emerald-400' : 'text-red-400') : 'text-slate-500'}">${pnlPct != null ? ((pnlPct >= 0 ? '+' : '') + pnlPct.toFixed(2) + '%') : '--'}</td>
        <td class="mono text-xs text-amber-400/70">${t.fee ? formatNum(t.fee) : '--'}</td>
        <td class="text-xs text-slate-400">${t.strategy_name || '--'}</td>
        <td class="text-xs"><span class="px-1.5 py-0.5 rounded text-[0.65rem] ${t.status === 'FILLED' || t.status === 'NEW' ? 'bg-emerald-500/15 text-emerald-400' : 'bg-white/5 text-slate-400'}">${t.status || '--'}</span></td>
      </tr>`;
    }).join('');
  } catch(e) { console.error('refreshTradeHistory', e); }
}

// Strategy Decisions + Agent Panel
async function refreshDecisions() {
  try {
    const res = await fetch(`${API_BASE}/api/decisions?symbol=${currentSymbol}&limit=30`, {headers: SESSION_HEADERS});
    if (!res.ok) return;
    const decisions = await res.json();
    const body = document.getElementById('decisionsBody');
    document.getElementById('decisionCountBadge').textContent = decisions.length;

    // ── Agent Panel: populate from latest decision with agent data ──
    const agentPanel = document.getElementById('agentPanel');
    const latestAgent = decisions.find(d => d.agent_active_strategy);
    if (latestAgent) {
      agentPanel.style.display = '';
      const sub = latestAgent.agent_active_strategy || '--';
      document.getElementById('agentSubStrategy').textContent = sub;
      document.getElementById('agentActive').textContent = sub;
      document.getElementById('agentHoldBars').textContent = latestAgent.agent_hold_bars_remaining ?? '--';
      const pnl = latestAgent.agent_period_pnl_pct || 0;
      const pnlEl = document.getElementById('agentPeriodPnl');
      pnlEl.textContent = (pnl >= 0 ? '+' : '') + pnl.toFixed(2) + '%';
      pnlEl.className = 'mono text-sm font-semibold ' + (pnl >= 0 ? 'text-emerald-400' : 'text-red-400');
      document.getElementById('agentPeriodTrades').textContent = latestAgent.agent_period_trades ?? 0;
      const pending = latestAgent.agent_pending_switch;
      const pendEl = document.getElementById('agentPending');
      pendEl.textContent = pending ? '是' : '否';
      pendEl.className = 'mono text-sm font-semibold ' + (pending ? 'text-amber-400' : 'text-emerald-400');
      const reasoning = latestAgent.agent_reasoning || '';
      const reasonDiv = document.getElementById('agentReasoning');
      if (reasoning) {
        reasonDiv.style.display = '';
        document.getElementById('agentReasoningText').textContent = reasoning;
      } else {
        reasonDiv.style.display = 'none';
      }
    } else {
      agentPanel.style.display = 'none';
    }

    // ── Decisions table ──
    if (decisions.length > 0) {
      const latest = decisions[0];
      const secAgo = Math.round((Date.now() - new Date(latest.timestamp + 'Z').getTime()) / 1000);
      document.getElementById('decisionRunning').textContent = secAgo < 120 ? '(last: ' + secAgo + 's ago)' : '(last: ' + (latest.timestamp || '').slice(11) + ')';
    }

    if (!decisions || decisions.length === 0) {
      body.innerHTML = '<tr><td colspan="14" class="text-center text-xs text-slate-500 py-6">No decisions yet — strategy may not be running</td></tr>';
      return;
    }

    body.innerHTML = decisions.map(d => {
      const sig = d.signal || 'HOLD';
      const sigColor = sig === 'BUY' ? 'long-chip' : sig === 'SELL' ? 'short-chip' : sig === 'CLOSE' ? 'bg-amber-500/15 text-amber-400' : 'bg-white/5 text-slate-400';
      const pos = d.current_pos || 0;
      const posColor = pos > 0 ? 'text-emerald-400' : pos < 0 ? 'text-red-400' : 'text-slate-500';
      const sub = d.agent_active_strategy || d.strategy_name || '';
      const subHtml = sub ? '<span class="px-1.5 py-0.5 rounded text-[0.65rem] bg-violet-500/15 text-violet-400">' + sub + '</span>' : '<span class="text-slate-500">--</span>';
      return '<tr>' +
        '<td class="mono text-xs text-slate-400">' + (d.timestamp || '').slice(11) + '</td>' +
        '<td class="text-xs">' + subHtml + '</td>' +
        '<td><span class="symbol-chip ' + sigColor + '" style="font-size:0.7rem">' + sig + '</span></td>' +
        '<td class="mono text-xs">' + formatNum(d.price || 0) + '</td>' +
        '<td class="mono text-xs ' + posColor + '">' + pos + '</td>' +
        '<td class="mono text-xs">' + formatNum(d.equity || 0) + '</td>' +
        '<td class="mono text-xs">' + (d.atr ? d.atr.toFixed(2) : '--') + '</td>' +
        '<td class="mono text-xs">' + (d.leverage || 1) + 'x</td>' +
        '<td class="mono text-xs">' + (d.score || 0) + '</td>' +
        '<td class="mono text-xs">' + (d.hold_bars || 0) + '</td>' +
        '<td class="mono text-xs ' + (d.cooldown > 0 ? 'text-amber-400' : 'text-slate-500') + '">' + (d.cooldown || 0) + '</td>' +
        '<td class="mono text-xs ' + (d.consecutive_losses > 0 ? 'text-red-400' : 'text-slate-500') + '">' + (d.consecutive_losses || 0) + '</td>' +
        '<td class="text-xs"><span class="px-1.5 py-0.5 rounded text-[0.65rem] ' + (d.status === 'ORDERED' ? 'bg-emerald-500/15 text-emerald-400' : d.status === 'DRY_RUN' ? 'bg-blue-500/15 text-blue-400' : d.status === 'HOLD' ? 'bg-white/5 text-slate-400' : d.status === 'SKIP' ? 'bg-amber-500/15 text-amber-400' : 'bg-white/5 text-slate-400') + '">' + (d.status || '--') + '</span></td>' +
        '<td class="text-xs text-slate-500 max-w-[150px] truncate" title="' + ((d.note || '').replace(/"/g, '&amp;quot;')) + '">' + (d.note || '') + '</td>' +
      '</tr>';
    }).join('');
  } catch(e) { console.error('refreshDecisions', e); }
}

// Status
function setStatusError() {
  const dot = document.querySelector('#statusDot span:first-child');
  dot.className = 'w-2 h-2 rounded-full bg-red-500 pulse-dot';
  document.getElementById('statusText').textContent = 'Error';
}
function setStatusOk() {
  const dot = document.querySelector('#statusDot span:first-child');
  dot.className = 'w-2 h-2 rounded-full bg-emerald-500 pulse-dot';
  document.getElementById('statusText').textContent = 'Connected';
}

// ── Performance Charts (Returns + Price with Trade Markers) ──

function initReturnsChart() {
  const container = document.getElementById('returns-chart');
  returnsChart = LightweightCharts.createChart(container, {
    layout: { background: { color: '#151b23' }, textColor: '#64748b', fontSize: 11, fontFamily: "'Inter', sans-serif" },
    grid: { vertLines: { color: 'rgba(255,255,255,0.03)' }, horzLines: { color: 'rgba(255,255,255,0.03)' } },
    crosshair: { mode: LightweightCharts.CrosshairMode.Normal, vertLine: { color: 'rgba(16,185,129,0.3)', labelBackgroundColor: '#1c2432' }, horzLine: { color: 'rgba(16,185,129,0.3)', labelBackgroundColor: '#1c2432' } },
    rightPriceScale: { borderColor: 'rgba(255,255,255,0.06)' },
    timeScale: { borderColor: 'rgba(255,255,255,0.06)', timeVisible: true, secondsVisible: false },
    handleScroll: { vertTouchDrag: false },
  });
  returnsSeries = returnsChart.addAreaSeries({
    topColor: 'rgba(16, 185, 129, 0.28)',
    bottomColor: 'rgba(16, 185, 129, 0.01)',
    lineColor: '#10b981',
    lineWidth: 2,
    crosshairMarkerRadius: 4,
    priceFormat: { type: 'custom', formatter: v => (v >= 0 ? '+' : '') + v.toFixed(2) + '%' },
  });
  // zero baseline
  returnsSeries.createPriceLine({ price: 0, color: 'rgba(255,255,255,0.08)', lineWidth: 1, lineStyle: 2, axisLabelVisible: false });
  new ResizeObserver(entries => {
    const { width, height } = entries[0].contentRect;
    returnsChart.applyOptions({ width, height });
  }).observe(container);
}

function initPriceTradesChart() {
  const container = document.getElementById('price-trades-chart');
  priceTradesChart = LightweightCharts.createChart(container, {
    layout: { background: { color: '#151b23' }, textColor: '#64748b', fontSize: 11, fontFamily: "'Inter', sans-serif" },
    grid: { vertLines: { color: 'rgba(255,255,255,0.03)' }, horzLines: { color: 'rgba(255,255,255,0.03)' } },
    crosshair: { mode: LightweightCharts.CrosshairMode.Normal, vertLine: { color: 'rgba(34,211,238,0.3)', labelBackgroundColor: '#1c2432' }, horzLine: { color: 'rgba(34,211,238,0.3)', labelBackgroundColor: '#1c2432' } },
    rightPriceScale: { borderColor: 'rgba(255,255,255,0.06)' },
    timeScale: { borderColor: 'rgba(255,255,255,0.06)', timeVisible: true, secondsVisible: false },
    handleScroll: { vertTouchDrag: false },
  });
  priceTradesSeries = priceTradesChart.addLineSeries({
    color: '#22d3ee',
    lineWidth: 2,
    crosshairMarkerRadius: 4,
    lastValueVisible: true,
    priceLineVisible: false,
  });

  // Tooltip on crosshair hover
  const tooltip = document.getElementById('tradeTooltip');
  priceTradesChart.subscribeCrosshairMove(param => {
    if (!param || !param.time || !param.point || tradeMarkersData.length === 0) {
      tooltip.style.display = 'none';
      return;
    }
    // Find trade within 60s of crosshair time
    const trade = tradeMarkersData.find(t => Math.abs(t.time - param.time) <= 60);
    if (trade) {
      tooltip.style.opacity = '1';
      tooltip.style.display = 'block';
      const sig = trade.signal || (trade.isLong ? 'BUY' : 'SELL');
      const isClose = sig === 'CLOSE';
      const sideIcon = isClose ? '<span style="color:#fbbf24;font-size:1rem;">&#9679;</span>' : trade.isLong ? '<span style="color:#10b981;font-size:1rem;">&#9650;</span>' : '<span style="color:#ef4444;font-size:1rem;">&#9660;</span>';
      const sideLabel = sig;
      const sideColor = isClose ? '#fbbf24' : trade.isLong ? '#10b981' : '#ef4444';
      const statusBadge = trade.status ? '<span style="margin-left:6px;font-size:0.65rem;padding:1px 6px;border-radius:4px;background:' + (trade.status === 'ORDERED' || trade.status === 'EXECUTED' ? 'rgba(16,185,129,0.15);color:#10b981' : trade.status === 'DRY_RUN' ? 'rgba(59,130,246,0.15);color:#60a5fa' : 'rgba(255,255,255,0.05);color:#64748b') + ';">' + trade.status + '</span>' : '';
      const displayStrategy = trade.agent_active_strategy ? (trade.strategy_name ? trade.strategy_name + ' \u2192 ' + trade.agent_active_strategy : trade.agent_active_strategy) : (trade.strategy_name || '');
      const strategyLine = displayStrategy ? '<div class="trade-tooltip-row"><span class="trade-tooltip-label">Strategy</span><span class="trade-tooltip-value" style="color:#a78bfa;">' + displayStrategy + '</span></div>' : '';
      const tpLine = trade.take_profit != null ? '<div class="trade-tooltip-row"><span class="trade-tooltip-label">Take Profit</span><span class="trade-tooltip-value" style="color:#10b981;">' + formatNum(trade.take_profit) + '</span></div>' : '';
      const slLine = trade.stop_loss != null ? '<div class="trade-tooltip-row"><span class="trade-tooltip-label">Stop Loss</span><span class="trade-tooltip-value" style="color:#ef4444;">' + formatNum(trade.stop_loss) + '</span></div>' : '';
      const sourceBadge = trade.source ? '<span style="margin-left:4px;font-size:0.6rem;padding:1px 4px;border-radius:3px;background:rgba(255,255,255,0.04);color:#64748b;">' + trade.source + '</span>' : '';
      tooltip.innerHTML =
        '<div style="display:flex;align-items:center;gap:6px;margin-bottom:6px;padding-bottom:6px;border-bottom:1px solid rgba(255,255,255,0.06);">' +
          sideIcon +
          '<span style="color:' + sideColor + ';font-weight:700;font-size:0.9rem;">' + sideLabel + '</span>' +
          statusBadge + sourceBadge +
          '<span style="margin-left:auto;color:#64748b;font-size:0.7rem;">' + new Date(trade.time * 1000).toLocaleString('en-US', {month:'short',day:'numeric',hour:'2-digit',minute:'2-digit',hour12:false}) + '</span>' +
        '</div>' +
        strategyLine +
        '<div class="trade-tooltip-row"><span class="trade-tooltip-label">Price</span><span class="trade-tooltip-value">' + formatNum(trade.price) + '</span></div>' +
        '<div class="trade-tooltip-row"><span class="trade-tooltip-label">Quantity</span><span class="trade-tooltip-value">' + trade.quantity + '</span></div>' +
        '<div class="trade-tooltip-row"><span class="trade-tooltip-label">Leverage</span><span class="trade-tooltip-value" style="color:#fbbf24;">' + trade.leverage + 'x</span></div>' +
        '<div class="trade-tooltip-row"><span class="trade-tooltip-label">Margin</span><span class="trade-tooltip-value" style="color:#22d3ee;">' + formatNum(trade.margin) + ' USDT</span></div>' +
        tpLine + slLine +
        (trade.pnl != null ? '<div class="trade-tooltip-row" style="margin-top:4px;padding-top:4px;border-top:1px solid rgba(255,255,255,0.06);"><span class="trade-tooltip-label">Realized PnL</span><span class="trade-tooltip-value" style="color:' + (trade.pnl >= 0 ? '#10b981' : '#ef4444') + ';">' + (trade.pnl >= 0 ? '+' : '') + formatNum(trade.pnl) + '</span></div>' : '');

      // Position tooltip near the crosshair
      const chartBox = container.getBoundingClientRect();
      let left = param.point.x + 16;
      let top = param.point.y - 20;
      if (left + 220 > chartBox.width) left = param.point.x - 220;
      if (top + 180 > chartBox.height) top = Math.max(4, chartBox.height - 180);
      if (top < 0) top = 4;
      tooltip.style.left = left + 'px';
      tooltip.style.top = (top + 44) + 'px';  // +44 for card header
    } else {
      tooltip.style.display = 'none';
    }
  });

  new ResizeObserver(entries => {
    const { width, height } = entries[0].contentRect;
    priceTradesChart.applyOptions({ width, height });
  }).observe(container);
}

async function refreshPerformanceCharts() {
  try {
    // ── 单一端点获取全部 dashboard 数据 ──
    const perfRes = await fetch(
      `${API_BASE}/api/dashboard/performance?symbol=${currentSymbol}&window=${currentWindow}`,
      {headers: SESSION_HEADERS}
    ).then(r => r.ok ? r.json() : null).catch(() => null);

    if (!perfRes) return;

    const { equity_curve, signals, ohlcv } = perfRes;

    // ══════════════════════════════════════════════════════
    // 1. Price Line (from ohlcv)
    // ══════════════════════════════════════════════════════
    if (ohlcv && ohlcv.length > 0) {
      const priceData = ohlcv.map(d => ({
        time: Math.floor(new Date(d.timestamp + 'Z').getTime() / 1000),
        value: d.close,
      }));
      priceTradesSeries.setData(priceData);

      const last = ohlcv[ohlcv.length - 1];
      const first = ohlcv[0];
      const chg = ((last.close - first.close) / first.close * 100);
      const latestEl = document.getElementById('priceTradesLatest');
      latestEl.innerHTML =
        '<span class="mono text-lg font-bold text-white">' + formatNum(last.close) + '</span>' +
        '<span class="mono text-xs px-2 py-0.5 rounded-md ' + (chg >= 0 ? 'bg-emerald-500/15 text-emerald-400' : 'bg-red-500/15 text-red-400') + '">' + (chg >= 0 ? '+' : '') + chg.toFixed(2) + '%</span>';
    }

    // ══════════════════════════════════════════════════════
    // 2. Cumulative Returns (from equity_curve)
    // ══════════════════════════════════════════════════════
    if (equity_curve && equity_curve.length > 0) {
      const rMap = new Map();
      equity_curve.forEach(e => {
        const ts = e.timestamp + (e.timestamp.includes('Z') || e.timestamp.includes('+') ? '' : 'Z');
        const t = Math.floor(new Date(ts).getTime() / 1000);
        rMap.set(t, { time: t, value: e.return_pct });
      });
      const uniqueReturns = [...rMap.values()].sort((a, b) => a.time - b.time);

      returnsSeries.setData(uniqueReturns);
      const latestRet = uniqueReturns[uniqueReturns.length - 1].value;
      const retEl = document.getElementById('returnsLatest');
      retEl.innerHTML =
        '<span class="mono text-sm font-bold ' + (latestRet >= 0 ? 'text-emerald-400' : 'text-red-400') + '">' +
        (latestRet >= 0 ? '+' : '') + latestRet.toFixed(2) + '%</span>';
      returnsSeries.applyOptions({
        topColor: latestRet >= 0 ? 'rgba(16,185,129,0.28)' : 'rgba(239,68,68,0.28)',
        bottomColor: latestRet >= 0 ? 'rgba(16,185,129,0.01)' : 'rgba(239,68,68,0.01)',
        lineColor: latestRet >= 0 ? '#10b981' : '#ef4444',
      });
    } else {
      returnsSeries.setData([]);
      document.getElementById('returnsLatest').innerHTML = '<span class="mono text-sm font-bold text-slate-400">No data</span>';
    }

    // ══════════════════════════════════════════════════════
    // 3. BUY/SELL/CLOSE Signal Markers (from merged signals)
    // ══════════════════════════════════════════════════════
    tradeMarkersData = [];
    const markers = [];

    if (signals && signals.length > 0) {
      signals.forEach(s => {
        const sig = (s.signal || '').toUpperCase();
        if (sig === 'HOLD' || sig === '' || sig === 'TRAILING_STOP_UPDATE') return;
        if (!s.timestamp || !s.price) return;

        const ts = s.timestamp + (s.timestamp.includes('Z') || s.timestamp.includes('+') ? '' : 'Z');
        const time = Math.floor(new Date(ts).getTime() / 60000) * 60; // snap to minute
        const isLong = (sig === 'BUY');
        const isClose = (sig === 'CLOSE');
        const price = parseFloat(s.price || 0);
        const qty = parseFloat(s.quantity || 0);
        const lev = parseInt(s.leverage || 1);
        const margin = lev > 0 && price > 0 ? (price * qty / lev) : 0;
        const pnl = s.realized_pnl != null ? parseFloat(s.realized_pnl) : null;
        const status = s.status || '';
        const source = s.source || '';

        tradeMarkersData.push({
          time, isLong, price, quantity: qty, leverage: lev,
          margin, pnl, signal: sig, status, source,
          strategy_name: s.strategy_name || '',
          agent_active_strategy: s.agent_active_strategy || '',
          take_profit: s.take_profit,
          stop_loss: s.stop_loss,
        });

        // Build chart markers
        const qtyLabel = qty > 0 ? (' \u00b7 ' + qty) : '';
        if (isClose) {
          markers.push({
            time,
            position: 'aboveBar',
            color: '#fbbf24',
            shape: 'circle',
            text: 'CLOSE' + qtyLabel,
          });
        } else {
          markers.push({
            time,
            position: isLong ? 'belowBar' : 'aboveBar',
            color: isLong ? '#10b981' : '#ef4444',
            shape: isLong ? 'arrowUp' : 'arrowDown',
            text: (isLong ? 'BUY' : 'SELL') + ' ' + lev + 'x' + qtyLabel,
          });
        }
      });
    }

    // Deduplicate by time (keep last)
    const mMap = new Map();
    markers.forEach(m => mMap.set(m.time, m));
    const uniqueMarkers = [...mMap.values()].sort((a, b) => a.time - b.time);
    priceTradesSeries.setMarkers(uniqueMarkers);

    const tdMap = new Map();
    tradeMarkersData.forEach(t => tdMap.set(t.time, t));
    tradeMarkersData = [...tdMap.values()].sort((a, b) => a.time - b.time);

  } catch(e) { console.error('refreshPerformanceCharts', e); }
}

// Refresh All
async function refreshAll() {
  try {
    await Promise.all([
      refreshChart(),
      refreshAccount(),
      refreshPositions(),
      refreshOrders(),
      refreshTradeStats(),
      refreshTradeHistory(),
      refreshDecisions(),
      refreshCollector(),
      refreshPerformanceCharts(),
    ]);
    setStatusOk();
  } catch(e) {
    console.error('refreshAll', e);
    setStatusError();
  }
}

// Helpers
function formatNum(n) {
  if (n === null || n === undefined || isNaN(n)) return '--';
  const abs = Math.abs(n);
  if (abs >= 1_000_000) return n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  if (abs >= 1) return n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  if (abs >= 0.0001) return n.toFixed(6);
  return n.toExponential(4);
}
</script>
</body>
</html>"""


def create_dashboard_app(api_internal_url: str, session_id: str = ""):
    """创建独立的 Dashboard FastAPI 应用，内置反向代理。

    api_internal_url: 内部 API 地址（如 http://localhost:8000），
                      仅在服务端做反向代理，不暴露给浏览器。
    session_id: 注入前端 HTML 的 session 标识。

    架构:
      浏览器 → (ngrok) → 8001 /dashboard  → 返回 HTML
      浏览器 → (ngrok) → 8001 /api/*      → 反向代理 → localhost:8000/api/*
      8000 端口无需对外开放。
    """
    import httpx
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse, Response

    app = FastAPI(title="Live Trading Dashboard", docs_url=None, redoc_url=None)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 前端 HTML: API_BASE 为空 = 同源请求，全部走 8001 的反向代理
    html = DASHBOARD_HTML.replace("__API_BASE__", "")
    html = html.replace("__SESSION_ID__", session_id)

    backend_base = api_internal_url.rstrip("/")

    # ── Dashboard 页面 ──
    @app.get("/", response_class=HTMLResponse)
    @app.get("/dashboard", response_class=HTMLResponse)
    async def serve_dashboard():
        return HTMLResponse(content=html)

    # ── 反向代理: /api/* → localhost:8000/api/* ──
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

    # ── 健康检查 ──
    @app.get("/health")
    async def dashboard_health():
        return {"status": "ok", "service": "dashboard", "backend": backend_base}

    return app


_dashboard_server: dict = {}  # {key: (thread, port)}


def run_dashboard_server(
    api_url: str,
    session_id: str = "",
    port: int = 8001,
    host: str = "0.0.0.0",
) -> int:
    """在后台线程启动 Dashboard 服务。同一 api_url + session_id 只启动一次。

    api_url: 内部 API 地址（如 http://localhost:8000），用于反向代理
    session_id: 注入前端的 session 标识
    host: 绑定地址，默认 0.0.0.0 以便 ngrok 可访问
    """
    import threading
    import time

    key = api_url.strip().rstrip("/") + "|" + session_id
    if key in _dashboard_server:
        _, p = _dashboard_server[key]
        return p

    import uvicorn
    app = create_dashboard_app(api_url.strip().rstrip("/"), session_id=session_id)

    def _run():
        uvicorn.run(app, host=host, port=port, log_level="warning")

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    _dashboard_server[key] = (t, port)
    time.sleep(0.8)  # 等待 uvicorn 就绪
    return port
