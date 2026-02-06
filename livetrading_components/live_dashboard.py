"""
Live Trading Dashboard Component for Langflow

This component starts a Binance API server and serves a beautiful real-time
trading dashboard with K-line charts, account info, positions, and open orders.
"""

import os
import sys
import threading
from pathlib import Path

# Get project root from environment variable or fallback to relative path
ROOT_PATH = os.environ.get(
    "FACTOR_STRATEGY_LLM_ROOT",
    str(Path(__file__).resolve().parents[1])
)

# Add the project root to path BEFORE any other imports
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

from langflow.custom import Component
from langflow.io import (
    StrInput,
    IntInput,
    Output,
)
from langflow.schema import Data
from langflow.schema.message import Message


# ---------------------------------------------------------------------------
# Embedded HTML Dashboard
# ---------------------------------------------------------------------------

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

<!-- ── Header ────────────────────────────────────────────────── -->
<header class="glass sticky top-0 z-50 border-b border-white/5">
  <div class="max-w-[1800px] mx-auto px-6 h-14 flex items-center justify-between">
    <div class="flex items-center gap-3">
      <div class="w-8 h-8 rounded-lg bg-gradient-to-br from-cyan-400 to-blue-600 flex items-center justify-center">
        <svg width="16" height="16" fill="none" stroke="white" stroke-width="2.5" viewBox="0 0 24 24"><path d="M3 17l6-6 4 4 8-8"/><path d="M17 7h4v4"/></svg>
      </div>
      <span class="text-base font-semibold tracking-tight">Live Trading</span>
      <span class="text-xs text-slate-500 font-medium ml-1">Dashboard</span>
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

<!-- ── Main ──────────────────────────────────────────────────── -->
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

  <!-- Row 3: Positions & Orders -->
  <div class="grid grid-cols-1 lg:grid-cols-2 gap-5">
    <!-- Positions -->
    <div class="card fade-in">
      <div class="p-4 pb-2 flex items-center justify-between">
        <div class="text-sm font-semibold flex items-center gap-2">
          <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" class="text-emerald-400"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>
          Active Positions
          <span id="posCountBadge" class="text-xs bg-white/5 px-2 py-0.5 rounded-full text-slate-400">0</span>
        </div>
      </div>
      <div class="overflow-x-auto">
        <table>
          <thead>
            <tr><th>Symbol</th><th>Side</th><th>Size</th><th>Entry Price</th><th>Mark Price</th><th>Liq. Price</th><th>Leverage</th><th>Unrealized PnL</th><th>ROE %</th></tr>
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

  <!-- Row 4: Collector Status -->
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

<!-- ── Footer ────────────────────────────────────────────────── -->
<footer class="border-t border-white/5 mt-8">
  <div class="max-w-[1800px] mx-auto px-6 py-4 flex items-center justify-between text-xs text-slate-500">
    <span>FactorStrategyLLM &middot; Live Trading Dashboard</span>
    <span>Auto-refresh: <span id="refreshInterval" class="mono text-slate-400">5s</span></span>
  </div>
</footer>

<script>
// ── Config ──────────────────────────────────────────────────
const API_BASE = window.location.origin;
let currentSymbol = 'BTCUSDT';
let currentWindow = 240;
let chart = null;
let candleSeries = null;
let volumeSeries = null;
let currentOrderTab = 'regular';
let refreshTimer = null;
const REFRESH_MS = 5000;

// ── Init ────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', async () => {
  updateClock();
  setInterval(updateClock, 1000);
  await loadSymbols();
  initChart();
  await refreshAll();
  refreshTimer = setInterval(refreshAll, REFRESH_MS);
});

function updateClock() {
  document.getElementById('clock').textContent = new Date().toLocaleTimeString('en-US', { hour12: false });
}

// ── Symbols ─────────────────────────────────────────────────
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

// ── Chart ───────────────────────────────────────────────────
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

    // Update price display
    const last = data.data[data.data.length - 1];
    const first = data.data[0];
    const change = ((last.close - first.open) / first.open * 100);
    document.getElementById('lastPrice').textContent = formatNum(last.close);
    const changeEl = document.getElementById('priceChange');
    changeEl.textContent = (change >= 0 ? '+' : '') + change.toFixed(2) + '%';
    changeEl.className = `mono text-xs px-2 py-0.5 rounded-md ${change >= 0 ? 'bg-emerald-500/15 text-emerald-400' : 'bg-red-500/15 text-red-400'}`;
  } catch(e) { console.error('refreshChart', e); }
}

// ── Account ─────────────────────────────────────────────────
async function refreshAccount() {
  try {
    const [accRes, balRes] = await Promise.all([
      fetch(`${API_BASE}/api/account`).then(r => r.ok ? r.json() : null).catch(() => null),
      fetch(`${API_BASE}/api/account/balance`).then(r => r.ok ? r.json() : null).catch(() => null),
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

    // Balance breakdown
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

// ── Positions ───────────────────────────────────────────────
async function refreshPositions() {
  try {
    const res = await fetch(`${API_BASE}/api/account/positions`);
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
      const marginType = p.marginType || p.margin_type || '';
      const breakEven = parseFloat(p.breakEvenPrice || p.break_even_price || 0);
      const notional = parseFloat(p.notional || 0);
      const roe = entry > 0 ? ((mark - entry) / entry * lev * 100 * (isLong ? 1 : -1)) : 0;

      return `<tr>
        <td class="font-semibold text-white">${p.symbol}</td>
        <td><span class="symbol-chip ${isLong ? 'long-chip' : 'short-chip'}">${isLong ? '▲ LONG' : '▼ SHORT'}</span></td>
        <td class="mono">${Math.abs(amt)}</td>
        <td class="mono">${formatNum(entry)}</td>
        <td class="mono text-white font-medium">${formatNum(mark)}</td>
        <td class="mono text-slate-400">${liq > 0 ? formatNum(liq) : '--'}</td>
        <td><span class="text-xs bg-white/5 px-2 py-0.5 rounded-md mono">${lev}x ${marginType ? '<span class=\\"text-slate-500\\">' + marginType + '</span>' : ''}</span></td>
        <td class="mono font-medium ${pnl >= 0 ? 'text-emerald-400' : 'text-red-400'}">${pnl >= 0 ? '+' : ''}${formatNum(pnl)} USDT</td>
        <td class="mono font-medium ${roe >= 0 ? 'text-emerald-400' : 'text-red-400'}">${roe >= 0 ? '+' : ''}${roe.toFixed(2)}%</td>
      </tr>`;
    }).join('');
  } catch(e) { console.error('refreshPositions', e); setStatusError(); }
}

// ── Orders ──────────────────────────────────────────────────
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
    const res = await fetch(`${API_BASE}${endpoint}`);
    if (!res.ok) return;
    let orders = await res.json();

    // Algo orders may be in { orders: [...] } format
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

// ── Collector Status ────────────────────────────────────────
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

// ── Status ──────────────────────────────────────────────────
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

// ── Refresh All ─────────────────────────────────────────────
async function refreshAll() {
  try {
    await Promise.all([
      refreshChart(),
      refreshAccount(),
      refreshPositions(),
      refreshOrders(),
      refreshCollector(),
    ]);
    setStatusOk();
  } catch(e) {
    console.error('refreshAll', e);
    setStatusError();
  }
}

// ── Helpers ─────────────────────────────────────────────────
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


# ---------------------------------------------------------------------------
# Langflow Component
# ---------------------------------------------------------------------------

class LiveDashboardComponent(Component):
    """
    Live Trading Dashboard Component

    Starts a Binance API server with real-time OHLCV data collection and serves
    a beautiful web dashboard displaying K-line charts, account information,
    positions, and open orders.
    """

    display_name = "Live Dashboard"
    description = "Real-time trading dashboard with K-line charts, account & position info"
    icon = "activity"
    name = "LiveDashboard"

    inputs = [
        StrInput(
            name="symbols",
            display_name="Symbols",
            info="Comma-separated trading symbols to collect (e.g. BTCUSDT,ETHUSDT)",
            value="BTCUSDT,ETHUSDT",
        ),
        IntInput(
            name="port",
            display_name="Port",
            info="Port for the dashboard server",
            value=8000,
        ),
        IntInput(
            name="poll_interval",
            display_name="Poll Interval (s)",
            info="Seconds between OHLCV collection polls",
            value=60,
        ),
        StrInput(
            name="db_path",
            display_name="Database Path",
            info="Path to SQLite database for OHLCV storage",
            value="workdir/binance/ohlcv.db",
        ),
    ]

    outputs = [
        Output(display_name="Dashboard", name="dashboard_page", method="get_dashboard_page"),
        Output(display_name="URL", name="url_output", method="get_url_output"),
        Output(display_name="Server Status", name="server_status", method="get_server_status"),
    ]

    # Class-level tracking of running servers to avoid double-start
    _running_servers: dict = {}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._server_thread = None
        self._app = None

    def _start_server(self):
        """Start the Binance API server with the dashboard in a background thread."""
        import uvicorn
        from fastapi.responses import HTMLResponse

        port = self.port

        # Check if already running on this port
        if port in LiveDashboardComponent._running_servers:
            info = LiveDashboardComponent._running_servers[port]
            if info["thread"].is_alive():
                self._app = info["app"]
                self._server_thread = info["thread"]
                return
            else:
                # Thread died, clean up
                del LiveDashboardComponent._running_servers[port]

        # Parse symbols
        symbols = [s.strip().upper() for s in self.symbols.split(",") if s.strip()]

        # Resolve DB path
        db_path = self.db_path
        if not os.path.isabs(db_path):
            db_path = os.path.join(ROOT_PATH, db_path)

        # Import and create app
        from src.api.binance import create_app

        app = create_app(
            symbols=symbols,
            db_path=db_path,
            poll_interval=self.poll_interval,
        )

        # Add dashboard route
        @app.get("/", response_class=HTMLResponse, tags=["Dashboard"])
        async def dashboard():
            """Serve the live trading dashboard."""
            return HTMLResponse(content=DASHBOARD_HTML)

        @app.get("/dashboard", response_class=HTMLResponse, tags=["Dashboard"])
        async def dashboard_alt():
            """Serve the live trading dashboard (alt route)."""
            return HTMLResponse(content=DASHBOARD_HTML)

        self._app = app

        # Start uvicorn in background thread
        config = uvicorn.Config(
            app,
            host="0.0.0.0",
            port=port,
            log_level="info",
        )
        server = uvicorn.Server(config)

        thread = threading.Thread(
            target=server.run,
            daemon=True,
            name=f"live-dashboard-{port}",
        )
        thread.start()

        self._server_thread = thread
        LiveDashboardComponent._running_servers[port] = {
            "thread": thread,
            "app": app,
            "server": server,
        }

    def get_dashboard_page(self) -> Message:
        """Start the server and return the dashboard as an embedded iframe."""
        self._start_server()
        import time
        time.sleep(1)  # brief wait for server startup
        url = f"http://localhost:{self.port}"
        # Output an iframe tag — the Langflow frontend IframeRenderer will
        # render it as a beautiful embedded browser frame with title bar,
        # fullscreen toggle, and open-in-new-tab button.
        html = f'<iframe src="{url}" title="Live Trading Dashboard" height="750" width="100%"></iframe>'
        return Message(text=html)

    def get_url_output(self) -> Data:
        """Start the server and return the dashboard URL as Data for connecting to Web Viewer."""
        self._start_server()
        import time
        time.sleep(1)
        url = f"http://localhost:{self.port}"
        symbols = [s.strip().upper() for s in self.symbols.split(",") if s.strip()]
        return Data(data={
            "url": url,
            "title": "Live Trading Dashboard",
            "symbols": symbols,
        })

    def get_server_status(self) -> Data:
        """Return server status information."""
        self._start_server()
        symbols = [s.strip().upper() for s in self.symbols.split(",") if s.strip()]
        is_alive = self._server_thread is not None and self._server_thread.is_alive()
        return Data(data={
            "url": f"http://localhost:{self.port}",
            "running": is_alive,
            "port": self.port,
            "symbols": symbols,
            "poll_interval": self.poll_interval,
            "db_path": self.db_path,
        })
