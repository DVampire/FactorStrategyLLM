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
  /* Export dropdown */
  .export-dropdown { position: relative; display: inline-block; }
  .export-dropdown-menu { display: none; position: absolute; right: 0; top: 100%; margin-top: 4px; background: #1c2432; border: 1px solid rgba(255,255,255,0.1); border-radius: 8px; overflow: hidden; z-index: 100; min-width: 150px; box-shadow: 0 8px 24px rgba(0,0,0,0.4); }
  .export-dropdown.open .export-dropdown-menu { display: block; }
  .export-dropdown-item { display: flex; align-items: center; gap: 8px; padding: 8px 14px; font-size: 0.78rem; color: #e2e8f0; cursor: pointer; transition: background 0.15s; }
  .export-dropdown-item:hover { background: rgba(34,211,238,0.08); }
  .export-dropdown-item svg { flex-shrink: 0; }
  /* Page nav */
  .page-nav { display: flex; gap: 4px; padding: 8px 0; }
  .page-nav-btn { padding: 8px 20px; border-radius: 8px; font-size: 0.82rem; font-weight: 600; cursor: pointer; border: 1px solid transparent; transition: all 0.2s; color: #94a3b8; background: transparent; }
  .page-nav-btn.active { background: rgba(34,211,238,0.1); color: #22d3ee; border-color: rgba(34,211,238,0.25); }
  .page-nav-btn:not(.active):hover { background: rgba(255,255,255,0.04); color: #e2e8f0; }
  /* Print styles */
  @media print {
    body { background: #fff !important; color: #1a1a1a !important; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
    header, footer, #sessionControls, .export-dropdown, #tradeTooltip { display: none !important; }
    .glass, .card { background: #fff !important; border-color: #ddd !important; box-shadow: none !important; backdrop-filter: none !important; }
    .stat-value, .mono { color: #1a1a1a !important; }
    th { color: #555 !important; border-color: #ddd !important; }
    td { border-color: #eee !important; }
    main { padding: 0 !important; }
    .fade-in { animation: none !important; }
    canvas { max-width: 100% !important; }
  }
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
      <span class="text-[0.6rem] text-slate-600 font-mono ml-2 px-1.5 py-0.5 rounded bg-white/[0.03] border border-white/[0.04]">v1.0.1</span>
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
      <div id="sessionControls" class="flex items-center gap-2">
        <button id="btnStop" onclick="stopSession()"
          class="px-3 py-1 rounded-lg text-xs font-semibold bg-red-500/15 text-red-400 border border-red-500/30 hover:bg-red-500/25 transition-all cursor-pointer"
          title="Stop strategy & data streams">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor" class="inline -mt-px mr-0.5"><rect x="6" y="6" width="12" height="12" rx="1"/></svg>
          Stop
        </button>
        <button id="btnRestart" onclick="restartSession()"
          class="px-3 py-1 rounded-lg text-xs font-semibold bg-emerald-500/15 text-emerald-400 border border-emerald-500/30 hover:bg-emerald-500/25 transition-all cursor-pointer"
          title="Restart strategy & data streams">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" class="inline -mt-px mr-0.5"><path d="M1 4v6h6"/><path d="M3.51 15a9 9 0 105.64-11.36L1 10"/></svg>
          Restart
        </button>
      </div>
      <div class="export-dropdown" id="exportDropdown">
        <button onclick="toggleExportMenu()"
          class="px-3 py-1 rounded-lg text-xs font-semibold bg-blue-500/15 text-blue-400 border border-blue-500/30 hover:bg-blue-500/25 transition-all cursor-pointer"
          title="Export dashboard">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" class="inline -mt-px mr-0.5"><path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
          Export
        </button>
        <div class="export-dropdown-menu">
          <div class="export-dropdown-item" onclick="downloadHTML()">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#22d3ee" stroke-width="2"><path d="M13 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V9z"/><polyline points="13 2 13 9 20 9"/></svg>
            <span>Download HTML</span>
          </div>
          <div class="export-dropdown-item" onclick="downloadPDF()">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#ef4444" stroke-width="2"><path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>
            <span>Download PDF</span>
          </div>
        </div>
      </div>
      <div id="statusDot" class="flex items-center gap-1.5 text-xs text-slate-400">
        <span class="w-2 h-2 rounded-full bg-emerald-500 pulse-dot"></span>
        <span id="statusText">Connected</span>
      </div>
      <span id="clock" class="mono text-xs text-slate-500"></span>
    </div>
  </div>
</header>

<!-- Page Navigation -->
<nav class="glass border-b border-white/5">
  <div class="max-w-[1800px] mx-auto px-6 page-nav">
    <button class="page-nav-btn active" id="navTrading" onclick="switchPage('trading')">
      <svg width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" class="inline -mt-0.5 mr-1"><path d="M3 17l6-6 4 4 8-8"/><path d="M17 7h4v4"/></svg>
      Trading Dashboard
    </button>
    <button class="page-nav-btn" id="navFactors" onclick="switchPage('factors')">
      <svg width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" class="inline -mt-0.5 mr-1"><path d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z"/></svg>
      Factor Analysis
    </button>
  </div>
</nav>

<!-- Page: Trading Dashboard -->
<div id="tradingPage">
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

  <!-- Row 6: Agent Strategy Panel -->
  <div id="agentPanel" class="card fade-in">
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
          <tr><th>Time</th><th>Sub-Strategy</th><th>Signal</th><th>Price</th><th>Position</th><th>Equity</th><th>ATR</th><th>Lev</th><th>Score</th><th>Hold</th><th>CD</th><th>Losses</th><th>Status</th><th>Reasoning</th><th>Note</th></tr>
        </thead>
        <tbody id="decisionsBody">
          <tr><td colspan="15" class="text-center text-xs text-slate-500 py-8">Loading...</td></tr>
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
</div><!-- /tradingPage -->

<!-- Page: Factor Analysis -->
<div id="factorPage" style="display:none;">
  <iframe id="factorFrame" style="width:100%; height:calc(100vh - 110px); border:none; background:#0f1419;" src="about:blank"></iframe>
</div>

<script>
// Config (placeholders replaced server-side by live_dashboard.py)
const API_BASE = "__API_BASE__";
// SESSION_ID: 服务器注入优先（live_dashboard.py 在返回 HTML 前直接替换占位符）；
// 若占位符未被替换（直接访问 /dashboard 不带 session_id param），则从 URL param 兜底。
const _injectedSessionId = "__SESSION_ID__";
// 注意: 比较字符串故意拆分, 防止服务端 replace("__SESSION_ID__", ...) 同时替换此处
const _placeholder = "__SESSION" + "_ID__";
const SESSION_ID = (_injectedSessionId && _injectedSessionId !== _placeholder)
  ? _injectedSessionId
  : (new URLSearchParams(window.location.search).get('session_id') || "");
const SESSION_HEADERS = SESSION_ID ? { "X-Session-Id": SESSION_ID } : {};
const _injectedStrategy = "__STRATEGY_NAME__";
const _stratPlaceholder = "__STRATEGY" + "_NAME__";
const STRATEGY_NAME = (_injectedStrategy && _injectedStrategy !== _stratPlaceholder)
  ? _injectedStrategy : "";
let currentSymbol = 'BTCUSDT';
let currentWindow = 240;
let chart = null;
let candleSeries = null;
let volumeSeries = null;
let currentOrderTab = 'regular';
let refreshTimer = null;
const REFRESH_MS = 60000;
let returnsChart = null;
let returnsSeries = null;
let priceTradesChart = null;
let priceTradesSeries = null;
let tradeMarkersData = [];
let sessionPaused = false;
let currentPage = 'trading';

// ── Page Navigation ──────────────────────────────────
function switchPage(page) {
  currentPage = page;
  const tradingPage = document.getElementById('tradingPage');
  const factorPage = document.getElementById('factorPage');
  const navTrading = document.getElementById('navTrading');
  const navFactors = document.getElementById('navFactors');

  if (page === 'factors') {
    tradingPage.style.display = 'none';
    factorPage.style.display = 'block';
    navTrading.classList.remove('active');
    navFactors.classList.add('active');
  } else {
    tradingPage.style.display = '';
    factorPage.style.display = 'none';
    navTrading.classList.add('active');
    navFactors.classList.remove('active');
  }
}

let _factorLoaded = false;
let _factorStrategy = '';
function renderFactorAnalysis(html, data) {
  const iframe = document.getElementById('factorFrame');
  window._factorData = data;
  if (!html || !data) {
    if (!_factorLoaded) return;
    _factorLoaded = false;
    _factorStrategy = '';
    iframe.srcdoc = `<!DOCTYPE html><html><head><meta charset="UTF-8"><style>
      body{margin:0;background:#0f1419;display:flex;align-items:center;justify-content:center;
      height:100vh;font-family:Inter,sans-serif;color:#64748b;}
    </style></head><body><div style="text-align:center;">
      <div style="font-size:1.2rem;margin-bottom:8px;">暂无因子数据</div>
      <div style="font-size:0.8rem;">等待策略首次决策后自动显示...</div>
    </div></body></html>`;
    return;
  }
  const newStrategy = data.strategy_name || '';
  if (!_factorLoaded || newStrategy !== _factorStrategy) {
    _factorLoaded = true;
    _factorStrategy = newStrategy;
    iframe.srcdoc = html;
  } else {
    try { iframe.contentWindow.postMessage({type: 'factor_update', payload: data}, '*'); } catch(e) {}
  }
}

// ── Session Control ──────────────────────────────────
async function stopSession() {
  if (!SESSION_ID) { alert('No session ID'); return; }
  const btn = document.getElementById('btnStop');
  btn.disabled = true; btn.textContent = '...';
  try {
    const resp = await fetch(`${API_BASE}/api/sessions/${SESSION_ID}/stop`, { method: 'POST', headers: SESSION_HEADERS });
    if (resp.ok) {
      sessionPaused = true;
      updateSessionUI();
    } else {
      const err = await resp.json().catch(() => ({}));
      alert('Stop failed: ' + (err.detail || resp.status));
    }
  } catch(e) { alert('Stop error: ' + e.message); }
  btn.disabled = false;
  btn.innerHTML = '<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor" class="inline -mt-px mr-0.5"><rect x="6" y="6" width="12" height="12" rx="1"/></svg> Stop';
}

async function restartSession() {
  if (!SESSION_ID) { alert('No session ID'); return; }
  const btn = document.getElementById('btnRestart');
  btn.disabled = true; btn.textContent = '...';
  try {
    const resp = await fetch(`${API_BASE}/api/sessions/${SESSION_ID}/start`, { method: 'POST', headers: SESSION_HEADERS });
    if (resp.ok) {
      sessionPaused = false;
      updateSessionUI();
    } else {
      const err = await resp.json().catch(() => ({}));
      alert('Restart failed: ' + (err.detail || resp.status));
    }
  } catch(e) { alert('Restart error: ' + e.message); }
  btn.disabled = false;
  btn.innerHTML = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" class="inline -mt-px mr-0.5"><path d="M1 4v6h6"/><path d="M3.51 15a9 9 0 105.64-11.36L1 10"/></svg> Restart';
}

function updateSessionUI() {
  const dot = document.querySelector('#statusDot span:first-child');
  const text = document.getElementById('statusText');
  const stopBtn = document.getElementById('btnStop');
  const restartBtn = document.getElementById('btnRestart');
  if (sessionPaused) {
    dot.className = 'w-2 h-2 rounded-full bg-amber-500 pulse-dot';
    text.textContent = 'Paused';
    text.className = 'text-amber-400';
    stopBtn.style.opacity = '0.4';
    stopBtn.style.pointerEvents = 'none';
    restartBtn.style.opacity = '1';
    restartBtn.style.pointerEvents = 'auto';
  } else {
    dot.className = 'w-2 h-2 rounded-full bg-emerald-500 pulse-dot';
    text.textContent = 'Connected';
    text.className = '';
    stopBtn.style.opacity = '1';
    stopBtn.style.pointerEvents = 'auto';
    restartBtn.style.opacity = '0.4';
    restartBtn.style.pointerEvents = 'none';
  }
}

async function pollSessionStatus() {
  if (!SESSION_ID) return;
  try {
    const resp = await fetch(`${API_BASE}/api/sessions/${SESSION_ID}/status`, { headers: SESSION_HEADERS });
    if (resp.ok) {
      const data = await resp.json();
      sessionPaused = !!data.paused;
      updateSessionUI();
    } else if (resp.status === 404) {
      sessionPaused = true;
      updateSessionUI();
      const dot = document.querySelector('#statusDot span:first-child');
      dot.className = 'w-2 h-2 rounded-full bg-red-500';
      document.getElementById('statusText').textContent = 'Removed';
    }
  } catch(e) {}
}

// 时间戳解析: 兼容 Safari (需要 ISO 8601 'T' 分隔符)
function parseTS(ts) {
  if (!ts) return NaN;
  let s = String(ts).replace(' ', 'T');
  if (!s.includes('Z') && !s.includes('+')) s += 'Z';
  return new Date(s).getTime();
}
function tsToSec(ts) { return Math.floor(parseTS(ts) / 1000); }

// Init
document.addEventListener('DOMContentLoaded', async () => {
  updateClock();
  setInterval(updateClock, 1000);
  await loadSymbols();
  initChart();
  initReturnsChart();
  initPriceTradesChart();
  await pollSessionStatus();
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

function renderChart(ohlcvData) {
  try {
    if (!ohlcvData || ohlcvData.length === 0) return;

    const candles = ohlcvData.map(d => ({
      time: tsToSec(d.timestamp),
      open: d.open, high: d.high, low: d.low, close: d.close,
    }));
    const volumes = ohlcvData.map(d => ({
      time: tsToSec(d.timestamp),
      value: d.volume,
      color: d.close >= d.open ? 'rgba(16,185,129,0.25)' : 'rgba(239,68,68,0.25)',
    }));

    candleSeries.setData(candles);
    volumeSeries.setData(volumes);

    const last = ohlcvData[ohlcvData.length - 1];
    const first = ohlcvData[0];
    const change = ((last.close - first.open) / first.open * 100);
    document.getElementById('lastPrice').textContent = formatNum(last.close);
    const changeEl = document.getElementById('priceChange');
    changeEl.textContent = (change >= 0 ? '+' : '') + change.toFixed(2) + '%';
    changeEl.className = `mono text-xs px-2 py-0.5 rounded-md ${change >= 0 ? 'bg-emerald-500/15 text-emerald-400' : 'bg-red-500/15 text-red-400'}`;
  } catch(e) { console.error('renderChart', e); }
}

// Account
function renderAccount(accRes, balRes) {
  try {
    if (accRes && Object.keys(accRes).length > 0) {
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
  } catch(e) { console.error('renderAccount', e); }
}

// Positions (from DB snapshot, rendered by refreshPerformanceCharts)
function renderPositions(positions) {
  try {
    const body = document.getElementById('positionsBody');
    document.getElementById('posCount').textContent = positions.length;
    document.getElementById('posCountBadge').textContent = positions.length;

    if (!positions || positions.length === 0) {
      body.innerHTML = '<tr><td colspan="9" class="text-center text-xs text-slate-500 py-6">No active positions</td></tr>';
      return;
    }

    body.innerHTML = positions.map(p => {
      const amt = parseFloat(p.size || 0);
      const isLong = amt > 0;
      const entry = parseFloat(p.entry_price || 0);
      const mark = parseFloat(p.mark_price || 0);
      const pnl = parseFloat(p.pnl || 0);
      const lev = parseInt(p.leverage || 1);
      const liq = parseFloat(p.liq_price || 0);
      const marginType = (p.margin_type || 'crossed').toLowerCase();
      const breakEven = parseFloat(p.break_even_price || 0) || entry;
      const initialMargin = parseFloat(p.margin || 0);
      const marginRatio = parseFloat(p.margin_ratio || 0);
      const roi = parseFloat(p.pnl_roi_pct || 0);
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
  } catch(e) { console.error('renderPositions', e); }
}

// Orders
let orderTabBtns = null;
let _cachedOrders = [];
let _cachedAlgoOrders = [];
function switchOrderTab(tab, btn) {
  currentOrderTab = tab;
  if (!orderTabBtns) orderTabBtns = document.querySelectorAll('.tab-btn');
  orderTabBtns.forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  _renderOrdersTab();
}

function renderOrders(orders, algoOrders) {
  _cachedOrders = Array.isArray(orders) ? orders : [];
  _cachedAlgoOrders = Array.isArray(algoOrders) ? algoOrders : [];
  _renderOrdersTab();
}

function _renderOrdersTab() {
  try {
    let orders = currentOrderTab === 'algo' ? _cachedAlgoOrders : _cachedOrders;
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
        // BUY/SELL is the order side; it is not equal to LONG/SHORT in futures.
        const sideLabel = side || '--';
        return `<tr>
          <td class="font-semibold text-white">${o.symbol || '--'}</td>
          <td><span class="symbol-chip ${side === 'BUY' ? 'long-chip' : 'short-chip'}">${sideLabel}</span></td>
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
        // BUY/SELL is the order side; it is not equal to LONG/SHORT in futures.
        const sideLabel = side || '--';
        return `<tr>
          <td class="font-semibold text-white">${o.symbol || '--'}</td>
          <td><span class="symbol-chip ${side === 'BUY' ? 'long-chip' : 'short-chip'}">${sideLabel}</span></td>
          <td class="mono text-xs">${o.type || '--'}</td>
          <td class="mono">${formatNum(parseFloat(o.price || 0))}</td>
          <td class="mono">${o.origQty || '--'}</td>
          <td class="mono text-slate-400">${o.executedQty || '0'}</td>
          <td class="mono text-xs text-slate-400">${o.time ? new Date(o.time).toLocaleString() : '--'}</td>
        </tr>`;
      }).join('');
    }
  } catch(e) { console.error('renderOrders', e); }
}

// Collector Status
function renderCollector(data) {
  try {
    if (!data || Object.keys(data).length === 0) return;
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
  } catch(e) { console.error('renderCollector', e); }
}

// Trade Stats
function renderTradeStats(s) {
  try {
    if (!s || Object.keys(s).length === 0) return;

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
  } catch(e) { console.error('renderTradeStats', e); }
}

// Trade History
function renderTradeHistory(trades) {
  try {
    if (!trades) trades = [];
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
      const sigClass = sig === 'LONG' ? 'long-chip' : sig === 'SHORT' ? 'short-chip' : sig === 'CLOSE' ? 'bg-amber-500/15 text-amber-400' : 'bg-white/5 text-slate-400';
      // NOTE: BUY/SELL is not equal to LONG/SHORT in futures (BUY can close a SHORT).
      // Direction is already shown in `signal`.
      const sideDisplay = (t.side || '--');
      const sideClass = t.side === 'BUY' ? 'long-chip' : t.side === 'SELL' ? 'short-chip' : 'bg-white/5 text-slate-400';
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
        <td><span class="symbol-chip ${sideClass}" style="font-size:0.7rem">${sideDisplay}</span></td>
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
  } catch(e) { console.error('renderTradeHistory', e); }
}

// Strategy Decisions + Agent Panel
function renderDecisions(decisions) {
  try {
    if (!decisions) decisions = [];
    const body = document.getElementById('decisionsBody');
    document.getElementById('decisionCountBadge').textContent = decisions.length;

    // ── Agent Panel: populate from latest decision with agent data ──
    const latestAgent = decisions.find(d => d.agent_active_strategy);
    if (latestAgent) {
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
      const reasoning = latestAgent.agent_reasoning || latestAgent.reasoning || '';
      const reasonDiv = document.getElementById('agentReasoning');
      if (reasoning) {
        reasonDiv.style.display = '';
        document.getElementById('agentReasoningText').textContent = reasoning;
      } else {
        reasonDiv.style.display = 'none';
      }
    }

    // ── Decisions table ──
    if (decisions.length > 0) {
      const latest = decisions[0];
      const secAgo = Math.round((Date.now() - parseTS(latest.timestamp)) / 1000);
      document.getElementById('decisionRunning').textContent = secAgo < 120 ? '(last: ' + secAgo + 's ago)' : '(last: ' + (latest.timestamp || '').slice(11) + ')';
    }

    if (!decisions || decisions.length === 0) {
      body.innerHTML = '<tr><td colspan="15" class="text-center text-xs text-slate-500 py-6">No decisions yet — strategy may not be running</td></tr>';
      return;
    }

    body.innerHTML = decisions.map(d => {
      const sig = d.signal || 'HOLD';
      const sigColor = sig === 'LONG' ? 'long-chip' : sig === 'SHORT' ? 'short-chip' : sig === 'CLOSE' ? 'bg-amber-500/15 text-amber-400' : 'bg-white/5 text-slate-400';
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
        '<td class="text-xs text-violet-400/80 max-w-[220px] truncate" title="' + ((d.agent_reasoning || d.reasoning || '').replace(/"/g, '&amp;quot;')) + '">' + (d.agent_reasoning || d.reasoning || '--') + '</td>' +
        '<td class="text-xs text-slate-500 max-w-[150px] truncate" title="' + ((d.note || '').replace(/"/g, '&amp;quot;')) + '">' + (d.note || '') + '</td>' +
      '</tr>';
    }).join('');
  } catch(e) { console.error('renderDecisions', e); }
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
      const sig = trade.signal || (trade.isLong ? 'LONG' : 'SHORT');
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

function renderPerformanceCharts(perfRes, ohlcvData) {
  try {
    if (!perfRes) return;

    const { equity_curve, signals } = perfRes;

    // ══════════════════════════════════════════════════════
    // 1. Price Line + Trade Markers (from OHLCV)
    // ══════════════════════════════════════════════════════
    if (ohlcvData && ohlcvData.length > 0) {
      const priceData = ohlcvData.map(d => ({
        time: tsToSec(d.timestamp),
        value: d.close,
      }));
      priceTradesSeries.setData(priceData);

      const last = ohlcvData[ohlcvData.length - 1];
      const first = ohlcvData[0];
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
        const t = tsToSec(e.timestamp);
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
    // 3. LONG/SHORT/CLOSE Signal Markers (from merged signals)
    // ══════════════════════════════════════════════════════
    tradeMarkersData = [];
    const markers = [];

    if (signals && signals.length > 0) {
      signals.forEach(s => {
        const sig = (s.signal || '').toUpperCase();
        if (sig === 'HOLD' || sig === '' || sig === 'TRAILING_STOP_UPDATE') return;
        if (!s.timestamp || !s.price) return;

        const time = Math.floor(parseTS(s.timestamp) / 60000) * 60; // snap to minute
        const isLong = (sig === 'LONG');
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
            text: (isLong ? 'LONG' : 'SHORT') + ' ' + lev + 'x' + qtyLabel,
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

  } catch(e) { console.error('renderPerformanceCharts', e); }
}

// Refresh All — 仅调两个接口: OHLCV(shared) + performance(session)
async function refreshAll() {
  try {
    await pollSessionStatus();
    const [ohlcvRes, perfRes] = await Promise.all([
      fetch(`${API_BASE}/api/ohlcv/${currentSymbol}?window=${currentWindow}`).then(r => r.ok ? r.json() : null).catch(() => null),
      fetch(`${API_BASE}/api/dashboard/performance?symbol=${currentSymbol}&window=${currentWindow}`, {headers: SESSION_HEADERS}).then(r => r.ok ? r.json() : null).catch(() => null),
    ]);

    const ohlcvData = (ohlcvRes && ohlcvRes.data) ? ohlcvRes.data : [];

    // ── OHLCV K-line chart ──
    if (ohlcvData.length > 0) renderChart(ohlcvData);

    // ── Session data ──
    if (perfRes) {
      renderPositions(perfRes.positions || []);
      renderAccount(perfRes.account || {}, perfRes.balance || []);
      renderOrders(perfRes.orders || [], perfRes.algo_orders || []);
      renderTradeStats(perfRes.trade_stats || {});
      renderTradeHistory(perfRes.trades || []);
      renderDecisions(perfRes.decisions || []);
      renderCollector(perfRes.collector || {});
      renderPerformanceCharts(perfRes, ohlcvData);
      renderFactorAnalysis(perfRes.factor_html || "", perfRes.factor_data);
    }
    setStatusOk();
  } catch(e) {
    console.error('refreshAll', e);
    setStatusError();
  }
}

// Helpers
function formatNum(n) {
  if (n === null || n === undefined || isNaN(n)) return '--';
  if (n === 0) return '0.00';
  const abs = Math.abs(n);
  if (abs >= 1_000_000) return n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  if (abs >= 1) return n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  if (abs >= 0.0001) return n.toFixed(6);
  return n.toExponential(4);
}

// ── Export Functions ──────────────────────────────────

function toggleExportMenu() {
  document.getElementById('exportDropdown').classList.toggle('open');
}
document.addEventListener('click', e => {
  const dd = document.getElementById('exportDropdown');
  if (dd && !dd.contains(e.target)) dd.classList.remove('open');
});

function _canvasToImgMap() {
  const map = new Map();
  document.querySelectorAll('canvas').forEach((c, i) => {
    try {
      const dataUrl = c.toDataURL('image/png');
      map.set(i, { dataUrl, width: c.offsetWidth, height: c.offsetHeight });
    } catch(e) {}
  });
  return map;
}

function downloadHTML() {
  document.getElementById('exportDropdown').classList.remove('open');
  const canvasMap = _canvasToImgMap();
  const clone = document.documentElement.cloneNode(true);

  // Replace canvases with static images
  clone.querySelectorAll('canvas').forEach((c, i) => {
    const info = canvasMap.get(i);
    if (info) {
      const img = document.createElement('img');
      img.src = info.dataUrl;
      img.style.width = info.width + 'px';
      img.style.height = info.height + 'px';
      img.style.display = 'block';
      c.parentNode.replaceChild(img, c);
    }
  });

  // Remove scripts and interactive controls
  clone.querySelectorAll('script').forEach(s => s.remove());
  const controls = clone.querySelector('#sessionControls');
  if (controls) controls.remove();
  const exportDD = clone.querySelector('#exportDropdown');
  if (exportDD) exportDD.remove();
  const tooltip = clone.querySelector('#tradeTooltip');
  if (tooltip) tooltip.remove();

  // Collect computed styles into an inline <style> block for self-contained HTML
  let inlineCSS = '';
  for (const sheet of document.styleSheets) {
    try {
      for (const rule of sheet.cssRules) {
        inlineCSS += rule.cssText + '\n';
      }
    } catch(e) {}
  }

  // Remove existing <style> and CDN script tags, replace with collected CSS
  clone.querySelectorAll('style').forEach(s => s.remove());
  clone.querySelectorAll('link[rel="stylesheet"]').forEach(l => l.remove());
  // Remove Tailwind CDN (won't work offline)
  clone.querySelectorAll('script[src*="tailwindcss"]').forEach(s => s.remove());

  const styleTag = document.createElement('style');
  styleTag.textContent = inlineCSS;
  const head = clone.querySelector('head');
  if (head) head.appendChild(styleTag);

  // Add export timestamp
  const ts = new Date().toLocaleString();
  const banner = document.createElement('div');
  banner.style.cssText = 'text-align:center;padding:12px;font-size:0.75rem;color:#64748b;border-bottom:1px solid rgba(255,255,255,0.06);';
  banner.textContent = 'Dashboard Snapshot — Exported at ' + ts;
  const body = clone.querySelector('body');
  if (body) body.insertBefore(banner, body.firstChild);

  const html = '<!DOCTYPE html>\n' + clone.outerHTML;
  const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  const fname = 'dashboard_' + currentSymbol + '_' + new Date().toISOString().slice(0,16).replace(/[:-]/g,'') + '.html';
  a.href = url; a.download = fname;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function downloadPDF() {
  document.getElementById('exportDropdown').classList.remove('open');

  // Convert canvases to images before printing (canvas content is lost in print)
  const canvasMap = _canvasToImgMap();
  const replacements = [];
  document.querySelectorAll('canvas').forEach((c, i) => {
    const info = canvasMap.get(i);
    if (info) {
      const img = document.createElement('img');
      img.src = info.dataUrl;
      img.style.width = c.offsetWidth + 'px';
      img.style.height = c.offsetHeight + 'px';
      img.style.display = 'block';
      img.className = 'print-chart-img';
      c.parentNode.insertBefore(img, c);
      c.style.display = 'none';
      replacements.push({ canvas: c, img });
    }
  });

  window.print();

  // Restore canvases after print dialog
  setTimeout(() => {
    replacements.forEach(({ canvas, img }) => {
      canvas.style.display = '';
      if (img.parentNode) img.parentNode.removeChild(img);
    });
  }, 1000);
}
</script>
</body>
</html>"""