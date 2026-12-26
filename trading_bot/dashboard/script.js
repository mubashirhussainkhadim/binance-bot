const API = '';
let ws;
let selectedSymbol = null;
let currentTf = '15m';

let pnlChart = null;
let lwMainChart = null;
let lwRsiChart = null;
let lwResizeObserver = null;

let state = {
  health: {},
  positions: [],
  signals: [],
  confirmedSignals: [],
  pairStatus: {},
  stats: {},
  meta: {},
  equityHistory: [],
  tradeLevels: {},
  activeOrders: [],
  memory: {},
  ticker: {},
  coinProfiles: [],
  futuresSnapshot: {},
};

function $(id) { return document.getElementById(id); }

function fmtPrice(val, decimals = 4) {
  if (val === null || val === undefined || isNaN(val)) return '--';
  return '$' + parseFloat(val).toLocaleString(undefined, { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
}

function fmtPriceLevel(v) {
  const n = parseFloat(v);
  if (v == null || v === '' || Number.isNaN(n) || n <= 0) return '—';
  return n.toFixed(n < 1 ? 6 : 2);
}

function resolvedSlTp(symbol, pos) {
  const sym = String(symbol || '').toUpperCase();
  if (isManualPosition(pos)) {
    return { sl: pos?.sl, tp: pos?.tp };
  }
  const tl = state.tradeLevels && state.tradeLevels[sym];
  if (tl) {
    const sl = tl.sl != null ? tl.sl : pos?.sl;
    const tp = tl.tp != null ? tl.tp : pos?.tp;
    return { sl, tp };
  }
  return { sl: pos?.sl, tp: pos?.tp };
}

function isManualPosition(pos) {
  if (!pos) return false;
  const source = String(pos.source || '').toLowerCase();
  if (source.includes('manual')) return true;
  if (pos.is_manual === true || String(pos.is_manual).toLowerCase() === 'true') return true;
  if (pos.is_bot_trade === false || String(pos.is_bot_trade).toLowerCase() === 'false') return true;
  return false;
}

function normalizePosition(pos) {
  const manual = isManualPosition(pos);
  return { ...(pos || {}), is_manual: manual, is_bot_trade: !manual };
}

function fmtPct(val) {
  if (val === null || val === undefined || isNaN(val)) return '--%';
  const v = parseFloat(val);
  if (Math.abs(v) < 1 && v !== 0) {
    return (v >= 0 ? '+' : '') + (v * 100).toFixed(2) + '%';
  }
  return (v >= 0 ? '+' : '') + v.toFixed(2) + '%';
}

function fmtNumber(val, decimals = 2) {
  if (val === null || val === undefined || val === '' || isNaN(Number(val))) return '--';
  return Number(val).toLocaleString(undefined, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

function fmtFundingRate(val) {
  if (val === null || val === undefined || val === '' || isNaN(Number(val))) return '--';
  const v = Number(val) * 100;
  return `${v >= 0 ? '+' : ''}${v.toFixed(4)}%`;
}

function fmtPercentValue(val, decimals = 2) {
  if (val === null || val === undefined || val === '' || isNaN(Number(val))) return '--%';
  const v = Number(val);
  return `${v >= 0 ? '+' : ''}${v.toFixed(decimals)}%`;
}

function fmtCountdown(tsMs) {
  const n = Number(tsMs);
  if (!Number.isFinite(n) || n <= 0) return '--';
  const diff = n - Date.now();
  if (diff <= 0) return 'now';
  const totalMins = Math.floor(diff / 60000);
  const hours = Math.floor(totalMins / 60);
  const mins = totalMins % 60;
  if (hours > 0) return `${hours}h ${mins}m`;
  return `${mins}m`;
}

function escapeHtml(text) {
  if (text == null) return '';
  const d = document.createElement('div');
  d.textContent = String(text);
  return d.innerHTML;
}

function indPill(key, val, valueClass = '') {
  const cls = valueClass ? ` ${valueClass}` : '';
  return `<span class="ind-pill"><span class="ind-k">${key}</span><span class="ind-v${cls}">${val}</span></span>`;
}

function getEmaPeriods() {
  const fast = Number(state.meta?.ema_fast);
  const slow = Number(state.meta?.ema_slow);
  return {
    fast: Number.isFinite(fast) && fast > 0 ? fast : 9,
    slow: Number.isFinite(slow) && slow > 0 ? slow : 21,
  };
}

function renderStrategyLabels() {
  const { fast, slow } = getEmaPeriods();
  if ($('strategy-badge')) {
    $('strategy-badge').textContent = `EMA ${fast}/${slow}`;
  }
  if ($('core-engine-label')) {
    $('core-engine-label').textContent = `EMA CROSSOVER (${fast}/${slow})`;
  }
}

function pairIndicatorPillsHtml(symbol) {
  const s = state.pairStatus[symbol];
  const ind = s?.indicators;
  if (!s || !ind) return '';
  const n = (x, d = 1) =>
    x != null && !isNaN(Number(x)) ? Number(x).toFixed(d) : '—';
  const { fast, slow } = getEmaPeriods();
  
  return [
    indPill('RSI', n(ind.rsi)),
    indPill(`EMA${fast}`, n(ind.ema_fast ?? ind.ema10, 4)),
    indPill(`EMA${slow}`, n(ind.ema_slow ?? ind.ema21 ?? ind.ema25, 4)),
    indPill('Cap', s.market_cap ? (s.market_cap / 1e6).toFixed(0) + 'M' : '>50M', 'ind-trend'),
  ].join('');
}

function nl2brEsc(text) {
  return escapeHtml(text).replace(/\r\n|\r|\n/g, '<br>');
}

function init() {
  initPnlChart();
  connectWS();
  fetchAll();
  setInterval(fetchAll, 10000);
}

function initPnlChart() {
  const ctx = $('pnlChart')?.getContext('2d');
  if (!ctx) return;

  pnlChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: [],
      datasets: [{
        label: 'Portfolio Equity',
        data: [],
        borderColor: '#2962ff',
        backgroundColor: 'rgba(41, 98, 255, 0.1)',
        borderWidth: 2,
        fill: true,
        tension: 0.3,
        pointRadius: 0
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { display: false },
        y: {
          grid: { color: 'rgba(255,255,255,0.05)' },
          ticks: { color: '#848e9c', font: { size: 9 } }
        }
      }
    }
  });
}

function renderPnlChart() {
  if (!pnlChart || !state.equityHistory.length) return;
  const history = state.equityHistory;
  pnlChart.data.labels = history.map(h => h.time || h.ts || '');
  pnlChart.data.datasets[0].data = history.map(h => h.equity);
  pnlChart.update('none');
}

function connectWS() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  ws = new WebSocket(`${proto}//${location.host}/ws`);

  ws.onopen = () => {
    $('ws-status').textContent = 'CONNECTED';
    $('ws-status').className = 'badge badge-blue';
    fetchAll();
  };

  ws.onclose = () => {
    $('ws-status').textContent = 'DISCONNECTED';
    $('ws-status').className = 'badge badge-red';
    setTimeout(connectWS, 3000);
  };

  ws.onmessage = (evt) => {
    try {
      const d = JSON.parse(evt.data);
      if (d.type === 'health_update') renderHealth(d);
      if (d.type === 'signal' || d.type === 'signal_update') handleSignalUpdate(d);
      if (d.type === 'confirmed_signal') handleConfirmedSignalUpdate(d);
      if (d.type === 'pair_status_update') handlePairStatusUpdate(d);
      if (d.type === 'positions_update') handlePositionsUpdate(d);
    } catch(e) { console.error('WS Error:', e); }
  };
}

function handlePositionsUpdate(d) {
  if (d.positions) {
    state.positions = Object.values(d.positions).map(normalizePosition);
    state.positions.forEach(p => {
      if (!state.pairStatus[p.symbol]) state.pairStatus[p.symbol] = { symbol: p.symbol };
      Object.assign(state.pairStatus[p.symbol], {
        ai_decision: p.side === 'BUY' ? 'HOLD' : 'HOLD',
        indicators: p.indicators || {},
        regime: p.regime || 'UNKNOWN',
        ai_confidence_pct: p.ai_conf ? p.ai_conf * 100 : null
      });
    });
    renderPositions();
    if (!selectedSymbol && state.positions.length > 0) {
      selectPair(state.positions[0].symbol);
    } else if (selectedSymbol) {
      renderAIThinkPanel();
      drawPriceChart();
    }
  }
}

function handlePairStatusUpdate(d) {
  if (d.pairs) {
    Object.assign(state.pairStatus, d.pairs);
    renderSidebar();
    updateTicker();
    if (selectedSymbol && d.pairs[selectedSymbol]) {
      renderAIThinkPanel();
      drawPriceChart();
    }
  }
}

async function fetchJson(url) {
  try {
    const r = await fetch(url);
    return r.ok ? await r.json() : null;
  } catch(_) { return null; }
}

function formatSignalModelHint(fullId) {
  const s = (fullId || '').trim();
  if (!s) return 'AI';
  const low = s.toLowerCase();
  if (low.includes('claude-opus-4-7')) return 'Claude Opus 4.7';
  if (low.includes('claude-opus-4-6')) return 'Claude Opus 4.6';
  if (low.includes('claude-sonnet-4-6')) return 'Claude Sonnet 4.6';
  if (low.includes('claude-haiku-4-5')) return 'Claude Haiku 4.5';
  if (low.includes('gpt-oss-120b')) return 'GPT OSS 120B';
  if (low.includes('gpt-oss-20b')) return 'GPT OSS 20B';
  if (low.includes('titan-embed-text-v2')) return 'Titan Embed v2';
  const tail = s.includes('/') ? s.split('/').pop() : s;
  return tail.length > 28 ? tail.slice(0, 26) + '…' : tail;
}

async function fetchAll() {
  const [health, positions, signals, confirmedSignals, status, stats, meta, memory, equity, ticker, coinProfiles] = await Promise.all([
    fetchJson('/api/health'),
    fetchJson('/api/positions'),
    fetchJson('/api/signals'),
    fetchJson('/api/confirmed-signals'),
    fetchJson('/api/pair-status'),
    fetchJson('/api/stats'),
    fetchJson('/api/meta'),
    fetchJson('/api/memory-report'),
    fetchJson('/api/equity-history'),
    fetchJson('/api/ticker'),
    fetchJson('/api/coin-profiles'),
  ]);

  if (health) {
    state.health = health;
    renderHealth(health);
  }

  if (meta) {
    state.meta = meta;
    renderBotModeBadge(meta);
    if ($('ai-think-model')) {
      const provider = meta.ai_provider_label || 'AI';
      const modelId = meta.ai_reasoning_model || meta.ai_signal_eval_model || meta.nim_reasoning_model || meta.nim_signal_eval_model;
      const model = formatSignalModelHint(modelId);
      $('ai-think-model').textContent = model ? `${provider} · ${model}` : provider;
    }
    if ($('ai-model-hint')) {
      const provider = meta.ai_provider_label || 'AI';
      const model = formatSignalModelHint(meta.ai_signal_eval_model || meta.nim_signal_eval_model);
      $('ai-model-hint').textContent = model ? `${provider} · ${model}` : provider;
    }
    renderStrategyLabels();
    renderStats();
  }

  if (positions) {
    if (Array.isArray(positions)) {
      state.positions = positions.map(normalizePosition);
    } else if (positions.positions) {
      state.positions = Object.values(positions.positions).map(normalizePosition);
    } else if (typeof positions === 'object') {
      state.positions = Object.values(positions).map(normalizePosition);
    }
    renderPositions();
  }

  if (signals) {
    state.signals = Array.isArray(signals) ? signals.filter(isDashboardSignal) : [];
    renderSignalFeed();
  }

  if (confirmedSignals) {
    state.confirmedSignals = Array.isArray(confirmedSignals) ? confirmedSignals.filter(isConfirmedSignal) : [];
    renderConfirmedSignalFeed();
  }

  if (status) {
    state.pairStatus = typeof status === 'object' ? status : {};
    renderSidebar();
    updateTicker();
  }

  if (stats) {
    state.stats = typeof stats === 'object' ? stats : {};
    renderStats();
  }

  if (memory) {
    if (memory.performance) {
      state.memory = memory.performance;
    } else if (memory.total !== undefined) {
      state.memory = memory;
    }
    renderStats();
    renderSelfLearnInsights(memory);
  }

  if (equity) {
    if (Array.isArray(equity)) {
      state.equityHistory = equity;
    } else if (equity.points && Array.isArray(equity.points)) {
      state.equityHistory = equity.points;
    }
    renderPnlChart();
  }

  if (ticker) {
    state.ticker = typeof ticker === 'object' ? ticker : {};
    updateTicker();
  }

  if (coinProfiles && coinProfiles.profiles) {
    state.coinProfiles = coinProfiles.profiles;
    renderCoinProfiles();
  }

  if (!selectedSymbol) {
    if (state.positions.length > 0) {
      selectPair(state.positions[0].symbol);
    } else {
      const keys = Object.keys(state.pairStatus);
      if (keys.length > 0) {
        selectPair(keys[0]);
      }
    }
  } else {
    renderAIThinkPanel();
    drawPriceChart();
  }

  refreshFuturesSnapshot();
}

function renderBotModeBadge(meta) {
  const el = $('bot-status');
  if (!el) return;
  const watchOnly = !!meta?.watch_only;
  if (watchOnly) {
    el.textContent = 'SIGNALS ONLY';
    el.className = 'badge badge-yellow';
    el.title = 'Watch-only: signals shown on dashboard, no trades executed';
    return;
  }
  const mode = String(meta?.mode || 'TEST').toUpperCase();
  el.textContent = mode === 'LIVE' ? 'LIVE TRADING' : 'PAPER TEST';
  el.className = 'badge ' + (mode === 'LIVE' ? 'badge-green' : 'badge-blue');
  el.title = mode === 'LIVE' ? 'Bot may execute real trades' : 'Test mode — simulated trades';
}

function renderHealth(d) {
  state.health = d;
  if ($('total-equity')) {
    const eq = d.total_equity || d.equity || d.totalEquity;
    $('total-equity').textContent = eq != null ? fmtPrice(eq, 2) : '--';
  }
  if ($('cash-balance')) {
    const bal = d.balance || d.cash || d.free_balance;
    $('cash-balance').textContent = 'Cash ' + (bal != null ? fmtPrice(bal, 2) : '--');
  }
  if ($('unrealized-pnl')) {
    const upnl = parseFloat(d.unrealized_pnl || d.unrealizedPnl || 0);
    $('unrealized-pnl').textContent = fmtPrice(upnl, 2);
    $('unrealized-pnl').className = 'metric-value ' + (upnl >= 0 ? 'up' : 'dn');
  }
  if ($('daily-pnl')) {
    const dpnl = parseFloat(d.daily_pnl || d.dailyPnl || 0);
    $('daily-pnl').textContent = (dpnl >= 0 ? '+' : '') + '$' + dpnl.toFixed(2);
    $('daily-pnl').className = 'metric-value ' + (dpnl >= 0 ? 'up' : 'dn');
  }
  if ($('position-count')) {
    const livePositionCount = Array.isArray(state.positions) && state.positions.length > 0
      ? state.positions.length
      : (d.open_trades || d.openTrades || 0);
    const maxTrades = Number(state.meta?.max_open_trades || 3);
    $('position-count').textContent = `${livePositionCount}/${maxTrades} positions`;
  }
  if ($('bot-uptime')) {
    const s = d.uptime_s || d.uptime || 0;
    const h = Math.floor(s / 3600).toString().padStart(2, '0');
    const m = Math.floor((s % 3600) / 60).toString().padStart(2, '0');
    const sec = (s % 60).toString().padStart(2, '0');
    $('bot-uptime').textContent = `UP ${h}:${m}:${sec}`;
  }
  if ($('market-regime')) {
    const reg = d.market_regime || d.regime || 'UNKNOWN';
    $('market-regime').textContent = reg;
    $('market-regime').className = 'badge ' + (reg === 'TRENDING' ? 'badge-yellow' : 'badge-blue');
    if ($('market-regime-display')) $('market-regime-display').textContent = reg;
  }
  renderStrategyLabels();

  if ($('risk-per-trade')) {
    const rpt = d.risk_per_trade || state.meta?.risk_per_trade;
    $('risk-per-trade').textContent = rpt != null ? (rpt * 100).toFixed(1) + '%' : '--';
  }
  if ($('risk-sl')) {
    const sl = state.meta?.fixed_stop_loss_pct || 0.02;
    $('risk-sl').textContent = (sl * 100).toFixed(1) + '%';
  }
  if ($('risk-tp')) {
    const tp = state.meta?.fixed_take_profit_pct || 0.04;
    $('risk-tp').textContent = (tp * 100).toFixed(1) + '%';
  }
  
  if ($('risk-max-trades')) {
    $('risk-max-trades').textContent = state.meta?.max_open_trades || 2;
  }
  if ($('risk-daily-limit')) {
    const dll = d.daily_loss_limit ?? state.meta?.daily_loss_limit;
    $('risk-daily-limit').textContent = dll != null && Number(dll) > 0 ? (dll * 100).toFixed(1) + '%' : 'Disabled';
  }
  if ($('risk-scan-freq')) $('risk-scan-freq').textContent = state.meta?.timeframe || '15m';

  const mcap = $('mcap-guard-status');
  if (mcap) {
    const isOk = selectedSymbol ? (state.pairStatus[selectedSymbol]?.market_cap > 50e6) : true;
    mcap.textContent = isOk ? 'PASS (> $50M)' : 'FAILED (< $50M)';
    mcap.style.color = isOk ? 'var(--c-green)' : 'var(--c-red)';
  }

  if (d.trade_levels && typeof d.trade_levels === 'object') {
    state.tradeLevels = d.trade_levels;
  } else if (Number(d.open_trades) === 0) {
    state.tradeLevels = {};
  }

  let ao = Array.isArray(d.active_orders) ? d.active_orders : [];
  if (Number(d.open_trades) === 0) {
    ao = [];
  } else if (!ao.length && d.trade_levels && typeof d.trade_levels === 'object') {
    ao = [];
    for (const [sym, tl] of Object.entries(d.trade_levels)) {
      const side = String(tl.side || 'BUY').toUpperCase();
      const posLabel = side === 'SELL' ? 'SHORT' : 'LONG';
      const sln = tl.sl != null ? Number(tl.sl) : NaN;
      const tpn = tl.tp != null ? Number(tl.tp) : NaN;
      if (sln > 0 && !Number.isNaN(sln)) {
        ao.push({ symbol: sym, role: 'SL', order_type: 'STOP_MARKET', position_side: posLabel, trigger_price: sln });
      }
      if (tpn > 0 && !Number.isNaN(tpn)) {
        ao.push({ symbol: sym, role: 'TP', order_type: 'TAKE_PROFIT_MARKET', position_side: posLabel, trigger_price: tpn });
      }
    }
  }
  state.activeOrders = ao;
  renderActiveOrders();

  if (d.trade_levels != null || d.open_trades != null) {
    renderPositions();
    renderSidebar();
  }
}

function renderActiveOrders() {
  const list = $('active-orders-list');
  const sum = $('orders-summary');
  if (!list) return;
  const rows = state.activeOrders || [];
  if (sum) sum.textContent = rows.length ? `${rows.length} row${rows.length === 1 ? '' : 's'}` : '';
  if (!rows.length) {
    list.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--c-muted);padding:12px;">No SL/TP orders</td></tr>';
    return;
  }
  const fmtTrig = (p) => {
    const n = parseFloat(p);
    if (p == null || p === '' || Number.isNaN(n) || n <= 0) return '—';
    const dPx = !isFinite(n) || n <= 0 ? 4 : n < 0.01 ? 8 : n < 1 ? 6 : n < 100 ? 4 : 2;
    return n.toFixed(dPx);
  };
  list.innerHTML = rows.map((r) => {
    const trig = r.trigger_price != null ? r.trigger_price : r.trigger;
    const roleClass = (r.role || '').toUpperCase() === 'TP' ? 'up' : 'dn';
    return `<tr>
      <td>${r.symbol || '—'}</td>
      <td class="${roleClass}" style="font-weight:600">${r.role || '—'}</td>
      <td style="font-size:10px;color:var(--c-muted)">${r.order_type || '—'}</td>
      <td>${r.position_side || '—'}</td>
      <td style="font-family:var(--font-mono)">${fmtTrig(trig)}</td>
    </tr>`;
  }).join('');
}

function renderPositions() {
  const list = $('positions-list');
  if (!list) return;
  if (!state.positions || state.positions.length === 0) {
    list.innerHTML = '<tr><td colspan="11" style="text-align:center;color:var(--c-muted);padding:20px;">No active positions</td></tr>';
    if ($('pos-summary')) $('pos-summary').textContent = '0 open';
    if ($('position-count')) $('position-count').textContent = '0 positions';
    updateChartSlTpBanner();
    return;
  }

  list.innerHTML = '';
  let totalUpnl = 0;
  state.positions.forEach(p => {
    const pnl = parseFloat(p.pnl !== undefined ? p.pnl : p.unrealized_pnl || 0);
    const pnlPct = parseFloat(p.pnl_pct !== undefined ? p.pnl_pct : p.unrealized_pct || 0);
    const currentPrice = parseFloat(p.price !== undefined ? p.price : p.current_price || 0) || 0;
    const entryPrice = parseFloat(p.entry || 0) || 0;
    const { sl: slRaw, tp: tpRaw } = resolvedSlTp(p.symbol, p);
    const slDisp = fmtPriceLevel(slRaw);
    const tpDisp = fmtPriceLevel(tpRaw);
    totalUpnl += pnl;

    let expPct = parseFloat(p.expected_profit_pct || 0);
    let expUsdt = parseFloat(p.expected_profit_usdt || 0);
    const tpNum = parseFloat(tpRaw);
    if (expPct === 0 && entryPrice > 0 && Number.isFinite(tpNum) && tpNum > 0) {
      if (p.side === 'SELL') {
        expPct = (entryPrice - tpNum) / entryPrice * 100;
        expUsdt = (entryPrice - tpNum) * p.qty;
      } else {
        expPct = (tpNum - entryPrice) / entryPrice * 100;
        expUsdt = (tpNum - entryPrice) * p.qty;
      }
    }

    const isBot = !isManualPosition(p);
    const badgeLabel = isBot ? 'BOT' : 'MANUAL';
    const badgeClass = isBot ? 'badge-blue' : 'badge-yellow';
    const sourceBadge = `<span class="badge ${badgeClass}" style="margin-left: 6px; font-size: 8px; padding: 2px 4px; vertical-align: middle; font-weight: 700; letter-spacing: 0.5px;">${badgeLabel}</span>`;

    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td style="font-weight:600; white-space: nowrap;">${p.symbol}${sourceBadge}</td>
      <td><span class="badge ${p.side==='BUY'?'badge-green':'badge-red'}">${p.side==='BUY'?'LONG':'SHORT'}</span></td>
      <td>${p.qty}</td>
      <td>${entryPrice ? entryPrice.toFixed(entryPrice < 1 ? 6 : 2) : '—'}</td>
      <td>${currentPrice ? currentPrice.toFixed(currentPrice < 1 ? 6 : 2) : '—'}</td>
      <td class="${pnl >= 0 ? 'up' : 'dn'}">${pnl.toFixed(2)} (${fmtPct(pnlPct)})</td>
      <td class="dn" title="Stop loss">${slDisp}</td>
      <td class="up" title="Take profit">${tpDisp}</td>
      <td class="up" style="font-size:10px">${expPct > 0 ? '+' + expPct.toFixed(2) + '%' : '--'}</td>
      <td class="up" style="font-weight:600">${expUsdt > 0 ? '+$' + expUsdt.toFixed(2) : '--'}</td>
      <td><button class="close-btn" onclick="closePosition('${p.symbol}')">CLOSE</button></td>
    `;
    list.appendChild(tr);
  });

  if ($('pos-summary')) $('pos-summary').textContent = `${state.positions.length} open · Unrealized ${fmtPrice(totalUpnl, 2)}`;
  if ($('position-count')) $('position-count').textContent = `${state.positions.length} positions`;
  updateChartSlTpBanner();
}

function renderSidebar() {
  const activeList = $('activePairsList');
  const watchList = $('watchlistList');
  if (!activeList || !watchList) return;

  activeList.innerHTML = '';
  watchList.innerHTML = '';

  const symbols = Object.keys(state.pairStatus).sort();
  symbols.forEach(sym => {
    const s = state.pairStatus[sym];
    if (!s) return;
    const pos = state.positions.find(p => p.symbol === sym);
    
    const item = document.createElement('div');
    item.className = 'sidebar-item' + (selectedSymbol === sym ? ' active' : '');
    item.onclick = () => selectPair(sym);

    if (pos) {
      const upnl = parseFloat(pos.pnl !== undefined ? pos.pnl : pos.unrealized_pnl || 0);
      const { sl: slR, tp: tpR } = resolvedSlTp(sym, pos);
      const slS = fmtPriceLevel(slR);
      const tpS = fmtPriceLevel(tpR);
      const isBot = !isManualPosition(pos);
      const badgeLabel = isBot ? 'BOT' : 'MANUAL';
      const badgeClass = isBot ? 'badge-blue' : 'badge-yellow';
      const sourceBadge = `<span class="badge ${badgeClass}" style="margin-left: 6px; font-size: 7px; padding: 1px 3px; font-weight: 700; display: inline-block; vertical-align: middle;">${badgeLabel}</span>`;
      item.innerHTML = `
        <div>
          <div class="sidebar-sym" style="display: flex; align-items: center; white-space: nowrap;">${sym}${sourceBadge}</div>
          <div style="font-size:9px;color:${pos.side==='BUY'?'var(--c-green)':'var(--c-red)'}">${pos.side==='BUY'?'LONG':'SHORT'} · ${pos.qty} qty</div>
          <div style="font-size:8px;color:var(--c-muted);font-family:var(--font-mono);margin-top:2px"><span class="sl-tag">SL</span> ${slS} · <span class="tp-tag">TP</span> ${tpS}</div>
        </div>
        <div class="sidebar-meta">
          <div class="${upnl >= 0 ? 'up' : 'dn'}">${(upnl >= 0 ? '+' : '') + upnl.toFixed(2)}</div>
          <div>${s.regime || 'UNKNOWN'}</div>
        </div>
      `;
      activeList.appendChild(item);
    } else {
      item.innerHTML = `
        <div>
          <div class="sidebar-sym">${sym}</div>
          <div style="font-size:9px;color:var(--c-muted)">${s.strategy || 'EMA'} · ${s.regime || 'UNKNOWN'}</div>
        </div>
        <div class="sidebar-meta">
          <div class="${s.signal==='BUY'?'up':s.signal==='SELL'?'dn':'neu'}">${s.signal || 'HOLD'}</div>
          <div>RSI ${s.indicators?.rsi?.toFixed(0) || '--'}</div>
        </div>
      `;
      watchList.appendChild(item);
    }
  });
}

function isDashboardSignal(item) {
  return String(item?.type || '').toLowerCase() === 'signal' && !!item?.symbol;
}

function isConfirmedSignal(item) {
  return String(item?.type || '').toLowerCase() === 'confirmed_signal' && !!item?.symbol;
}

function formatAlertConfidence(item) {
  const raw = item.confidence ?? item.indicators?.score;
  const n = Number(raw);
  if (!Number.isFinite(n)) return null;
  return n <= 1 ? `${(n * 100).toFixed(0)}%` : `${n.toFixed(0)}%`;
}

function signalActionLabel(signal) {
  const sig = String(signal || 'HOLD').toUpperCase();
  if (sig === 'SELL' && String(state.meta?.market_type || '').toUpperCase() === 'FUTURES') return 'SHORT';
  return sig;
}

function signalLineClass(line) {
  const t = String(line || '');
  if (/Where to PICK|Plan PICK/i.test(t)) return 'signal-msg-pick';
  if (/Where to SELL|Where to COVER|Plan SELL|Plan COVER/i.test(t)) return 'signal-msg-tp';
  if (/Stop loss|Plan stop loss/i.test(t)) return 'signal-msg-sl';
  if (t.startsWith('Awaiting AI') || t.startsWith('Passed the same') || t.startsWith('Execution skipped')) return 'signal-msg-foot';
  return 'signal-msg-line';
}

function signalMessageLines(item, { confirmed = false } = {}) {
  const raw = String(item?.message || '').trim();
  if (raw.includes('\n')) return raw.split('\n').map((line) => line.trim()).filter(Boolean);
  return formatSignalMessage(item, { confirmed }).lines;
}

function signalMessageClass(item, { confirmed = false } = {}) {
  const sig = String(item?.signal || 'HOLD').toUpperCase();
  if (confirmed || item?.trade_pick_stage === 'confirmed') return 'confirmed';
  return sig === 'BUY' ? 'buy' : sig === 'SELL' ? 'sell' : 'hold';
}

function formatSignalMessage(item, { confirmed = false } = {}) {
  const sig = String(item.signal || 'HOLD').toUpperCase();
  const action = signalActionLabel(sig);
  const sym = String(item.symbol || '—').toUpperCase();
  const ts = item.timestamp || '--:--:--';
  const strategy = item.strategy || 'EMA Crossover';
  const regime = item.regime || 'UNKNOWN';
  const conf = formatAlertConfidence(item);
  const aiConfRaw = item.ai_confidence;
  const aiConf = Number.isFinite(Number(aiConfRaw))
    ? (Number(aiConfRaw) <= 1 ? `${(Number(aiConfRaw) * 100).toFixed(0)}%` : `${Number(aiConfRaw).toFixed(0)}%`)
    : null;
  const rsi = item.indicators?.rsi;
  const score = item.indicators?.score;
  const reason = item.signal_reason || '';
  const aiReason = item.ai_reason || '';
  const watchOnly = !!state.meta?.watch_only;
  const emoji = confirmed
    ? '✅'
    : (sig === 'BUY' ? '🟢' : sig === 'SELL' ? '🔴' : '⚪');

  const lines = confirmed
    ? [`${emoji} CONFIRMED ${action} signal on ${sym}`, `Time: ${ts}`, `Strategy: ${strategy}`, `Market regime: ${regime}`]
    : [`${emoji} ${action} signal on ${sym}`, `Time: ${ts}`, `Strategy: ${strategy}`, `Market regime: ${regime}`];

  const metrics = [];
  if (conf) metrics.push(confirmed ? `Strategy confidence: ${conf}` : `Confidence: ${conf}`);
  if (confirmed && aiConf) metrics.push(`AI confidence: ${aiConf}`);
  if (rsi != null && rsi !== '' && Number.isFinite(Number(rsi))) metrics.push(`RSI: ${Number(rsi).toFixed(1)}`);
  if (!confirmed && score != null && score !== '' && Number.isFinite(Number(score))) metrics.push(`Score: ${Number(score).toFixed(2)}`);
  if (metrics.length) lines.push(metrics.join(' · '));

  if (confirmed && aiReason) lines.push(`AI reason: ${aiReason}`);
  if (!confirmed && reason) lines.push(`Note: ${reason}`);
  if (confirmed) {
    lines.push(watchOnly ? 'Confirmed for review only — no trade will be placed.' : 'AI approved this signal.');
  } else if (watchOnly) {
    lines.push('Awaiting AI confirmation — no trade will be placed.');
  }

  return {
    sig,
    action,
    emoji,
    lines,
    sigClass: confirmed ? 'confirmed' : (sig === 'BUY' ? 'buy' : sig === 'SELL' ? 'sell' : 'hold'),
    headline: `${emoji} ${confirmed ? 'CONFIRMED ' : ''}${action} — ${sym}`,
  };
}

function signalMessageText(item) {
  const raw = String(item?.message || '').trim();
  if (raw) return raw;
  return signalMessageLines(item, { confirmed: item?.trade_pick_stage === 'confirmed' }).join('\n');
}

function appendSignalMessageCard(feed, item, confirmed) {
  const lines = signalMessageLines(item, { confirmed });
  const sigClass = signalMessageClass(item, { confirmed });
  const copyText = signalMessageText(item);
  const row = document.createElement('div');
  row.className = `signal-msg signal-msg-${sigClass}`;
  row.innerHTML = `
    <div class="signal-msg-head">
      <div class="signal-msg-body">
        ${lines.map((line, idx) => {
          const cls = idx === 0 ? 'signal-msg-title' : signalLineClass(line);
          return `<div class="${cls}">${escapeHtml(line)}</div>`;
        }).join('')}
      </div>
      <button type="button" class="signal-copy-btn" title="Copy signal message" aria-label="Copy signal">
        <i class="ti ti-copy"></i>
      </button>
    </div>
  `;
  const btn = row.querySelector('.signal-copy-btn');
  if (btn) {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      copySignalMessage(copyText, btn);
    });
  }
  feed.appendChild(row);
}

async function copySignalMessage(text, btn) {
  const payload = String(text || '').trim();
  if (!payload) return;
  const label = btn?.querySelector('i');
  const setState = (iconClass, title) => {
    if (label) label.className = `ti ${iconClass}`;
    if (btn) {
      btn.title = title;
      btn.classList.toggle('copied', iconClass === 'ti-check');
    }
  };
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(payload);
    } else {
      const ta = document.createElement('textarea');
      ta.value = payload;
      ta.style.position = 'fixed';
      ta.style.left = '-9999px';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
    }
    setState('ti-check', 'Copied!');
    clearTimeout(copySignalMessage._t);
    copySignalMessage._t = setTimeout(() => setState('ti-copy', 'Copy signal message'), 1800);
  } catch (err) {
    console.error('Copy failed:', err);
    setState('ti-alert-circle', 'Copy failed');
    clearTimeout(copySignalMessage._t);
    copySignalMessage._t = setTimeout(() => setState('ti-copy', 'Copy signal message'), 1800);
  }
}

function renderSignalFeed() {
  const feed = $('signal-feed-list');
  if (!feed) return;
  feed.innerHTML = '';

  const items = state.signals.filter(isDashboardSignal).slice(0, 20);
  if (!items.length) {
    feed.innerHTML = '<div class="signal-msg-empty">🐼 Scanning markets.\nTrade candidates appear here only after passing\nthe same hard gates used for live trade picking.</div>';
    if ($('feed-count')) $('feed-count').textContent = '0 messages';
    return;
  }

  items.forEach((item) => appendSignalMessageCard(feed, item, false));

  if ($('feed-count')) {
    $('feed-count').textContent = `${items.length} message${items.length === 1 ? '' : 's'}`;
  }
}

function renderConfirmedSignalFeed() {
  const feed = $('confirmed-signal-feed-list');
  if (!feed) return;
  feed.innerHTML = '';

  const items = state.confirmedSignals.filter(isConfirmedSignal).slice(0, 20);
  if (!items.length) {
    feed.innerHTML = '<div class="signal-msg-empty">No confirmed picks yet.\nShows only when a signal passes every trade-pick rule\n(AI, confidence, streak, spread, slots).</div>';
    if ($('confirmed-feed-count')) $('confirmed-feed-count').textContent = '0 confirmed';
    return;
  }

  items.forEach((item) => appendSignalMessageCard(feed, item, true));

  if ($('confirmed-feed-count')) {
    $('confirmed-feed-count').textContent = `${items.length} confirmed`;
  }
}

function renderStats() {
  const s = state.stats || {};
  if ($('stat-trades')) $('stat-trades').textContent = s.total_trades || 0;
  if ($('stat-winrate')) $('stat-winrate').textContent = (s.win_rate || 0).toFixed(1) + '%';
  if ($('stat-total-pnl')) {
    const pnl = parseFloat(s.total_pnl || 0);
    $('stat-total-pnl').textContent = (pnl >= 0 ? '+' : '') + '$' + pnl.toFixed(2);
    $('stat-total-pnl').className = pnl >= 0 ? 'up' : 'dn';
  }
  const memWins = state.memory?.wins || 0;
  const memLosses = state.memory?.losses || 0;
  if ($('stat-memory')) $('stat-memory').textContent = `${memWins}W / ${memLosses}L`;
  
  if ($('win-rate-display')) $('win-rate-display').textContent = (s.win_rate || 0).toFixed(1) + '%';
}

function renderSelfLearnInsights(data) {
  const container = $('self-learn-insights');
  const countEl = $('learn-rec-count');
  if (!container) return;

  const recs = data?.recommendations || [];
  if (countEl) {
    countEl.textContent = `${recs.length} recs`;
  }

  if (recs.length === 0) {
    container.innerHTML = '<div style="color:var(--c-muted);font-size:11px;padding:10px;">Analyzing trade performance...</div>';
    return;
  }

  container.innerHTML = recs.map(r => {
    const typeClass = `type-${r.type || 'info'}`;
    return `
      <div class="insight-item ${typeClass}">
        <div class="insight-title">${escapeHtml(r.title)}</div>
        <div class="insight-text">${escapeHtml(r.text)}</div>
      </div>
    `;
  }).join('');
}

function updateTicker() {
  const strip = $('tickerStrip');
  if (!strip) return;

  const tickerData = state.ticker || {};
  const pairKeys = Object.keys(state.pairStatus).slice(0, 8);

  if (pairKeys.length === 0 && Object.keys(tickerData).length === 0) {
    strip.innerHTML = '<div class="loading-prices">LOADING PRICES...</div>';
    return;
  }

  strip.innerHTML = '';
  const symbols = pairKeys.length > 0 ? pairKeys : Object.keys(tickerData).slice(0, 8);
  
  symbols.forEach(sym => {
    const s = state.pairStatus[sym] || {};
    const t = tickerData[sym] || {};
    const price = t.price || s.price || 0;
    const change = t.change || s.change || 0;
    
    const item = document.createElement('div');
    item.className = 'ticker-item';
    item.innerHTML = `
      <span class="ticker-sym">${sym.replace('USDT','')}</span>
      <span class="ticker-price">${fmtPrice(price, price < 1 ? 4 : 2)}</span>
      <span class="${change >= 0 ? 'up' : 'dn'}" style="font-size:10px">${change >= 0 ? '▲' : '▼'}</span>
    `;
    strip.appendChild(item);
  });
}

function getSnapshotSymbol() {
  if (selectedSymbol) return selectedSymbol;
  if (Array.isArray(state.positions) && state.positions.length > 0) {
    const first = state.positions[0]?.symbol;
    if (first) return first;
  }
  const pairKeys = Object.keys(state.pairStatus || {});
  return pairKeys[0] || 'BTCUSDT';
}

function renderFuturesSnapshot() {
  const grid = $('futures-snapshot-grid');
  if (!grid) return;

  const snap = state.futuresSnapshot || {};
  const symbol = snap.symbol || getSnapshotSymbol();
  if ($('futures-snapshot-symbol')) {
    $('futures-snapshot-symbol').textContent = symbol || 'BTCUSDT';
  }

  if (snap.supported === false) {
    grid.innerHTML = `
      <div class="risk-cell" style="grid-column:1/-1">
        <div class="risk-key">Snapshot</div>
        <div class="risk-val" style="font-size:11px">${escapeHtml(snap.message || 'Futures snapshot unavailable')}</div>
      </div>
    `;
    return;
  }

  const mark = snap.mark_price;
  const index = snap.index_price;
  const settle = snap.estimated_settle_price;
  const fundingPct = snap.last_funding_rate_pct;
  const nextFunding = fmtCountdown(snap.next_funding_time_ms);
  const oi = snap.open_interest;
  const oiNotional = snap.open_interest_notional;
  const spread = snap.spread_pct;
  const imbalance = snap.order_book_imbalance_pct;
  const fundingClass = fundingPct === null || fundingPct === undefined || fundingPct === '' || Number.isNaN(Number(fundingPct))
    ? 'neu'
    : (Number(fundingPct) >= 0 ? 'up' : 'dn');
  const spreadClass = spread === null || spread === undefined || spread === '' || Number.isNaN(Number(spread))
    ? 'neu'
    : (Math.abs(Number(spread)) <= 0.1 ? 'up' : 'neu');
  const imbalanceClass = imbalance === null || imbalance === undefined || imbalance === '' || Number.isNaN(Number(imbalance))
    ? 'neu'
    : (Number(imbalance) >= 0 ? 'up' : 'dn');

  const cells = [
    { k: 'Mark Price', v: mark != null ? fmtPrice(mark, mark < 1 ? 6 : 2) : '--' },
    { k: 'Index Price', v: index != null ? fmtPrice(index, index < 1 ? 6 : 2) : '--' },
    { k: 'Funding', v: fmtPercentValue(fundingPct, 4), cls: fundingClass },
    { k: 'Next Funding', v: nextFunding, cls: 'neu' },
    { k: 'Open Interest', v: oi != null ? fmtNumber(oi, oi < 1 ? 4 : 2) : '--' },
    { k: 'OI Notional', v: oiNotional != null ? fmtPrice(oiNotional, 2) : '--' },
    { k: 'Spread', v: fmtPercentValue(spread, 4), cls: spreadClass },
    { k: 'Depth Imb.', v: fmtPercentValue(imbalance, 2), cls: imbalanceClass },
  ];

  grid.innerHTML = cells.map(cell => `
    <div class="risk-cell">
      <div class="risk-key">${escapeHtml(cell.k)}</div>
      <div class="risk-val ${cell.cls || ''}">${escapeHtml(cell.v)}</div>
    </div>
  `).join('');

  if ($('futures-snapshot-symbol')) {
    const liveState = snap.cached ? 'cached' : 'live';
    const source = snap.source || 'Binance Futures';
    const titleBits = [source, liveState];
    if (settle != null) titleBits.push(`Estimated settle price: ${settle}`);
    $('futures-snapshot-symbol').title = titleBits.join(' · ');
  }
}

async function refreshFuturesSnapshot() {
  const symbol = getSnapshotSymbol();
  if (!symbol) return;
  const snapshot = await fetchJson(`/api/futures-snapshot?symbol=${encodeURIComponent(symbol)}&depth=10&t=${Date.now()}`);
  if (!snapshot) return;
  const current = getSnapshotSymbol();
  if (snapshot.symbol && snapshot.symbol !== current) return;
  state.futuresSnapshot = snapshot;
  renderFuturesSnapshot();
}

function updateChartSlTpBanner() {
  const el = $('chart-sl-tp');
  if (!el) return;
  if (!selectedSymbol) {
    el.innerHTML = '';
    return;
  }
  const pos = state.positions.find((p) => p.symbol === selectedSymbol);
  if (!pos) {
    el.innerHTML = '';
    return;
  }
  const { sl: slR, tp: tpR } = resolvedSlTp(selectedSymbol, pos);
  const slS = fmtPriceLevel(slR);
  const tpS = fmtPriceLevel(tpR);
  if (slS === '—' && tpS === '—') {
    el.innerHTML = '';
    return;
  }
  el.innerHTML = `<span class="sl-tag">SL</span> ${slS} · <span class="tp-tag">TP</span> ${tpS}`;
}

function selectPair(sym) {
  selectedSymbol = sym;
  renderSidebar();
  renderAIThinkPanel();
  drawPriceChart();
  if ($('futures-snapshot-symbol')) $('futures-snapshot-symbol').textContent = sym || 'BTCUSDT';
  refreshFuturesSnapshot();
  
  if ($('chart-pair-label')) {
    const s = state.pairStatus[sym] || {};
    $('chart-pair-label').textContent = `${sym} · ${currentTf}`;
    if ($('chart-price-val')) $('chart-price-val').textContent = fmtPrice(s.price, s.price < 1 ? 6 : 2);
  }
  updateChartSlTpBanner();
}

function verdictBadgeLabel(verdict, signal) {
  switch (verdict) {
    case 'APPROVE': return 'AGENTS: APPROVE';
    case 'REJECT': return 'AGENTS: REJECT';
    case 'WAIT': return 'AGENTS: WAIT';
    case 'CLOSE': return 'POSITION AI: CLOSE';
    case 'HOLD': return 'POSITION AI: HOLD';
    case 'PENDING': return 'AWAITING AI…';
    default: return 'AWAITING AI…';
  }
}

function renderAIThinkPanel() {
  const container = $('ai-think-container');
  if (!container) return;
  if (!selectedSymbol) {
    container.innerHTML = '<div style="color:var(--c-muted);font-size:11px;padding:10px;">Select a pair to view AI analysis...</div>';
    return;
  }

  try {
    const s = state.pairStatus[selectedSymbol];
    if (!s) {
      container.innerHTML = `<div style="color:var(--c-muted);font-size:11px;padding:10px;">No status data yet for ${selectedSymbol}...</div>`;
      return;
    }

    const indicators = s.indicators || {};
    const rsi = indicators.rsi != null ? indicators.rsi : (s.rsi != null ? s.rsi : null);
    const adx = indicators.adx != null ? indicators.adx : (s.adx != null ? s.adx : null);
    const mfi = indicators.mfi != null ? indicators.mfi : (s.mfi != null ? s.mfi : null);
    const rsiNum = rsi != null && !isNaN(rsi) ? parseFloat(rsi) : null;
    const adxNum = adx != null && !isNaN(adx) ? parseFloat(adx) : null;
    const mfiNum = mfi != null && !isNaN(mfi) ? parseFloat(mfi) : null;

    const verdict = (s.ai_decision || 'PENDING').toString().toUpperCase();
    const acRaw = s.ai_confidence_pct;
    const fromNim = acRaw != null && acRaw !== '' && !Number.isNaN(Number(acRaw));
    
    let confidence = 0;
    if (fromNim) {
      confidence = Math.min(100, Math.max(0, Number(acRaw)));
    } else {
      const score = s.score != null ? s.score : (s.conf != null ? s.conf * 100 : 0);
      confidence = Math.min(100, Math.max(0, score));
    }
    
    const quality = (s.ai_quality || 'MEDIUM').toUpperCase();
    const confAdj = s.ai_confidence_adjustment != null ? parseInt(s.ai_confidence_adjustment) : 0;
    const riskLevel = (s.ai_risk_level || 'MEDIUM').toUpperCase();
    const finalScore = s.final_score != null ? parseFloat(s.final_score) : null;
    
    const qualityColor = quality === 'HIGH' ? 'var(--c-green)' : quality === 'LOW' ? 'var(--c-red)' : 'var(--c-yellow)';
    const riskColor = riskLevel === 'LOW' ? 'var(--c-green)' : riskLevel === 'HIGH' ? 'var(--c-red)' : 'var(--c-yellow)';
    
    const regime = s.regime || 'UNKNOWN';
    const streak = parseInt(s.ai_streak, 10) || 0;
    const chat = Array.isArray(s.agent_chat) ? s.agent_chat : [];

    const color = verdict === 'APPROVE' || verdict === 'HOLD' ? 'var(--c-green)'
      : verdict === 'REJECT' || verdict === 'CLOSE' ? 'var(--c-red)'
      : 'var(--c-yellow)';
    const verdictLabel = verdictBadgeLabel(verdict, s.signal);

    const volPass = true; // Volume Filter OFF
    const sigU = (s.signal || '').toString().toUpperCase();
    let rsiPass = false;
    if (rsiNum != null) {
      if (sigU === 'BUY') rsiPass = rsiNum >= 40 && rsiNum <= 70;
      else if (sigU === 'SELL') rsiPass = rsiNum >= 75;
      else rsiPass = true;
    }
    if (verdict === 'APPROVE' || verdict === 'CLOSE') rsiPass = true;
    const streakReq = state.meta?.ai_approve_streak_required || 1;
    const streakPass = true; // Simplified for EMA strategy
    const aiDone = verdict !== 'PENDING' && verdict !== '';

    const nimTranscript = chat.length > 0;

    const chatHtml = chat.length
      ? `<div class="agent-thread scrollbar-thin">${chat.map((m) => `
          <div class="agent-msg">
            <div class="agent-msg-name">${escapeHtml(m.agent || 'Agent')}</div>
            <div class="agent-msg-body">${nl2brEsc(m.content || '')}</div>
          </div>`).join('')}
        </div>`
      : `<div class="reasoning-box">${escapeHtml(
          s.reasoning || `No AI transcript yet for ${selectedSymbol}. After gates pass and the next AI run completes, the analysis appears here.`,
        )}</div>`;

    const rsiCell = rsiNum != null ? renderIndCell('RSI', rsiNum, 30, 70) : renderIndPending('RSI');
    const adxCell = adxNum != null ? renderIndCell('ADX', adxNum, 20, 40) : renderIndPending('ADX');
    const mfiCell = mfiNum != null ? renderIndCell('MFI', mfiNum, 20, 80) : renderIndPending('MFI');
    const streakCell = renderStreakCell(streak);

    container.innerHTML = `
      <div class="think-card">
        <div style="display:flex;justify-content:space-between;align-items:flex-start">
          <div>
            <div style="font-size:14px;font-weight:700">${selectedSymbol}</div>
            <div class="think-meta">${escapeHtml(s.strategy || '')} · ${escapeHtml(regime)}</div>
          </div>
          <div class="badge" style="background:${color}22;color:${color};border:1px solid ${color}44">${verdictLabel}</div>
        </div>
        
        <div class="indicators-grid">
          ${rsiCell}
          ${adxCell}
          ${mfiCell}
          ${streakCell}
        </div>

        <div class="quality-row">
          <div class="quality-badge" style="border-color:${qualityColor}44;background:${qualityColor}11">
            <span class="quality-label" style="color:var(--c-muted)">Quality</span>
            <span class="quality-value" style="color:${qualityColor};font-weight:700">${quality}</span>
          </div>
          <div class="quality-badge" style="border-color:${riskColor}44;background:${riskColor}11">
            <span class="quality-label" style="color:var(--c-muted)">Risk</span>
            <span class="quality-value" style="color:${riskColor};font-weight:700">${riskLevel}</span>
          </div>
          ${confAdj !== 0 ? `
          <div class="quality-badge" style="border-color:var(--c-blue)44;background:var(--c-blue)11">
            <span class="quality-label" style="color:var(--c-muted)">Adj</span>
            <span class="quality-value" style="color:var(--c-blue);font-weight:700">${confAdj > 0 ? '+' : ''}${confAdj}</span>
          </div>
          ` : ''}
        </div>

        <div class="consensus-box">
          <div class="agent-tag ${nimTranscript ? 'active' : ''}"><i class="ti ti-robot"></i> AI Validator</div>
          ${finalScore !== null ? `
          <div class="fusion-score">
            <span style="font-size:9px;color:var(--c-muted)">FUSION</span>
            <span style="font-weight:700;color:var(--c-green)">${(finalScore * 100).toFixed(0)}%</span>
          </div>
          ` : ''}
        </div>

        ${chatHtml}

        <div class="gating-pipeline">
          <div class="gate-step" style="opacity:0.4">
            <div class="gate-dot pass">OFF</div>
            <div class="gate-label">Vol</div>
          </div>
          <div class="gate-step">
            <div class="gate-dot ${rsiPass?'pass':'fail'}">${rsiPass?'✓':'×'}</div>
            <div class="gate-label">RSI band</div>
          </div>
          <div class="gate-step">
            <div class="gate-dot pass">✓</div>
            <div class="gate-label">MCap</div>
          </div>
          <div class="gate-step">
            <div class="gate-dot ${aiDone?'pass':verdict==='REJECT'?'fail':'pending'}">${aiDone && verdict !== 'REJECT' ? '✓' : verdict==='REJECT' ? '×' : '…'}</div>
            <div class="gate-label">AI</div>
          </div>
        </div>

        <div class="conf-row">
          <span style="color:var(--c-muted)">Model confidence (0–100)</span>
          <div class="conf-bar"><div class="conf-fill" style="width:${confidence}%;background:${color}"></div></div>
          <span style="font-weight:700;color:${color}">${confidence.toFixed(0)}%</span>
        </div>
      </div>
    `;
    
    if ($('ai-confidence')) $('ai-confidence').textContent = confidence.toFixed(0) + '%';
  } catch (err) {
    console.error('AI Think Panel Render Error:', err);
    container.innerHTML = `<div style="color:var(--c-red);font-size:11px;padding:10px;">Render Error: ${err.message}</div>`;
  }
}

function renderIndPending(label) {
  return `
    <div class="ind-cell">
      <div class="ind-label">${label}</div>
      <div class="ind-value" style="color:var(--c-muted)">—</div>
      <div class="think-bar"><div class="think-fill" style="width:0%"></div></div>
    </div>
  `;
}

function renderStreakCell(streak) {
  const n = parseInt(streak, 10) || 0;
  const req = state.meta?.ai_approve_streak_required || 2;
  const pass = n >= req;
  const pct = Math.min(100, (n / req) * 100);
  const color = pass ? 'var(--c-green)' : 'var(--c-yellow)';
  return `
    <div class="ind-cell">
      <div class="ind-label">Streak</div>
      <div class="ind-value">${n}<span style="font-size:9px;color:var(--c-muted)"> / ${req}</span></div>
      <div class="think-bar"><div class="think-fill" style="width:${pct}%;background:${color}"></div></div>
    </div>
  `;
}

function renderIndCell(label, val, low, high, suffix = '') {
  const v = parseFloat(val || 0);
  const status = v < low ? 'dn' : v > high ? 'up' : 'neu';
  const pct = Math.min(100, Math.max(0, label === 'ADX' ? (v / 50) * 100 : v));
  const color = status === 'up' ? 'var(--c-green)' : status === 'dn' ? 'var(--c-red)' : 'var(--c-yellow)';
  
  return `
    <div class="ind-cell">
      <div class="ind-label">${label}</div>
      <div class="ind-value">${v.toFixed(1)}${suffix}</div>
      <div class="think-bar"><div class="think-fill" style="width:${pct}%;background:${color}"></div></div>
    </div>
  `;
}

function computeEMA(closes, period) {
  const n = closes.length;
  const out = new Array(n).fill(null);
  if (n < period) return out;
  let sum = 0;
  for (let i = 0; i < period; i++) sum += closes[i];
  let ema = sum / period;
  out[period - 1] = ema;
  const k = 2 / (period + 1);
  for (let i = period; i < n; i++) {
    ema = closes[i] * k + ema * (1 - k);
    out[i] = ema;
  }
  return out;
}

function computeRSI(closes, period) {
  const n = closes.length;
  const out = new Array(n).fill(null);
  if (n <= period) return out;
  let gains = 0;
  let losses = 0;
  for (let i = 1; i <= period; i++) {
    const diff = closes[i] - closes[i - 1];
    if (diff >= 0) gains += diff;
    else losses -= diff;
  }
  let avgG = gains / period;
  let avgL = losses / period;
  let rs = avgL === 0 ? 100 : avgG / avgL;
  out[period] = 100 - 100 / (1 + rs);
  for (let i = period + 1; i < n; i++) {
    const diff = closes[i] - closes[i - 1];
    const g = diff > 0 ? diff : 0;
    const l = diff < 0 ? -diff : 0;
    avgG = (avgG * (period - 1) + g) / period;
    avgL = (avgL * (period - 1) + l) / period;
    rs = avgL === 0 ? 100 : avgG / avgL;
    out[i] = 100 - 100 / (1 + rs);
  }
  return out;
}

function disposeLwCharts() {
  if (lwResizeObserver) {
    lwResizeObserver.disconnect();
    lwResizeObserver = null;
  }
  if (lwMainChart) {
    lwMainChart.remove();
    lwMainChart = null;
  }
  if (lwRsiChart) {
    lwRsiChart.remove();
    lwRsiChart = null;
  }
}

function bindVisibleRangeSync(chartA, chartB) {
  let suppress = false;
  const a2b = (tr) => {
    if (suppress || !tr || tr.from == null || tr.to == null) return;
    suppress = true;
    try {
      chartB.timeScale().setVisibleRange(tr);
    } catch (_) { /* ignore */ }
    suppress = false;
  };
  const b2a = (tr) => {
    if (suppress || !tr || tr.from == null || tr.to == null) return;
    suppress = true;
    try {
      chartA.timeScale().setVisibleRange(tr);
    } catch (_) { /* ignore */ }
    suppress = false;
  };
  chartA.timeScale().subscribeVisibleTimeRangeChange(a2b);
  chartB.timeScale().subscribeVisibleTimeRangeChange(b2a);
}

function lwChartTheme() {
  return {
    layout: {
      background: { type: 'solid', color: '#0d1117' },
      textColor: '#848e9c',
    },
    grid: {
      vertLines: { color: 'rgba(255,255,255,0.06)' },
      horzLines: { color: 'rgba(255,255,255,0.06)' },
    },
    crosshair: {
      mode: typeof LightweightCharts !== 'undefined' && LightweightCharts.CrosshairMode
        ? LightweightCharts.CrosshairMode.Normal
        : 0,
    },
    timeScale: {
      borderColor: 'rgba(255,255,255,0.12)',
      timeVisible: true,
      secondsVisible: false,
    },
    rightPriceScale: { borderColor: 'rgba(255,255,255,0.12)' },
  };
}

async function drawPriceChart() {
  if (!selectedSymbol) return;

  const LWC = typeof LightweightCharts !== 'undefined' ? LightweightCharts : null;
  const mainEl = $('trading-chart');
  const rsiEl = $('rsi-chart');
  const wrap = $('chartWrap');
  const rsiWrap = $('rsiChartWrap');
  
  if (!mainEl || !wrap) return;

  if (!LWC) {
    mainEl.innerHTML = '<div style="color:var(--c-red);padding:20px;text-align:center;">Chart Library Error: LightweightCharts not loaded. Check internet connection.</div>';
    return;
  }

  mainEl.innerHTML = '<div style="color:var(--c-muted);padding:20px;text-align:center;">Loading chart data...</div>';

  const data = await fetchJson(
    `/api/klines?symbol=${encodeURIComponent(selectedSymbol)}&interval=${encodeURIComponent(currentTf)}&limit=180`,
  );
  
  if (!data || !Array.isArray(data.klines) || data.klines.length < 5) {
    mainEl.innerHTML = `<div style="color:var(--c-muted);padding:20px;text-align:center;">No kline data available for ${selectedSymbol} (${currentTf})</div>`;
    const indRowEarly = $('indicators-list');
    if (indRowEarly) {
      const extra = pairIndicatorPillsHtml(selectedSymbol);
      indRowEarly.innerHTML =
        extra ||
        '<span style="color:var(--c-muted);font-size:10px;">No indicator row (no klines)</span>';
    }
    return;
  }

  if (!rsiEl) return;

  disposeLwCharts();

  const klines = data.klines;
  const times = klines.map((k) => Math.floor(Number(k[0]) / 1000));
  const opens = klines.map((k) => parseFloat(k[1]));
  const highs = klines.map((k) => parseFloat(k[2]));
  const lows = klines.map((k) => parseFloat(k[3]));
  const closes = klines.map((k) => parseFloat(k[4]));
  const vols = klines.map((k) => parseFloat(k[5]));

  const candleData = klines.map((k, i) => ({
    time: times[i],
    open: opens[i],
    high: highs[i],
    low: lows[i],
    close: closes[i],
  }));

  const volumeData = klines.map((k, i) => {
    const up = closes[i] >= opens[i];
    return {
      time: times[i],
      value: vols[i],
      color: up ? 'rgba(14, 203, 129, 0.45)' : 'rgba(246, 70, 93, 0.45)',
    };
  });

  const { fast: emaFastPeriod, slow: emaSlowPeriod } = getEmaPeriods();
  const emaFast = computeEMA(closes, emaFastPeriod);
  const emaSlow = computeEMA(closes, emaSlowPeriod);
  const rsi14 = computeRSI(closes, 14);

  const emaFastData = [];
  const emaSlowData = [];
  const rsiData = [];
  for (let i = 0; i < times.length; i++) {
    if (emaFast[i] != null) emaFastData.push({ time: times[i], value: emaFast[i] });
    if (emaSlow[i] != null) emaSlowData.push({ time: times[i], value: emaSlow[i] });
    if (rsi14[i] != null) rsiData.push({ time: times[i], value: rsi14[i] });
  }

  const w = Math.max(wrap.clientWidth || wrap.offsetWidth || 400, 200);
  const h = Math.max(wrap.clientHeight || wrap.offsetHeight || 220, 180);

  lwMainChart = LWC.createChart(mainEl, {
    width: w,
    height: h,
    ...lwChartTheme(),
  });

  const candleSeries = lwMainChart.addCandlestickSeries({
    upColor: '#0ECB81',
    downColor: '#F6465D',
    borderUpColor: '#0ECB81',
    borderDownColor: '#F6465D',
    wickUpColor: '#0ECB81',
    wickDownColor: '#F6465D',
  });
  candleSeries.setData(candleData);

  const volSeries = lwMainChart.addHistogramSeries({
    priceFormat: { type: 'volume' },
    priceScaleId: '',
    scaleMargins: { top: 0.82, bottom: 0 },
  });
  volSeries.priceScale().applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
  volSeries.setData(volumeData);

  const emaFastSeries = lwMainChart.addLineSeries({
    color: '#F0B90B',
    lineWidth: 1,
    title: `EMA ${emaFastPeriod}`,
  });
  emaFastSeries.setData(emaFastData);

  const emaSlowSeries = lwMainChart.addLineSeries({
    color: '#B48EAD',
    lineWidth: 1,
    title: `EMA ${emaSlowPeriod}`,
  });
  emaSlowSeries.setData(emaSlowData);

  const rsiH = Math.max((rsiWrap && rsiWrap.clientHeight) || 72, 56);
  lwRsiChart = LWC.createChart(rsiEl, {
    width: w,
    height: rsiH,
    ...lwChartTheme(),
  });

  const rsiSeries = lwRsiChart.addLineSeries({
    color: '#848e9c',
    lineWidth: 1,
  });
  rsiSeries.setData(rsiData);
  rsiSeries.createPriceLine({
    price: 70,
    color: 'rgba(255,255,255,0.2)',
    lineWidth: 1,
    lineStyle: 2,
    axisLabelVisible: true,
    title: '70',
  });
  rsiSeries.createPriceLine({
    price: 30,
    color: 'rgba(255,255,255,0.2)',
    lineWidth: 1,
    lineStyle: 2,
    axisLabelVisible: true,
    title: '30',
  });
  lwRsiChart.applyOptions({
    rightPriceScale: {
      borderColor: 'rgba(255,255,255,0.12)',
      scaleMargins: { top: 0.1, bottom: 0.1 },
    },
  });

  bindVisibleRangeSync(lwMainChart, lwRsiChart);
  lwMainChart.timeScale().fitContent();
  lwRsiChart.timeScale().fitContent();

  if (typeof ResizeObserver !== 'undefined') {
    lwResizeObserver = new ResizeObserver(() => {
      const nw = Math.max(wrap.clientWidth || 200, 200);
      const nh = Math.max(wrap.clientHeight || 180, 180);
      const nrh = Math.max(rsiWrap ? rsiWrap.clientHeight : 72, 56);
      if (lwMainChart) lwMainChart.applyOptions({ width: nw, height: nh });
      if (lwRsiChart) lwRsiChart.applyOptions({ width: nw, height: nrh });
    });
    lwResizeObserver.observe(wrap);
    if (rsiWrap) lwResizeObserver.observe(rsiWrap);
  }

  const last = klines.length - 1;
  const o = opens[last];
  const hi = highs[last];
  const lo = lows[last];
  const c = closes[last];
  const chg = klines.length > 1 ? ((c - opens[0]) / opens[0]) * 100 : 0;
  const elChg = $('chart-price-change');
  if (elChg) {
    elChg.textContent = (chg >= 0 ? '+' : '') + chg.toFixed(2) + '%';
    elChg.className = chg >= 0 ? 'up' : 'dn';
    elChg.style.fontSize = '11px';
  }

  const indRow = $('indicators-list');
  if (indRow) {
    const eFast = emaFast[last];
    const eSlow = emaSlow[last];
    const rsiL = rsi14[last];
    const dPx =
      !isFinite(c) || c <= 0 ? 4 : c < 0.01 ? 8 : c < 1 ? 6 : c < 100 ? 4 : 2;
    const fmtPx = (x) => (x != null && !isNaN(x) ? x.toFixed(dPx) : '—');
    const fmtRsi = (x) => (x != null && !isNaN(x) ? x.toFixed(1) : '—');
    const scanPills = pairIndicatorPillsHtml(selectedSymbol);
    indRow.innerHTML = `
      ${indPill('O', fmtPx(o))}
      ${indPill('H', fmtPx(hi))}
      ${indPill('L', fmtPx(lo))}
      ${indPill('C', fmtPx(c))}
      ${indPill(`EMA${emaFastPeriod}`, fmtPx(eFast))}
      ${indPill(`EMA${emaSlowPeriod}`, fmtPx(eSlow))}
      ${indPill('RSI14', fmtRsi(rsiL))}
      ${scanPills}
    `;
  }
}

function setTf(btn, tf) {
  currentTf = tf;
  document.querySelectorAll('.tf-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  selectPair(selectedSymbol);
}

async function closePosition(symbol) {
  if (!confirm(`Close position for ${symbol}?`)) return;
  const res = await fetch('/api/positions/close', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ symbol: String(symbol || '').toUpperCase().trim() }),
  });
  let data = {};
  try {
    data = await res.json();
  } catch (_) { /* non-JSON */ }
  if (res.ok && data.status === 'ok') {
    fetchAll();
    return;
  }
  const msg = data.message || data.detail || `HTTP ${res.status}`;
  alert(`Close position failed: ${msg}`);
}

function handleSignalUpdate(d) {
  if (!isDashboardSignal(d)) return;
  const key = `${d.timestamp}|${d.symbol}|${d.signal}|${d.message}`;
  if (state.signals.some((x) => `${x.timestamp}|${x.symbol}|${x.signal}|${x.message}` === key)) return;

  state.signals.unshift(d);
  if (state.signals.length > 50) state.signals.pop();
  renderSignalFeed();

  const sig = String(d.signal || '').toUpperCase();
  if (sig === 'BUY' || sig === 'SELL') flashSignalToast(d, { confirmed: false });

  if (selectedSymbol === d.symbol) {
    state.pairStatus[d.symbol] = { ...state.pairStatus[d.symbol], ...d };
    renderAIThinkPanel();
  }
}

function handleConfirmedSignalUpdate(d) {
  if (!isConfirmedSignal(d)) return;
  const key = `${d.timestamp}|${d.symbol}|${d.signal}|${d.message}|${d.ai_reason}`;
  if (state.confirmedSignals.some((x) => `${x.timestamp}|${x.symbol}|${x.signal}|${x.message}|${x.ai_reason}` === key)) return;

  state.confirmedSignals.unshift(d);
  if (state.confirmedSignals.length > 50) state.confirmedSignals.pop();
  renderConfirmedSignalFeed();

  const sig = String(d.signal || '').toUpperCase();
  if (sig === 'BUY' || sig === 'SELL') flashSignalToast(d, { confirmed: true });
}

function flashSignalToast(n, { confirmed = false } = {}) {
  let toast = document.getElementById('signal-toast');
  if (!toast) {
    toast = document.createElement('div');
    toast.id = 'signal-toast';
    document.body.appendChild(toast);
  }
  const lines = signalMessageLines(n, { confirmed });
  const sigClass = signalMessageClass(n, { confirmed });
  toast.className = `signal-toast signal-toast-${sigClass}`;
  toast.innerHTML = lines.slice(0, 4).map((line, idx) => {
    const cls = idx === 0 ? 'toast-title' : 'toast-sub';
    return `<div class="${cls}">${escapeHtml(line)}</div>`;
  }).join('');
  toast.classList.add('show');
  clearTimeout(flashSignalToast._t);
  flashSignalToast._t = setTimeout(() => toast.classList.remove('show'), 5000);
}

let selectedCoinProfile = null;
let currentCoinTab = 'list';

function showCoinTab(tab) {
  currentCoinTab = tab;
  document.querySelectorAll('.cp-tab').forEach(b => b.classList.remove('active'));
  event.target.classList.add('active');
  $('coin-profile-list').style.display = tab === 'list' ? 'block' : 'none';
  $('coin-profile-detail').style.display = tab === 'detail' ? 'block' : 'none';
  if (tab === 'detail' && !selectedCoinProfile) {
    $('coin-profile-detail').innerHTML = '<div style="color:var(--c-muted);font-size:11px;padding:10px;">Select a coin from the list first</div>';
  }
}

function renderCoinProfiles() {
  const profiles = state.coinProfiles || [];
  const countEl = $('coin-profile-count');
  if (countEl) countEl.textContent = profiles.length + ' coin' + (profiles.length !== 1 ? 's' : '');

  if (profiles.length === 0) {
    $('coin-profile-list').innerHTML = '<div style="color:var(--c-muted);font-size:11px;padding:10px;">No coin profiles yet — trade some first!</div>';
    return;
  }

  const sorted = [...profiles].sort((a, b) => {
    const pnlA = parseFloat(a.total_pnl || 0);
    const pnlB = parseFloat(b.total_pnl || 0);
    return pnlB - pnlA;
  });

  $('coin-profile-list').innerHTML = sorted.map(p => {
    const wr = parseFloat(p.win_rate || 0);
    const pnl = parseFloat(p.total_pnl || 0);
    const trades = parseInt(p.total_trades || 0);
    const personality = (p.personality || 'unknown').split(',')[0];
    const sel = selectedCoinProfile && selectedCoinProfile.symbol === p.symbol ? ' selected' : '';
    const pnlCls = pnl >= 0 ? 'up' : 'dn';
    const wrCls = wr >= 60 ? 'up' : wr >= 45 ? 'neu' : 'dn';
    return `<div class="cp-item${sel}" onclick="selectCoinProfile('${p.symbol}')">
      <div class="cp-item-header">
        <span class="cp-sym">${p.symbol.replace('USDT', '')}</span>
        ${personality !== 'unknown' ? `<span class="cp-personality">${escapeHtml(personality)}</span>` : ''}
      </div>
      <div class="cp-stats">
        <div><div class="cp-stat-label">Trades</div><div class="cp-stat-val">${trades}</div></div>
        <div><div class="cp-stat-label">Win Rate</div><div class="cp-stat-val ${wrCls}">${wr.toFixed(1)}%</div></div>
        <div><div class="cp-stat-label">PnL</div><div class="cp-stat-val ${pnlCls}">${pnl >= 0 ? '+' : ''}$${pnl.toFixed(0)}</div></div>
      </div>
    </div>`;
  }).join('');
}

function selectCoinProfile(symbol) {
  const profile = (state.coinProfiles || []).find(p => p.symbol === symbol);
  if (!profile) return;
  selectedCoinProfile = profile;

  renderCoinProfiles();

  if (currentCoinTab !== 'detail') {
    showCoinTab('detail');
    document.querySelectorAll('.cp-tab').forEach(b => {
      b.classList.toggle('active', b.textContent.trim() === 'Detail');
    });
  }

  renderCoinProfileDetail(profile);
}

function renderCoinProfileDetail(p) {
  const wr = parseFloat(p.win_rate || 0);
  const pnl = parseFloat(p.total_pnl || 0);
  const avgPnl = parseFloat(p.avg_pnl || 0);
  const avgWin = parseFloat(p.avg_win || 0);
  const avgLoss = parseFloat(p.avg_loss || 0);
  const trades = parseInt(p.total_trades || 0);
  const wins = parseInt(p.wins || 0);
  const losses = parseInt(p.losses || 0);
  const bestStrat = p.best_strategy || '—';
  const bestRegime = p.best_regime || '—';
  const avgRsi = parseFloat(p.avg_rsi_at_entry || 50);
  const personalities = (p.personality || 'unknown').split(',').filter(x => x && x !== 'unknown');
  const streakWins = parseInt(p.consecutive_wins || 0);
  const streakLosses = parseInt(p.consecutive_losses || 0);
  const maxWins = parseInt(p.max_consecutive_wins || 0);
  const maxLosses = parseInt(p.max_consecutive_losses || 0);
  const trendingWr = parseFloat(p.trending_wr || 0);
  const rangingWr = parseFloat(p.ranging_wr || 0);
  const highVolWr = parseFloat(p.high_vol_wr || 0);
  const notes = p.trade_notes || '';

  const pnlCls = pnl >= 0 ? 'up' : 'dn';
  const wrCls = wr >= 60 ? 'up' : wr >= 45 ? 'neu' : 'dn';

  const regimeBars = [
    { label: 'Trending', wr: trendingWr },
    { label: 'Ranging', wr: rangingWr },
    { label: 'High Vol', wr: highVolWr },
  ].filter(r => r.wr > 0).map(r => {
    const cls = r.wr >= 60 ? 'up' : r.wr >= 45 ? 'neu' : 'dn';
    const color = r.wr >= 60 ? 'var(--c-green)' : r.wr >= 45 ? 'var(--c-yellow)' : 'var(--c-red)';
    return `<div class="cp-regime-row">
      <span class="cp-regime-label">${r.label}</span>
      <div class="cp-regime-bar-bg"><div class="cp-regime-bar-fill" style="width:${r.wr}%;background:${color}"></div></div>
      <span class="cp-regime-val ${cls}">${r.wr.toFixed(0)}%</span>
    </div>`;
  }).join('');

  const streakHtml = streakWins >= 3
    ? `<span class="cp-streak-badge hot">🔥 ${streakWins} win streak</span>`
    : streakLosses >= 3
    ? `<span class="cp-streak-badge cold">⚠️ ${streakLosses} loss streak</span>`
    : '';

  const personalityTags = personalities.length > 0
    ? personalities.map(t => `<span class="cp-personality" style="margin-right:4px">${escapeHtml(t)}</span>`).join('')
    : '<span style="color:var(--c-muted);font-size:10px">Not enough data</span>';

  $('coin-profile-detail').innerHTML = `
    <button class="cp-back-btn" onclick="showCoinTab('list');document.querySelectorAll('.cp-tab').forEach(b=>b.classList.toggle('active',b.textContent.trim()==='List'))">← Back to List</button>
    <div class="cp-detail-card">
      <div class="cp-detail-header">
        <div>
          <div class="cp-detail-sym">${p.symbol}</div>
          <div style="font-size:10px;color:var(--c-muted);margin-top:2px">${trades} trades · ${wins}W / ${losses}L</div>
        </div>
        <div style="text-align:right">
          <div class="metric-value ${pnlCls}" style="font-size:18px">${pnl >= 0 ? '+' : ''}$${pnl.toFixed(2)}</div>
          <div class="${wrCls}" style="font-size:11px;font-weight:600">${wr.toFixed(1)}% win rate</div>
        </div>
      </div>

      ${streakHtml ? `<div style="margin-bottom:10px">${streakHtml}</div>` : ''}

      <div class="cp-detail-section">
        <div class="cp-detail-section-title">Personality</div>
        <div style="display:flex;flex-wrap:wrap;gap:4px">${personalityTags}</div>
      </div>

      <div class="cp-detail-section">
        <div class="cp-detail-section-title">Performance</div>
        <div class="cp-detail-grid">
          <div class="cp-detail-cell">
            <div class="cp-detail-cell-label">Avg PnL</div>
            <div class="cp-detail-cell-val ${avgPnl >= 0 ? 'up' : 'dn'}">${avgPnl >= 0 ? '+' : ''}$${avgPnl.toFixed(2)}</div>
          </div>
          <div class="cp-detail-cell">
            <div class="cp-detail-cell-label">Avg Win</div>
            <div class="cp-detail-cell-val up">+$${avgWin.toFixed(2)}</div>
          </div>
          <div class="cp-detail-cell">
            <div class="cp-detail-cell-label">Avg Loss</div>
            <div class="cp-detail-cell-val dn">-$${Math.abs(avgLoss).toFixed(2)}</div>
          </div>
          <div class="cp-detail-cell">
            <div class="cp-detail-cell-label">Best Strategy</div>
            <div class="cp-detail-cell-val" style="color:var(--c-blue)">${escapeHtml(bestStrat)}</div>
          </div>
          <div class="cp-detail-cell">
            <div class="cp-detail-cell-label">Best Regime</div>
            <div class="cp-detail-cell-val" style="color:var(--c-yellow)">${escapeHtml(bestRegime)}</div>
          </div>
          <div class="cp-detail-cell">
            <div class="cp-detail-cell-label">Avg Entry RSI</div>
            <div class="cp-detail-cell-val">${avgRsi.toFixed(1)}</div>
          </div>
          <div class="cp-detail-cell">
            <div class="cp-detail-cell-label">Max Win Streak</div>
            <div class="cp-detail-cell-val up">${maxWins}</div>
          </div>
          <div class="cp-detail-cell">
            <div class="cp-detail-cell-label">Max Loss Streak</div>
            <div class="cp-detail-cell-val dn">${maxLosses}</div>
          </div>
        </div>
      </div>

      ${regimeBars ? `<div class="cp-detail-section">
        <div class="cp-detail-section-title">Regime Performance</div>
        <div class="cp-regime-bars">${regimeBars}</div>
      </div>` : ''}

      ${notes ? `<div class="cp-detail-section">
        <div class="cp-detail-section-title">Notes</div>
        <div class="cp-notes">${escapeHtml(notes)}</div>
      </div>` : ''}
    </div>
  `;
}

window.onload = init;
