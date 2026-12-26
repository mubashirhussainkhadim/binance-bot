const FINANCE_STATE = {
  meta: {},
  stats: {},
  safeguards: {},
  ticker: {},
  equity: [],
};

const FINANCE_IDS = {
  summaryStats: 'summaryStats',
  tickerGrid: 'tickerGrid',
  equitySparkline: 'equitySparkline',
  equityValue: 'equityValue',
  dailyPnl: 'dailyPnl',
  syncStamp: 'syncStamp',
  botSnapshot: 'botSnapshot',
};

function $(id) {
  return document.getElementById(id);
}

function safeText(value) {
  if (value === null || value === undefined) return '';
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function toNumber(value, fallback = 0) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function formatMoney(value, fractionDigits = 2) {
  const n = toNumber(value, 0);
  return '$' + n.toLocaleString(undefined, {
    minimumFractionDigits: fractionDigits,
    maximumFractionDigits: fractionDigits,
  });
}

function formatCompactMoney(value) {
  const n = toNumber(value, 0);
  const abs = Math.abs(n);
  const sign = n < 0 ? '-' : '';
  if (abs >= 1_000_000_000) return `${sign}$${(abs / 1_000_000_000).toFixed(2)}B`;
  if (abs >= 1_000_000) return `${sign}$${(abs / 1_000_000).toFixed(2)}M`;
  if (abs >= 1_000) return `${sign}$${(abs / 1_000).toFixed(1)}K`;
  return `${sign}$${abs.toFixed(2)}`;
}

function formatPrice(value) {
  const n = toNumber(value, NaN);
  if (!Number.isFinite(n)) return '--';
  const fractionDigits = n >= 100 ? 2 : n >= 1 ? 4 : 6;
  return n.toLocaleString(undefined, {
    minimumFractionDigits: fractionDigits,
    maximumFractionDigits: fractionDigits,
  });
}

function formatPct(value) {
  const n = toNumber(value, NaN);
  if (!Number.isFinite(n)) return '--';
  const sign = n > 0 ? '+' : '';
  return `${sign}${n.toFixed(2)}%`;
}

function getEmaStack() {
  const fast = toNumber(FINANCE_STATE.meta?.ema_fast, 9);
  const slow = toNumber(FINANCE_STATE.meta?.ema_slow, 21);
  return `${fast}/${slow}`;
}

function activePairsCount() {
  return Object.keys(FINANCE_STATE.ticker || {}).length;
}

async function fetchJson(path, fallback) {
  try {
    const res = await fetch(path, { cache: 'no-store' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    return fallback;
  }
}

function summaryCards() {
  const stats = FINANCE_STATE.stats || {};
  const safeguards = FINANCE_STATE.safeguards || {};
  const meta = FINANCE_STATE.meta || {};
  const cards = [
    { label: 'EMA stack', value: `EMA ${getEmaStack()}`, sub: 'Primary trend engine' },
    { label: 'Timeframe', value: meta.timeframe || '15m', sub: `${meta.market_type || 'LIVE'} market` },
    { label: 'Open trades', value: String(toNumber(stats.active_trades, 0)), sub: 'Current exposure' },
    { label: 'Win rate', value: stats.win_rate == null ? '--' : `${toNumber(stats.win_rate, 0).toFixed(1)}%`, sub: 'Closed trades' },
    { label: 'Pairs tracked', value: String(activePairsCount() || toNumber(stats.signal_count, 0)), sub: 'Live ticker feed' },
    { label: 'Risk / trade', value: `${toNumber(safeguards.risk_per_trade_pct ?? meta.risk_per_trade * 100, 2).toFixed(2)}%`, sub: 'Sizing discipline' },
  ];

  const el = $(FINANCE_IDS.summaryStats);
  if (!el) return;
  el.innerHTML = cards.map(card => `
    <article class="stat-card">
      <span class="stat-label">${safeText(card.label)}</span>
      <div class="stat-value">${safeText(card.value)}</div>
      <div class="stat-sub">${safeText(card.sub)}</div>
    </article>
  `).join('');
}

function renderTickerGrid() {
  const el = $(FINANCE_IDS.tickerGrid);
  if (!el) return;

  const entries = Object.entries(FINANCE_STATE.ticker || {});
  entries.sort((a, b) => Math.abs(toNumber(b[1]?.change, 0)) - Math.abs(toNumber(a[1]?.change, 0)));

  if (!entries.length) {
    el.innerHTML = '<div class="ticker-card"><span class="ticker-symbol">No live tickers yet</span><span class="ticker-price">--</span><span class="ticker-change">Waiting for the exchange feed</span></div>';
    return;
  }

  el.innerHTML = entries.slice(0, 8).map(([symbol, data]) => {
    const change = toNumber(data?.change, 0);
    const trendClass = change >= 0 ? 'up' : 'down';
    const changeSign = change >= 0 ? '+' : '';
    return `
      <article class="ticker-card ${trendClass}">
        <span class="ticker-symbol">${safeText(symbol)}</span>
        <span class="ticker-price">${safeText(formatPrice(data?.price))}</span>
        <span class="ticker-change ${trendClass}">${changeSign}${change.toFixed(2)}%</span>
      </article>
    `;
  }).join('');
}

function renderSnapshot() {
  const el = $(FINANCE_IDS.botSnapshot);
  if (!el) return;

  const stats = FINANCE_STATE.stats || {};
  const safeguards = FINANCE_STATE.safeguards || {};
  const meta = FINANCE_STATE.meta || {};
  const cards = [
    { k: 'Bot', v: meta.bot_name || 'PeacePanda', s: meta.mode || 'LIVE' },
    { k: 'Market', v: meta.market_type || 'FUTURES', s: meta.futures_position_mode || 'HEDGE' },
    { k: 'EMA', v: `EMA ${getEmaStack()}`, s: 'Trend crossover engine' },
    { k: 'Balance', v: formatCompactMoney(stats.balance), s: 'Reported equity' },
    { k: 'Daily PnL', v: formatMoney(stats.daily_pnl || 0), s: 'Today' },
    { k: 'Total trades', v: String(toNumber(stats.total_trades, 0)), s: 'Closed history' },
    { k: 'Profit factor', v: stats.profit_factor == null ? '--' : toNumber(stats.profit_factor, 0).toFixed(2), s: 'Closed trades only' },
    { k: 'Sharpe', v: stats.sharpe_ratio == null ? '--' : toNumber(stats.sharpe_ratio, 0).toFixed(2), s: 'Simplified score' },
    { k: 'Order floor', v: formatMoney(safeguards.min_order_notional_usdt || meta.min_order_notional_usdt || 0), s: 'Minimum notional' },
    { k: 'Order ceiling', v: formatMoney(safeguards.max_order_notional_usdt || meta.max_order_notional_usdt || 0), s: 'Maximum notional' },
    { k: 'Market regime', v: stats.regime || 'UNKNOWN', s: 'Latest signal state' },
    { k: 'Signal feed', v: String(toNumber(stats.signal_count, 0)), s: 'Recent alerts' },
  ];

  el.innerHTML = cards.map(card => `
    <article class="snapshot-item">
      <span class="snapshot-k">${safeText(card.k)}</span>
      <span class="snapshot-v">${safeText(card.v)}</span>
      <span class="snapshot-s">${safeText(card.s)}</span>
    </article>
  `).join('');
}

function renderEquityPanel() {
  const equityCanvas = $(FINANCE_IDS.equitySparkline);
  if (!equityCanvas) return;

  const points = Array.isArray(FINANCE_STATE.equity) ? FINANCE_STATE.equity : [];
  const values = points
    .map(point => toNumber(point?.equity, NaN))
    .filter(value => Number.isFinite(value));

  const currentEquity = values.length ? values[values.length - 1] : toNumber(FINANCE_STATE.stats?.balance, 0);
  const dailyPnl = toNumber(FINANCE_STATE.stats?.daily_pnl, 0);
  const syncStamp = $(FINANCE_IDS.syncStamp);
  const equityValue = $(FINANCE_IDS.equityValue);
  const dailyPnlEl = $(FINANCE_IDS.dailyPnl);

  if (equityValue) {
    equityValue.textContent = formatCompactMoney(currentEquity);
  }
  if (dailyPnlEl) {
    dailyPnlEl.textContent = `Daily PnL ${formatMoney(dailyPnl)} • ${FINANCE_STATE.stats?.active_trades || 0} open trades`;
  }
  if (syncStamp) {
    syncStamp.textContent = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  }

  const ctx = equityCanvas.getContext('2d');
  if (!ctx) return;

  const dpr = window.devicePixelRatio || 1;
  const rect = equityCanvas.getBoundingClientRect();
  const width = Math.max(320, rect.width || 0);
  const height = Math.max(190, rect.height || 0);
  equityCanvas.width = Math.round(width * dpr);
  equityCanvas.height = Math.round(height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  // Background grid
  ctx.strokeStyle = 'rgba(255,255,255,0.05)';
  ctx.lineWidth = 1;
  for (let x = 0; x < width; x += 72) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }
  for (let y = 0; y < height; y += 42) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }

  if (!values.length) {
    values.push(toNumber(FINANCE_STATE.stats?.balance, 0) || 1);
  }

  const min = Math.min(...values);
  const max = Math.max(...values);
  const spread = Math.max(max - min, 1);
  const padX = 20;
  const padY = 18;
  const plotWidth = width - padX * 2;
  const plotHeight = height - padY * 2;

  const colorStart = '#65f6c7';
  const colorEnd = '#79b7ff';
  const grad = ctx.createLinearGradient(0, 0, width, 0);
  grad.addColorStop(0, colorStart);
  grad.addColorStop(1, colorEnd);

  ctx.lineWidth = 2.5;
  ctx.strokeStyle = grad;
  ctx.shadowColor = 'rgba(121, 183, 255, 0.24)';
  ctx.shadowBlur = 14;
  ctx.beginPath();

  values.forEach((value, index) => {
    const x = padX + (values.length === 1 ? 0 : (index / (values.length - 1)) * plotWidth);
    const y = padY + (1 - (value - min) / spread) * plotHeight;
    if (index === 0) {
      ctx.moveTo(x, y);
    } else {
      ctx.lineTo(x, y);
    }
  });
  ctx.stroke();
  ctx.shadowBlur = 0;

  const fill = ctx.createLinearGradient(0, 0, 0, height);
  fill.addColorStop(0, 'rgba(101, 246, 199, 0.24)');
  fill.addColorStop(1, 'rgba(101, 246, 199, 0)');
  ctx.lineTo(padX + plotWidth, height - padY);
  ctx.lineTo(padX, height - padY);
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();

  const last = values[values.length - 1];
  const lastX = padX + plotWidth;
  const lastY = padY + (1 - (last - min) / spread) * plotHeight;
  ctx.beginPath();
  ctx.arc(lastX, lastY, 4.5, 0, Math.PI * 2);
  ctx.fillStyle = '#ffffff';
  ctx.fill();
  ctx.beginPath();
  ctx.arc(lastX, lastY, 2.4, 0, Math.PI * 2);
  ctx.fillStyle = colorEnd;
  ctx.fill();
}

function updatePage() {
  summaryCards();
  renderTickerGrid();
  renderEquityPanel();
  renderSnapshot();
}

async function refreshFinanceData() {
  const [meta, stats, safeguards, ticker, equity] = await Promise.all([
    fetchJson('/api/meta', {}),
    fetchJson('/api/stats', {}),
    fetchJson('/api/safeguards', {}),
    fetchJson('/api/ticker', {}),
    fetchJson('/api/equity-history', []),
  ]);

  FINANCE_STATE.meta = meta || {};
  FINANCE_STATE.stats = stats || {};
  FINANCE_STATE.safeguards = safeguards || {};
  FINANCE_STATE.ticker = ticker || {};
  FINANCE_STATE.equity = Array.isArray(equity) ? equity : (equity?.points || []);

  updatePage();
}

function boot() {
  refreshFinanceData();
  setInterval(refreshFinanceData, 15000);
  window.addEventListener('resize', () => renderEquityPanel());
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', boot);
} else {
  boot();
}
