const { createApp, ref, computed, onMounted, onBeforeUnmount } = Vue;

const fmtUsd = (n) => {
  const v = Number(n || 0);
  return `$${v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
};

const isManualPosition = (pos) => {
  if (!pos) return false;
  const source = String(pos.source || "").toLowerCase();
  if (source.includes("manual")) return true;
  if (pos.is_manual === true || String(pos.is_manual).toLowerCase() === "true") return true;
  if (pos.is_bot_trade === false || String(pos.is_bot_trade).toLowerCase() === "false") return true;
  return false;
};

const normalizePosition = (pos) => {
  const manual = isManualPosition(pos);
  return { ...(pos || {}), is_manual: manual, is_bot_trade: !manual };
};

createApp({
  setup() {
    const meta = ref({});
    const health = ref({});
    const stats = ref({});
    const positions = ref({});
    const pairs = ref({});
    const signals = ref([]);
    const notifications = ref([]);
    const connected = ref(false);
    let ws = null;
    const timers = [];

    const marketType = computed(() => String(meta.value.market_type || "SPOT").toUpperCase());
    const holdingsLabel = computed(() => (marketType.value === "FUTURES" ? "Futures Holdings" : "Holdings"));
    const holdingsValue = computed(() => {
      if (marketType.value === "FUTURES") return Number(health.value.futures_holdings ?? health.value.in_positions ?? 0);
      return Number(health.value.in_positions ?? 0);
    });

    const activeTab = ref("dashboard");
    const memReport = ref({});

    const sortedPairs = computed(() => {
      const arr = Object.values(pairs.value || {});
      return arr.sort((a, b) => {
        const sa = a.signal === "HOLD" ? 0 : 1;
        const sb = b.signal === "HOLD" ? 0 : 1;
        if (sa !== sb) return sb - sa;
        return String(b.ts || "").localeCompare(String(a.ts || ""));
      });
    });

    const positionsArr = computed(() => Object.values(positions.value || {}).map(normalizePosition));

    async function j(url) {
      const r = await fetch(url);
      if (!r.ok) return null;
      return r.json();
    }

    async function refreshAll() {
      const [m, h, s, p, pr, sg, nf, mr] = await Promise.all([
        j("/api/meta"),
        j("/api/health"),
        j("/api/stats"),
        j("/api/positions"),
        j("/api/pair-status"),
        j("/api/signals"),
        j("/api/notifications"),
        j("/api/memory-report"),
      ]);
      if (m) meta.value = m;
      if (h) health.value = h;
      if (s) stats.value = s;
      if (p) positions.value = p;
      if (pr) pairs.value = pr;
      if (mr) memReport.value = mr;
      if (sg) signals.value = sg.slice(0, 30);
      if (nf) notifications.value = nf.slice(0, 50);
    }

    function connectWs() {
      const proto = location.protocol === "https:" ? "wss:" : "ws:";
      ws = new WebSocket(`${proto}//${location.host}/ws`);
      ws.onopen = () => (connected.value = true);
      ws.onclose = () => {
        connected.value = false;
        setTimeout(connectWs, 2500);
      };
      ws.onmessage = (e) => {
        try {
          const d = JSON.parse(e.data);
          if (d.type === "positions_update") positions.value = d.positions || {};
          else if (d.type === "pair_status_update") pairs.value = d.pairs || {};
          else if (d.type === "health_update") health.value = d || {};
          else notifications.value = [d, ...notifications.value].slice(0, 50);
        } catch (_) {}
      };
    }

    async function toggleMode() {
      const next = meta.value.mode === "live" ? "TEST" : "LIVE";
      if (!confirm(`Switch to ${next} mode? (Bot will need restart for some components)`)) return;
      const r = await fetch("/api/toggle-mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: next }),
      });
      if (r.ok) {
        const d = await r.json();
        if (d.status === "ok") {
          meta.value.mode = d.mode.toLowerCase();
          alert(`Mode changed to ${d.mode}. Please restart the bot to apply full changes.`);
        }
      }
    }

    async function toggleMarket() {
      const next = marketType.value === "SPOT" ? "FUTURES" : "SPOT";
      if (!confirm(`Switch to ${next} market? (Requires restart)`)) return;
      const r = await fetch("/api/toggle-market", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ market: next }),
      });
      if (r.ok) {
        const d = await r.json();
        if (d.status === "ok") {
          meta.value.market_type = d.market;
          alert(`Market changed to ${d.market}. Please restart the bot.`);
        }
      }
    }

    onMounted(() => {
      refreshAll();
      connectWs();
      timers.push(setInterval(refreshAll, 10_000));
      timers.push(setInterval(() => j("/api/positions").then((p) => p && (positions.value = p)), 5_000));
    });

    onBeforeUnmount(() => {
      timers.forEach(clearInterval);
      if (ws) ws.close();
    });

    return {
      activeTab,
      meta,
      health,
      stats,
      positionsArr,
      sortedPairs,
      signals,
      notifications,
      memReport,
      connected,
      marketType,
      holdingsLabel,
      holdingsValue,
      fmtUsd,
      toggleMode,
      toggleMarket,
    };
  },
  template: `
    <div class="wrap">
      <div class="bar">
        <div><strong>🐼 {{ meta.bot_name || 'PeacePanda' }}</strong></div>
        <div class="chips">
          <button class="chip btn-toggle" @click="toggleMode">Mode: {{ (meta.mode || 'TEST').toUpperCase() }}</button>
          <button class="chip btn-toggle" @click="toggleMarket">Market: {{ marketType }}</button>
          <span class="chip" :class="connected ? 'green' : 'red'">{{ connected ? 'Connected' : 'Disconnected' }}</span>
        </div>
      </div>

      <div class="tabs">
        <button class="tab" :class="{ active: activeTab === 'dashboard' }" @click="activeTab = 'dashboard'">Dashboard</button>
        <button class="tab" :class="{ active: activeTab === 'settings' }" @click="activeTab = 'settings'">Configuration</button>
      </div>

      <div v-if="activeTab === 'dashboard'">
        <div class="grid">
          <div class="panel kpi"><div class="label">Total Assets</div><div class="val">{{ fmtUsd(health.total_equity || stats.balance || 0) }}</div></div>
          <div class="panel kpi"><div class="label">Cash</div><div class="val">{{ fmtUsd(health.balance || 0) }}</div></div>
          <div class="panel kpi"><div class="label">{{ holdingsLabel }}</div><div class="val">{{ fmtUsd(holdingsValue) }}</div></div>
          <div class="panel kpi"><div class="label">Win Rate</div><div class="val">{{ stats.win_rate || '—' }}%</div></div>
        </div>

        <div class="stack">
          <div class="panel">
            <h3>Market Opportunities</h3>
            <table>
              <thead><tr><th>Symbol</th><th>Signal</th><th>Regime</th><th>RSI</th><th>Price</th></tr></thead>
              <tbody>
                <tr v-if="!sortedPairs.length"><td colspan="5" class="muted">Scanning...</td></tr>
                <tr v-for="p in sortedPairs" :key="p.symbol">
                  <td>{{ p.symbol }}</td>
                  <td><span class="pill" :class="p.signal === 'BUY' ? 'pill-buy' : (p.signal === 'SELL' ? 'pill-sell' : 'pill-hold')">{{ p.signal }}</span></td>
                  <td>{{ p.regime }}</td>
                  <td>{{ p.rsi }}</td>
                  <td>{{ fmtUsd(p.price) }}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div class="panel">
            <h3>Active Positions</h3>
            <table>
              <thead><tr><th>Symbol</th><th>Side</th><th>Entry</th><th>SL</th><th>TP</th><th>PnL</th></tr></thead>
              <tbody>
                <tr v-if="!positionsArr.length"><td colspan="6" class="muted">No positions.</td></tr>
                <tr v-for="p in positionsArr" :key="p.symbol">
                  <td>
                    {{ p.symbol }}
                    <span class="chip" :style="{
                      marginLeft: '6px',
                      fontSize: '8px',
                      padding: '2px 4px',
                      background: p.is_manual ? 'rgba(255,183,7,0.15)' : 'rgba(41,98,255,0.15)',
                      color: p.is_manual ? '#ffb707' : '#4162ff',
                      border: p.is_manual ? '1px solid rgba(255,183,7,0.3)' : '1px solid rgba(41,98,255,0.3)'
                    }">
                      {{ p.is_manual ? 'MANUAL' : 'BOT' }}
                    </span>
                  </td>
                  <td>{{ (p.side || 'BUY') === 'SELL' ? 'SHORT' : 'LONG' }}</td>
                  <td>{{ fmtUsd(p.entry) }}</td>
                  <td>{{ p.sl != null && p.sl > 0 ? fmtUsd(p.sl) : '—' }}</td>
                  <td>{{ p.tp != null && p.tp > 0 ? fmtUsd(p.tp) : '—' }}</td>
                  <td :class="Number(p.unrealized_pnl) >= 0 ? 'green' : 'red'">{{ fmtUsd(p.unrealized_pnl) }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

        <div v-if="activeTab === 'settings'" class="settings-view">
          <div class="stack">
          <div class="panel">
            <h3>{{ meta.ai_provider_label || 'AI' }} Configuration</h3>
            <table class="settings-table">
              <tr><td>Provider</td><td class="code">{{ meta.ai_provider_label || 'AI' }}</td></tr>
              <tr><td>Reasoning Model</td><td class="code">{{ meta.ai_reasoning_model || meta.nim_reasoning_model }}</td></tr>
              <tr><td>Signal eval model</td><td class="code">{{ meta.ai_signal_eval_model || meta.nim_signal_eval_model }}</td></tr>
              <tr><td>Fast Model</td><td class="code">{{ meta.ai_fast_model || meta.nim_fast_model }}</td></tr>
              <tr><td>Timeframe</td><td>{{ meta.timeframe }}</td></tr>
              <tr><td>Max Slots</td><td>{{ meta.max_open_trades }}</td></tr>
            </table>
          </div>
          <div class="panel">
            <h3>Risk Safeguards</h3>
            <table class="settings-table">
              <tr><td>Risk per Trade</td><td>{{ (meta.risk_per_trade * 100).toFixed(1) }}%</td></tr>
              <tr><td>Daily Loss Limit</td><td>{{ Number(meta.daily_loss_limit) > 0 ? (meta.daily_loss_limit * 100).toFixed(1) + '%' : 'Disabled' }}</td></tr>
              <tr><td>Futures Leverage</td><td>{{ meta.futures_leverage }}x</td></tr>
              <tr><td>Margin Type</td><td>{{ meta.futures_margin_type }}</td></tr>
            </table>
          </div>
        </div>

        <div class="panel" style="margin-top: 20px;">
          <h3>AI Self-Improvement Report</h3>
          <div v-if="memReport.performance">
            <div class="grid" style="grid-template-columns: repeat(4, 1fr); margin-bottom: 20px;">
              <div class="panel kpi"><div class="label">Total Trades</div><div class="val">{{ memReport.performance.total }}</div></div>
              <div class="panel kpi"><div class="label">Wins</div><div class="val green">{{ memReport.performance.wins }}</div></div>
              <div class="panel kpi"><div class="label">Losses</div><div class="val red">{{ memReport.performance.losses }}</div></div>
              <div class="panel kpi"><div class="label">Net PnL</div><div class="val" :class="memReport.performance.total_pnl >= 0 ? 'green' : 'red'">{{ fmtUsd(memReport.performance.total_pnl) }}</div></div>
            </div>
          </div>
          <div v-else class="muted">No self-improvement data available yet.</div>
        </div>
      </div>

      <div class="stack" v-if="activeTab === 'dashboard'">
        <div class="panel">
          <h3>Signals Feed</h3>
          <div class="feed">
            <div class="feed-item" v-for="(s, i) in signals" :key="i">{{ s.timestamp }} - {{ s.message }}</div>
          </div>
        </div>
        <div class="panel">
          <h3>System Logs</h3>
          <div class="feed">
            <div class="feed-item" v-for="(n, i) in notifications" :key="i">{{ n.timestamp }} - {{ n.message }}</div>
          </div>
        </div>
      </div>

      <div class="footer">
        {{ meta.bot_name }} · {{ marketType }} · {{ (meta.mode || '').toUpperCase() }}
      </div>
    </div>
  `,
}).mount("#app");
