// Belfius ReBel — Minimal Novice-First UI Controller (Production v2.5)
// Single source of truth: every visible card is rendered exclusively from live backend payloads.

const appState = {
  view: 'plan',
  riskProfile: 'MODERATE',
  mode: 'MANDATE',
  simMode: 'PRACTICE_LIVE',
  tradingDate: null,
  availableDates: [],
  payload: null,
  universeStats: [],
  ledgerHistory: [],
  adviseSlots: [],
  chartInstance: null,
};

const fmtEur = (n) => `€${Number(n || 0).toLocaleString('en-IE', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
const fmtPct = (n, showSign = false) => {
  const v = Number(n || 0);
  return `${showSign && v > 0 ? '+' : ''}${v.toFixed(2)}%`;
};

function showToast(msg, type = 'info') {
  const box = document.getElementById('toast-box');
  const styles = {
    success: 'bg-emerald-50 border-emerald-200 text-emerald-900',
    error: 'bg-rose-50 border-rose-200 text-rose-900',
    info: 'bg-white border-slate-200 text-slate-800',
  };
  box.className = `fixed bottom-5 right-5 z-50 max-w-sm px-4 py-3 rounded-xl shadow-lg text-xs font-medium border ${styles[type] || styles.info}`;
  box.textContent = msg;
  box.classList.remove('hidden');
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => box.classList.add('hidden'), 3800);
}

function setLoading(isLoading) {
  document.getElementById('loading-bar').classList.toggle('hidden', !isLoading);
}

function switchView(viewName) {
  appState.view = viewName;
  ['plan', 'portfolio', 'insights'].forEach((v) => {
    document.getElementById(`view-${v}`).classList.toggle('hidden', v !== viewName);
    const btn = document.getElementById(`nav-${v}`);
    btn.className = v === viewName
      ? 'px-3.5 py-1.5 rounded-lg bg-white text-slate-900 shadow-sm transition'
      : 'px-3.5 py-1.5 rounded-lg text-slate-600 hover:text-slate-900 transition';
  });
  if (viewName === 'portfolio') {
    loadLedgerHistory();
    loadHitlJournal();
    renderEquityChart();
  } else if (viewName === 'insights' && appState.universeStats.length === 0) {
    loadUniverseStats();
  }
}

function toggleDemoDrawer() {
  const drawer = document.getElementById('demo-drawer');
  const backdrop = document.getElementById('demo-drawer-backdrop');
  const isClosed = drawer.classList.contains('translate-x-full');
  drawer.classList.toggle('translate-x-full', !isClosed);
  backdrop.classList.toggle('hidden', !isClosed);
}

function selectProfile(profile) {
  appState.riskProfile = profile;
  ['CONSERVATIVE', 'MODERATE', 'AGGRESSIVE'].forEach((p) => {
    const el = document.getElementById(`prof-${p}`);
    el.className = p === profile
      ? 'px-3 py-1.5 rounded-lg bg-white text-slate-900 shadow-sm transition'
      : 'px-3 py-1.5 rounded-lg text-slate-600 hover:text-slate-900 transition';
  });
  refreshPlan();
}

async function initApp() {
  try {
    const res = await fetch('/api/simulation/state');
    if (res.ok) {
      const sim = await res.json();
      appState.tradingDate = sim.current_trading_date;
      appState.riskProfile = (sim.risk_profile || 'MODERATE').toUpperCase();
      appState.simMode = sim.mode || 'PRACTICE_LIVE';
      appState.availableDates = sim.available_dates || [];

      const dateSel = document.getElementById('ctrl-date');
      dateSel.innerHTML = appState.availableDates.slice(-45).reverse()
        .map((d) => `<option value="${d}" ${d === appState.tradingDate ? 'selected' : ''}>${d}</option>`).join('');
      document.getElementById('ctrl-sim-mode').value = appState.simMode;
      ['CONSERVATIVE', 'MODERATE', 'AGGRESSIVE'].forEach((p) => {
        const el = document.getElementById(`prof-${p}`);
        el.className = p === appState.riskProfile
          ? 'px-3 py-1.5 rounded-lg bg-white text-slate-900 shadow-sm transition'
          : 'px-3 py-1.5 rounded-lg text-slate-600 hover:text-slate-900 transition';
      });
    }
  } catch (e) {
    console.error('Init state fetch warning:', e);
  }
  await refreshPlan();
  loadUniverseStats();
}

async function refreshPlan(customOrders = null) {
  setLoading(true);
  try {
    const prefText = document.getElementById('user-pref-input').value.trim();
    const body = {
      trading_date: appState.tradingDate,
      risk_profile: appState.riskProfile,
      mode: customOrders ? 'ADVISE' : 'MANDATE',
      user_arguments: prefText || null,
      custom_orders: customOrders || null,
    };
    const res = await fetch('/api/rebalance', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!res.ok) throw new Error(await res.text());
    appState.payload = await res.json();
    appState.tradingDate = appState.payload.trading_date;
    renderApp();
  } catch (err) {
    showToast(`Could not update plan: ${err.message}`, 'error');
  } finally {
    setLoading(false);
  }
}

// SINGLE ATOMIC RENDER FUNCTION (Zero desynchronized cards)
function renderApp() {
  const d = appState.payload;
  if (!d) return;
  const re = d.risk_evaluation || {};
  const mb = d.macro_briefing || {};
  const lim = d.profile_limits || {};
  const pc = d.portfolio_chart || {};

  // Header subtitle
  document.getElementById('header-session-sub').textContent = `Session ${d.trading_date} · Prices from ${d.as_of_date} close`;

  // Hero 1: Value & Cash
  document.getElementById('hero-nav').textContent = fmtEur(d.nav);
  document.getElementById('hero-cash').textContent = `Cash available: ${fmtEur(d.cash_eur)}`;

  // Hero 2: Return vs World
  const retVal = Number(pc.current_return_pct || 0);
  const retEl = document.getElementById('hero-return');
  retEl.textContent = fmtPct(retVal, true);
  retEl.className = `text-2xl font-bold mt-1 tnum ${retVal >= 0 ? 'text-emerald-600' : 'text-rose-600'}`;
  document.getElementById('hero-benchmark').textContent = `vs. World Market: ${fmtPct(pc.benchmark_return_pct || 0, true)}`;

  // Hero 3: Plain-English Safety Status
  const badge = document.getElementById('hero-safety-badge');
  const sub = document.getElementById('hero-safety-sub');
  if (re.passed) {
    badge.textContent = '✓ All Safety Checks Passed';
    badge.className = 'inline-flex items-center px-2.5 py-1 rounded-full text-xs font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200';
    sub.textContent = `Daily downside risk ${re.var_95_daily_pct.toFixed(2)}% (inside -${(re.max_var_target || 2).toFixed(2)}% limit)`;
  } else {
    badge.textContent = '⚠ Review Safety Alerts';
    badge.className = 'inline-flex items-center px-2.5 py-1 rounded-full text-xs font-semibold bg-amber-50 text-amber-800 border border-amber-200';
    sub.textContent = (re.critique_memos && re.critique_memos[0]) || 'One or more risk limits need attention';
  }

  // Orders List
  const orders = d.orders || [];
  document.getElementById('plan-order-count').textContent = `${orders.length} / 5 orders`;
  document.getElementById('plan-post-cash').textContent = `${Number(d.cash_weight_pct || 0).toFixed(1)}%`;
  document.getElementById('plan-asof-date').textContent = d.as_of_date;

  const advBox = document.getElementById('plan-advisory-box');
  const memos = re.critique_memos || [];
  if (memos.length > 0) {
    advBox.classList.remove('hidden');
    advBox.innerHTML = `<div class="font-semibold">Safety Notes:</div>` + memos.map((m) => `<div>• ${m}</div>`).join('');
  } else {
    advBox.classList.add('hidden');
  }

  const listEl = document.getElementById('plan-orders-list');
  if (orders.length === 0) {
    listEl.innerHTML = `
      <div class="p-8 text-center space-y-1">
        <div class="text-sm font-semibold text-slate-800">Hold Steady Today (0 Orders Needed)</div>
        <p class="text-xs text-slate-500">Your current portfolio is already well-balanced and inside all risk guardrails.</p>
      </div>`;
  } else {
    listEl.innerHTML = orders.map((o) => {
      const isBuy = o.action === 'BUY';
      const vol = Number(o.asset_vol_60d_pct || 20);
      const volBadge = vol < 18
        ? '<span class="px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-700 text-[10px] font-medium">Low Volatility</span>'
        : vol < 32
          ? '<span class="px-2 py-0.5 rounded-full bg-sky-50 text-sky-700 text-[10px] font-medium">Moderate Volatility</span>'
          : '<span class="px-2 py-0.5 rounded-full bg-amber-50 text-amber-800 text-[10px] font-medium">Higher Volatility · Sized Smaller</span>';
      return `
        <div class="p-5 hover:bg-slate-50/70 transition space-y-2">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <div class="flex items-center gap-2.5">
              <span class="px-2.5 py-0.5 rounded-lg text-[11px] font-bold ${isBuy ? 'bg-emerald-100 text-emerald-800' : 'bg-rose-100 text-rose-800'}">${o.action}</span>
              <div>
                <div class="font-bold text-sm text-slate-900">${o.ticker} <span class="font-normal text-xs text-slate-500">· ${o.theme}</span></div>
                <div class="text-[11px] text-slate-500">${o.full_name}</div>
              </div>
            </div>
            <div class="text-right tnum">
              <div class="font-bold text-sm text-slate-900">${fmtEur(o.target_amount_eur)} <span class="text-xs font-medium text-slate-500">(${o.target_weight_pct.toFixed(1)}%)</span></div>
              <div class="text-[11px] text-slate-500">${o.fractional_units.toFixed(4)} units @ ${fmtEur(o.limit_price_eur)}</div>
            </div>
          </div>
          <div class="flex flex-wrap items-center justify-between gap-2 pt-1">
            <p class="text-xs text-slate-600 flex-1">${o.thesis_memo || 'Aligned with quantitative alpha & risk parity targets.'}</p>
            <div class="flex items-center gap-1.5">
              ${volBadge}
              <span class="px-2 py-0.5 rounded-full bg-slate-100 text-slate-600 text-[10px] font-mono">ISIN: ${o.isin}</span>
            </div>
          </div>
        </div>`;
    }).join('');
  }

  // Render Portfolio Holdings Bars
  renderHoldingsBars(d);
  if (appState.view === 'portfolio') renderEquityChart();

  // Render Insights Accordions
  renderInsights(d, re, mb, lim);
}

function renderHoldingsBars(d) {
  const container = document.getElementById('pf-holdings-bars');
  const positions = d.positions || [];
  const cashPct = d.nav > 0 ? ((d.cash_eur / d.nav) * 100) : 100;
  document.getElementById('pf-holdings-summary').textContent = `${positions.length} ETFs · ${cashPct.toFixed(1)}% Cash`;

  const rows = [
    ...positions.map((p) => ({ label: p.ticker, sub: `${p.shares} units · ${fmtEur(p.market_value)}`, pct: p.weight_pct, color: 'bg-belfius' })),
    { label: 'Cash Reserve', sub: fmtEur(d.cash_eur), pct: cashPct, color: 'bg-emerald-500' },
  ];
  container.innerHTML = rows.map((r) => `
    <div class="space-y-1">
      <div class="flex justify-between text-xs tnum">
        <span class="font-medium text-slate-800">${r.label} <span class="text-slate-400 font-normal">· ${r.sub}</span></span>
        <strong class="text-slate-900">${r.pct.toFixed(1)}%</strong>
      </div>
      <div class="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
        <div class="${r.color} h-full rounded-full" style="width: ${Math.min(100, Math.max(1, r.pct))}%"></div>
      </div>
    </div>
  `).join('');
}

function renderEquityChart() {
  const d = appState.payload;
  if (!d || !d.portfolio_chart) return;
  const pc = d.portfolio_chart;
  document.getElementById('pf-ret-you').textContent = fmtPct(pc.current_return_pct || 0, true);
  document.getElementById('pf-ret-world').textContent = fmtPct(pc.benchmark_return_pct || 0, true);

  const ctx = document.getElementById('equityChart').getContext('2d');
  if (appState.chartInstance) appState.chartInstance.destroy();
  appState.chartInstance = new Chart(ctx, {
    type: 'line',
    data: {
      labels: pc.dates || [],
      datasets: [
        { label: 'Your Portfolio (€)', data: pc.portfolio_nav || [], borderColor: '#B40036', backgroundColor: 'rgba(180,0,54,0.08)', fill: true, tension: 0.25, borderWidth: 2.5, pointRadius: 2 },
        { label: 'MSCI World (€)', data: pc.benchmark_nav_scaled || [], borderColor: '#64748B', borderDash: [5, 4], tension: 0.25, borderWidth: 1.8, pointRadius: 0 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: 'top', labels: { boxWidth: 12, font: { size: 11 } } } },
      scales: {
        x: { grid: { display: false }, ticks: { font: { size: 10 }, maxTicksLimit: 8 } },
        y: { grid: { color: '#F1F5F9' }, ticks: { font: { size: 10 }, callback: (v) => `€${v}` } },
      },
    },
  });
}

function renderInsights(d, re, mb, lim) {
  const sp = Number(mb.stress_probability || 0);
  const spPct = (sp * 100).toFixed(1);
  const moodWord = sp >= 0.65 ? 'Stressed (Defensive Bias)' : sp >= 0.35 ? 'Cautious / Mixed' : 'Calm & Supportive';
  document.getElementById('ins-mood-label').textContent = `${moodWord} · Regime: ${mb.regime || 'NEUTRAL'}`;
  document.getElementById('ins-stress-pct').textContent = `${spPct}%`;
  const bar = document.getElementById('ins-stress-bar');
  bar.style.width = `${Math.max(3, Math.min(100, sp * 100))}%`;
  bar.className = `h-full transition-all ${sp >= 0.65 ? 'bg-rose-500' : sp >= 0.35 ? 'bg-amber-500' : 'bg-emerald-500'}`;

  const qr = mb.quantitative_rates || {};
  const rateItems = [
    ['ECB €STR', qr.eur_estr != null ? `${qr.eur_estr.toFixed(2)}%` : '--'],
    ['EUR 2Y / 10Y', qr.eur_2y != null ? `${qr.eur_2y.toFixed(2)}% / ${qr.eur_10y.toFixed(2)}%` : '--'],
    ['US EFFR / 2Y', qr.us_effr != null ? `${qr.us_effr.toFixed(2)}% / ${qr.us_2y.toFixed(2)}%` : '--'],
    ['US Real / BE 10Y', qr.us_real_10y != null ? `${qr.us_real_10y.toFixed(2)}% / ${qr.us_breakeven_10y.toFixed(2)}%` : '--'],
    ['US HY OAS / VIX', `${qr.us_hy_oas != null ? qr.us_hy_oas.toFixed(2) + '%' : '--'} / ${mb.vix_level != null ? Number(mb.vix_level).toFixed(1) : '--'}`],
  ];
  document.getElementById('ins-rates-grid').innerHTML = rateItems.map(([k, v]) => `
    <div class="bg-slate-50 border border-slate-200 rounded-xl p-2.5">
      <div class="text-[10px] text-slate-500">${k}</div>
      <div class="font-bold text-slate-900 mt-0.5">${v}</div>
    </div>`).join('');

  const tilts = mb.theme_macro_tilts || {};
  document.getElementById('ins-tilts-pills').innerHTML = Object.entries(tilts)
    .filter(([k]) => k !== 'Defensive Sectors')
    .map(([k, v]) => {
      const cls = v > 0.05 ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
        : v < -0.05 ? 'bg-rose-50 text-rose-800 border-rose-200'
        : 'bg-slate-100 text-slate-700 border-slate-200';
      return `<span class="px-2.5 py-1 rounded-lg border ${cls}">${k}: <strong>${v >= 0 ? '+' : ''}${Number(v).toFixed(2)}</strong></span>`;
    }).join('');

  // Central Bank PDFs (0% Weight)
  const qh = mb.qualitative_hitl || {};
  document.getElementById('ins-cb-pdfs').innerHTML = `
    <div class="bg-slate-50 border border-slate-200 rounded-xl p-3.5 space-y-1.5">
      <div class="font-bold text-slate-900">Federal Reserve · ${qh.fed_pub_date || 'Latest'}</div>
      <div class="text-[11px] font-medium text-slate-600">${qh.fed_title || 'FOMC Statement'}</div>
      <p class="text-slate-600 leading-relaxed">${qh.fed_executive_summary || 'Archived locally in data/central_bank_reports/fed/'}</p>
    </div>
    <div class="bg-slate-50 border border-slate-200 rounded-xl p-3.5 space-y-1.5">
      <div class="font-bold text-slate-900">European Central Bank · ${qh.ecb_pub_date || 'Latest'}</div>
      <div class="text-[11px] font-medium text-slate-600">${qh.ecb_title || 'ECB Report'}</div>
      <p class="text-slate-600 leading-relaxed">${qh.ecb_executive_summary || 'Archived locally in data/central_bank_reports/ecb/'}</p>
    </div>`;

  const alerts = [...(qh.divergence_alerts || []), ...(qh.binary_event_alerts || [])];
  const alertBox = document.getElementById('ins-cb-alerts');
  if (alerts.length > 0) {
    alertBox.classList.remove('hidden');
    alertBox.innerHTML = `<div class="font-semibold">Divergence &amp; Event Alerts:</div>` + alerts.map((a) => `<div>• ${a}</div>`).join('');
  } else {
    alertBox.classList.add('hidden');
  }

  // Quantitative Risk Grid
  const riskCards = [
    ['1D 95% Historical VaR', `${Number(re.var_95_daily_pct || 0).toFixed(2)}% / -${Number(re.max_var_target || 2).toFixed(2)}%`],
    ['Ex-Ante Volatility', `${Number(re.portfolio_volatility_annualized || 0).toFixed(1)}% (Target ${Number(re.max_volatility_target || 18).toFixed(0)}%)`],
    ['60d Max Pairwise Corr', `${Number(re.max_pairwise_corr_60d || 0).toFixed(2)} / 0.75 cap`],
    ['LangGraph Critique Loops', `${re.critique_iterations || 0} / ${re.max_critique_iterations || 3} iterations`],
  ];
  document.getElementById('ins-risk-grid').innerHTML = riskCards.map(([k, v]) => `
    <div class="bg-slate-50 border border-slate-200 rounded-xl p-3">
      <div class="text-[10px] text-slate-500">${k}</div>
      <div class="font-bold text-slate-900 mt-0.5">${v}</div>
    </div>`).join('');
}

// ADVISE MODE (Clean inline customizer synchronized to profile_limits)
function openAdviseEditor() {
  const d = appState.payload;
  if (!d) return;
  const orders = d.orders || [];
  appState.adviseSlots = orders.slice(0, 5).map((o) => ({
    ticker: o.ticker,
    action: o.action,
    weight: Number(o.target_weight_pct || 10),
  }));
  while (appState.adviseSlots.length < 5) {
    appState.adviseSlots.push({ ticker: 'WORLD MIN VOL', action: 'BUY', weight: 0 });
  }
  document.getElementById('mandate-panel').classList.add('hidden');
  document.getElementById('advise-panel').classList.remove('hidden');
  renderAdviseRows();
}

function closeAdviseEditor() {
  document.getElementById('advise-panel').classList.add('hidden');
  document.getElementById('mandate-panel').classList.remove('hidden');
}

function renderAdviseRows() {
  const lim = (appState.payload && appState.payload.profile_limits) || { max_investable_pct: 90, max_single_pct: 18 };
  document.getElementById('advise-max-pct').textContent = `${lim.max_investable_pct.toFixed(1)}%`;

  const tickers = appState.universeStats.length > 0
    ? appState.universeStats.map((u) => u.ticker)
    : ['WORLD MIN VOL', 'STAPLES', 'HEALTH CARE', 'DEFENSE', 'GOLD', 'EUROPE 600', 'BEL 20', 'SEMIS', 'OVERNIGHT CASH'];

  const rowsEl = document.getElementById('advise-rows');
  rowsEl.innerHTML = appState.adviseSlots.map((slot, i) => `
    <div class="grid grid-cols-12 gap-2 items-center bg-slate-50 p-3 rounded-xl border border-slate-200 text-xs">
      <select onchange="appState.adviseSlots[${i}].action=this.value; updateAdviseTotals();" class="col-span-3 sm:col-span-2 px-2 py-1.5 rounded-lg border border-slate-200 bg-white font-semibold">
        <option value="BUY" ${slot.action === 'BUY' ? 'selected' : ''}>BUY</option>
        <option value="SELL" ${slot.action === 'SELL' ? 'selected' : ''}>SELL</option>
      </select>
      <select onchange="appState.adviseSlots[${i}].ticker=this.value;" class="col-span-6 sm:col-span-5 px-2 py-1.5 rounded-lg border border-slate-200 bg-white">
        ${tickers.map((t) => `<option value="${t}" ${t === slot.ticker ? 'selected' : ''}>${t}</option>`).join('')}
      </select>
      <div class="col-span-3 sm:col-span-5 flex items-center gap-2">
        <input type="range" min="0" max="${lim.max_single_pct}" step="0.5" value="${slot.weight}"
          oninput="appState.adviseSlots[${i}].weight=parseFloat(this.value); document.getElementById('adv-w-${i}').textContent=this.value+'%'; updateAdviseTotals();"
          class="flex-1 accent-belfius">
        <span id="adv-w-${i}" class="w-12 text-right font-mono font-semibold">${slot.weight}%</span>
      </div>
    </div>`).join('');
  updateAdviseTotals();
}

function updateAdviseTotals() {
  const lim = (appState.payload && appState.payload.profile_limits) || { max_investable_pct: 90 };
  const sumBuy = appState.adviseSlots.filter((s) => s.action === 'BUY').reduce((acc, s) => acc + Number(s.weight || 0), 0);
  document.getElementById('advise-sum-pct').textContent = `${sumBuy.toFixed(1)}%`;
  document.getElementById('advise-cash-pct').textContent = `${Math.max(0, 100 - sumBuy).toFixed(1)}%`;
  const msg = document.getElementById('advise-limit-msg');
  if (sumBuy > lim.max_investable_pct + 0.1) {
    msg.textContent = `Exceeds ${lim.max_investable_pct.toFixed(0)}% max investable cap`;
    msg.className = 'font-medium text-rose-600';
  } else {
    msg.textContent = 'Within your safety limits';
    msg.className = 'font-medium text-emerald-700';
  }
}

async function applyAdvisePlan() {
  const active = appState.adviseSlots.filter((s) => s.weight > 0).map((s) => ({
    ticker: s.ticker, action: s.action, target_weight_pct: s.weight,
  }));
  closeAdviseEditor();
  await refreshPlan(active);
  showToast('Custom Advise plan audited against MiFID II & VaR limits.', 'success');
}

// EXECUTION & TICKET EXPORT
async function executeCurrentPlan() {
  const d = appState.payload;
  if (!d) return;
  setLoading(true);
  try {
    const res = await fetch('/api/execute', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        trading_date: d.trading_date,
        orders: (d.orders || []).map((o) => ({
          ticker: o.ticker, action: o.action,
          target_weight_pct: o.target_weight_pct,
          estimated_amount_eur: o.target_amount_eur,
        })),
        auto_step: false,
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    showToast(`Executed ${(d.orders || []).length} order(s) at ${d.as_of_date} close.`, 'success');
    await refreshPlan();
    await loadLedgerHistory();
  } catch (err) {
    showToast(`Execution failed: ${err.message}`, 'error');
  } finally {
    setLoading(false);
  }
}

function openTicketModal() {
  const d = appState.payload;
  if (!d) return;
  const lines = [
    `BELFIUS ReBel QDC ORDER TICKET — TEAM 29 (NO FOG FINANCE)`,
    `Session: ${d.trading_date} | Execution Close (T-1): ${d.as_of_date} | Profile: ${d.risk_profile}`,
    `Portfolio NAV: ${fmtEur(d.nav)} | Post-Trade Cash: ${Number(d.cash_weight_pct || 0).toFixed(1)}%`,
    `------------------------------------------------------------------------`,
    ...(d.orders || []).map((o, i) =>
      `${i + 1}. ${o.action.padEnd(4)} | ${o.ticker.padEnd(18)} | ISIN: ${o.isin} | ${o.exchange} | €${o.target_amount_eur.toFixed(2)} (${o.target_weight_pct.toFixed(1)}%) | Est. ${o.fractional_units.toFixed(4)} units @ €${o.limit_price_eur.toFixed(4)}`
    ),
  ];
  document.getElementById('ticket-text').textContent = lines.join('\n');
  document.getElementById('ticket-modal').classList.remove('hidden');
}

function closeTicketModal() { document.getElementById('ticket-modal').classList.add('hidden'); }
async function copyTicketText() {
  await navigator.clipboard.writeText(document.getElementById('ticket-text').textContent);
  showToast('Belfius QDC ticket copied to clipboard!', 'success');
}

// AUXILIARY LOADERS & DEMO DRAWER ACTIONS
async function loadUniverseStats() {
  try {
    const res = await fetch('/api/etf/universe-stats');
    if (!res.ok) return;
    const data = await res.json();
    appState.universeStats = data.etfs || data || [];
    filterUniverseTable();
  } catch (e) {}
}

function filterUniverseTable() {
  const q = (document.getElementById('etf-search-input').value || '').toLowerCase();
  const rows = appState.universeStats.filter((e) =>
    (e.ticker || '').toLowerCase().includes(q) || (e.theme || '').toLowerCase().includes(q)
  );
  document.getElementById('ins-universe-body').innerHTML = rows.map((e) => `
    <tr class="hover:bg-slate-50">
      <td class="py-2 px-3 font-semibold text-slate-900">${e.ticker}</td>
      <td class="py-2 px-3 text-slate-500">${e.theme}</td>
      <td class="py-2 px-3 tnum">${e.cagr_pct != null ? fmtPct(e.cagr_pct, true) : '--'}</td>
      <td class="py-2 px-3 tnum">${e.volatility_pct != null ? fmtPct(e.volatility_pct) : '--'}</td>
      <td class="py-2 px-3 tnum">${e.sharpe_ratio != null ? Number(e.sharpe_ratio).toFixed(2) : '--'}</td>
      <td class="py-2 px-3 tnum">${e.momentum_6m_pct != null ? fmtPct(e.momentum_6m_pct, true) : '--'}</td>
    </tr>`).join('');
}

async function loadLedgerHistory() {
  try {
    const res = await fetch('/api/ledger/history');
    if (!res.ok) return;
    const data = await res.json();
    const trades = data.trade_log || [];
    const tbody = document.getElementById('pf-history-body');
    if (trades.length === 0) {
      tbody.innerHTML = '<tr><td colspan="6" class="py-6 text-center text-slate-400">No trades executed yet.</td></tr>';
      return;
    }
    tbody.innerHTML = trades.map((t) => `
      <tr>
        <td class="py-2.5 px-4 tnum text-slate-600">${t.trade_date}</td>
        <td class="py-2.5 px-4"><span class="px-2 py-0.5 rounded font-bold text-[10px] ${t.action === 'BUY' ? 'bg-emerald-100 text-emerald-800' : 'bg-rose-100 text-rose-800'}">${t.action}</span></td>
        <td class="py-2.5 px-4 font-semibold text-slate-900">${t.ticker}</td>
        <td class="py-2.5 px-4 tnum">${fmtEur(t.price)}</td>
        <td class="py-2.5 px-4 tnum">${Number(t.shares).toFixed(4)}</td>
        <td class="py-2.5 px-4 tnum font-semibold">${fmtEur(t.total_amount)}</td>
      </tr>`).join('');
  } catch (e) {}
}

async function onDateChange() {
  appState.tradingDate = document.getElementById('ctrl-date').value;
  toggleDemoDrawer();
  await refreshPlan();
}
async function onModeChange() {
  appState.simMode = document.getElementById('ctrl-sim-mode').value;
  await fetch('/api/simulation/mode', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ mode: appState.simMode }) });
  await refreshPlan();
}
async function advanceNextDay() {
  const res = await fetch('/api/simulation/step', { method: 'POST' });
  if (res.ok) {
    const s = await res.json();
    appState.tradingDate = s.current_trading_date;
    document.getElementById('ctrl-date').value = appState.tradingDate;
    toggleDemoDrawer();
    await refreshPlan();
  }
}
async function refreshPricesData() {
  setLoading(true);
  try {
    await fetch('/api/data/refresh', { method: 'POST' });
    showToast('Market prices refreshed.', 'success');
    await refreshPlan();
  } finally { setLoading(false); }
}
async function resetPortfolio() {
  if (!confirm('Reset portfolio ledger back to €10,000 cash?')) return;
  await fetch('/api/reset', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({}) });
  toggleDemoDrawer();
  showToast('Portfolio reset to €10,000 cash.', 'info');
  await refreshPlan();
}

// HITL PROPOSED VS. EXECUTED JOURNAL MODAL & RECALCULATION
let hitlDraftRows = [];

async function loadHitlJournal() {
  try {
    const res = await fetch('/api/journal');
    if (!res.ok) return;
    const data = await res.json();
    const act = data.actual_portfolio || {};
    const shd = data.ai_proposed_shadow_portfolio || {};
    const entries = data.entries || [];

    const sumEl = document.getElementById('journal-hitl-summary');
    if (sumEl && entries.length > 0) {
      sumEl.textContent = `Actual NAV: ${fmtEur(act.total_nav_eur)} (${fmtPct(act.cumulative_return_pct, true)}) · Pure AI Shadow: ${fmtEur(shd.total_nav_eur)} · HITL Value-Add: ${fmtEur(data.hitl_value_add_eur)} (${fmtPct(data.hitl_value_add_pct, true)})`;
    }

    const tbody = document.getElementById('pf-journal-body');
    if (!tbody) return;
    if (entries.length === 0) {
      tbody.innerHTML = '<tr><td colspan="5" class="py-6 text-center text-slate-400">No HITL journal entries logged yet. Click "+ Log Actual Executed Trades" to record a session.</td></tr>';
      return;
    }
    tbody.innerHTML = entries.slice().reverse().map((e) => {
      const decCls = e.human_decision === 'APPROVED' ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
        : e.human_decision === 'MODIFIED' ? 'bg-amber-50 text-amber-800 border-amber-200'
        : 'bg-slate-100 text-slate-600 border-slate-200';
      const propStr = (e.proposed_orders || []).map((o) => `${o.action} ${o.ticker} (€${Number(o.amount_eur).toFixed(0)})`).join(', ') || 'HOLD (0)';
      const execStr = (e.executed_orders || []).map((o) => `${o.action} ${o.ticker} (€${Number(o.amount_eur).toFixed(0)})`).join(', ') || 'HOLD (0)';
      return `
        <tr>
          <td class="py-2.5 px-4 tnum font-medium text-slate-800 whitespace-nowrap">${e.trading_date}</td>
          <td class="py-2.5 px-4"><span class="px-2 py-0.5 rounded-full text-[10px] font-semibold border ${decCls}">${e.human_decision}</span></td>
          <td class="py-2.5 px-4 text-slate-500">${propStr}</td>
          <td class="py-2.5 px-4 font-medium text-slate-900">${execStr}</td>
          <td class="py-2.5 px-4 text-slate-500">${e.human_notes || '—'}</td>
        </tr>`;
    }).join('');
  } catch (err) {}
}

function openHitlJournalModal() {
  const d = appState.payload;
  if (!d) return;
  document.getElementById('hitl-modal-date').textContent = `${d.trading_date} (Close T-1: ${d.as_of_date})`;
  const propList = d.orders || [];
  document.getElementById('hitl-modal-proposed').textContent = propList.length
    ? propList.map((o, i) => `${i + 1}. ${o.action} ${o.ticker} €${Number(o.target_amount_eur).toFixed(2)}`).join(' | ')
    : 'HOLD (0 orders)';
  hitlDraftRows = propList.map((o) => ({
    action: o.action,
    ticker: o.ticker,
    amount_eur: Number(o.target_amount_eur || 0),
    exec_price_eur: Number(o.limit_price_eur || 0),
  }));
  if (hitlDraftRows.length === 0) {
    hitlDraftRows.push({ action: 'BUY', ticker: 'WORLD MIN VOL', amount_eur: 1500, exec_price_eur: '' });
  }
  document.getElementById('hitl-modal-notes').value = '';
  renderHitlModalRows();
  document.getElementById('hitl-modal').classList.remove('hidden');
}

function closeHitlJournalModal() {
  document.getElementById('hitl-modal').classList.add('hidden');
}

function addHitlOrderRow() {
  if (hitlDraftRows.length >= 5) {
    showToast('QDC rule allows at most 5 orders per session.', 'error');
    return;
  }
  hitlDraftRows.push({ action: 'BUY', ticker: 'GOLD', amount_eur: 1000, exec_price_eur: '' });
  renderHitlModalRows();
}

function removeHitlOrderRow(idx) {
  hitlDraftRows.splice(idx, 1);
  renderHitlModalRows();
}

function renderHitlModalRows() {
  const tickers = appState.universeStats.length > 0
    ? appState.universeStats.map((u) => u.ticker)
    : ['WORLD MIN VOL', 'STAPLES', 'HEALTH CARE', 'DEFENSE', 'GOLD', 'EUROPE 600', 'BEL 20', 'SEMIS', 'OVERNIGHT CASH'];
  const el = document.getElementById('hitl-modal-rows');
  if (hitlDraftRows.length === 0) {
    el.innerHTML = '<div class="text-xs text-slate-400 py-2">0 orders (saving will log HOLD / REJECTED for this session).</div>';
    return;
  }
  el.innerHTML = hitlDraftRows.map((r, i) => `
    <div class="grid grid-cols-12 gap-2 items-center bg-slate-50 p-2.5 rounded-xl border border-slate-200">
      <select onchange="hitlDraftRows[${i}].action=this.value" class="col-span-2 px-2 py-1.5 rounded-lg border border-slate-200 bg-white font-semibold">
        <option value="BUY" ${r.action === 'BUY' ? 'selected' : ''}>BUY</option>
        <option value="SELL" ${r.action === 'SELL' ? 'selected' : ''}>SELL</option>
      </select>
      <select onchange="hitlDraftRows[${i}].ticker=this.value" class="col-span-4 px-2 py-1.5 rounded-lg border border-slate-200 bg-white">
        ${tickers.map((t) => `<option value="${t}" ${t === r.ticker ? 'selected' : ''}>${t}</option>`).join('')}
      </select>
      <input type="number" step="10" min="0" value="${r.amount_eur}" placeholder="EUR"
        onchange="hitlDraftRows[${i}].amount_eur=parseFloat(this.value||0)"
        class="col-span-3 px-2 py-1.5 rounded-lg border border-slate-200 bg-white font-mono">
      <input type="number" step="0.01" min="0" value="${r.exec_price_eur || ''}" placeholder="Auto T-1 €"
        onchange="hitlDraftRows[${i}].exec_price_eur=this.value?parseFloat(this.value):''"
        class="col-span-2 px-2 py-1.5 rounded-lg border border-slate-200 bg-white font-mono">
      <button onclick="removeHitlOrderRow(${i})" class="col-span-1 text-rose-600 hover:text-rose-800 font-bold text-center">&times;</button>
    </div>`).join('');
}

async function submitHitlJournal() {
  const d = appState.payload;
  if (!d) return;
  const execOrders = hitlDraftRows
    .filter((r) => Number(r.amount_eur) > 0)
    .map((r) => {
      const obj = { action: r.action, ticker: r.ticker, amount_eur: Number(r.amount_eur) };
      if (r.exec_price_eur && Number(r.exec_price_eur) > 0) obj.exec_price_eur = Number(r.exec_price_eur);
      return obj;
    });
  const notes = document.getElementById('hitl-modal-notes').value.trim();
  setLoading(true);
  try {
    const res = await fetch('/api/journal/record', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        trading_date: d.trading_date,
        as_of_date: d.as_of_date,
        risk_profile: appState.riskProfile,
        mode: 'ADVISE',
        executed_orders: execOrders,
        human_notes: notes,
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    const out = await res.json();
    closeHitlJournalModal();
    showToast(`Saved (${out.entry.human_decision})! Recalculated Actual NAV: ${fmtEur(out.recalculated_portfolio.total_nav_eur)}`, 'success');
    await refreshPlan();
    await loadHitlJournal();
    await loadLedgerHistory();
  } catch (err) {
    showToast(`Could not save HITL journal: ${err.message}`, 'error');
  } finally {
    setLoading(false);
  }
}

window.addEventListener('DOMContentLoaded', initApp);
