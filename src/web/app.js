// Belfius ReBel — Dark Minimal 3-Step QDC Cockpit Controller (Production v2.5)
// Single Source of Truth: zero hardcoded stale dates, zero conflicting KPI cards.

const state = {
  activeTab: 'plan',
  riskProfile: 'MODERATE',
  tradingDate: null,
  availableDates: [],
  payload: null,
  universeStats: [],
  hitlMode: 'APPROVE', // APPROVE | MODIFY | HOLD
  editorUnit: 'EUR',   // EUR | PCT
  draftOrders: [],
  equityChart: null,
  allocDonut: null,
};

const fmtEur = (v) => `€${Number(v || 0).toLocaleString('en-IE', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
const fmtPct = (v, sign = false) => {
  const n = Number(v || 0);
  return `${sign && n > 0 ? '+' : ''}${n.toFixed(2)}%`;
};

function showToast(msg, type = 'info') {
  const box = document.getElementById('toast-box');
  const cls = {
    success: 'bg-emerald-950 border-emerald-600/60 text-emerald-200',
    error: 'bg-rose-950 border-rose-600/60 text-rose-200',
    info: 'bg-dark-card border-dark-border text-slate-100',
  };
  box.className = `fixed bottom-5 right-5 z-50 max-w-sm px-4 py-3 rounded-xl shadow-2xl text-xs font-medium border ${cls[type] || cls.info}`;
  box.textContent = msg;
  box.classList.remove('hidden');
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => box.classList.add('hidden'), 4000);
}

function setLoading(on) {
  document.getElementById('loading-bar').classList.toggle('hidden', !on);
}

function toggleSettingsMenu() {
  document.getElementById('settings-popover').classList.toggle('hidden');
}

function switchTab(tab) {
  state.activeTab = tab;
  ['plan', 'portfolio', 'macro', 'universe'].forEach((t) => {
    document.getElementById(`view-${t}`).classList.toggle('hidden', t !== tab);
    const b = document.getElementById(`tab-${t}`);
    b.className = t === tab
      ? 'px-3 py-1.5 rounded-lg bg-dark-card text-white border border-dark-border shadow-sm transition'
      : 'px-3 py-1.5 rounded-lg text-dark-muted hover:text-white transition';
  });
  if (tab === 'plan') {
    if (state.payload) renderPortfolioCharts();
  } else if (tab === 'portfolio') {
    loadHitlJournal();
    loadTradeHistory();
  } else if (tab === 'universe' && state.universeStats.length === 0) {
    loadUniverseStats();
  }
}

function updateQdcScheduleBadge(dateStr) {
  const badge = document.getElementById('qdc-schedule-badge');
  if (!dateStr) return;
  const d = new Date(`${dateStr}T12:00:00Z`);
  const dow = d.getUTCDay(); // 1=Mon, 4=Thu
  const dayNames = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
  const dayLabel = dayNames[dow] || '';
  if (dow === 1 || dow === 4) {
    badge.textContent = `● ${dayLabel} QDC Trading Session (Max 5 Orders)`;
    badge.className = 'px-2.5 py-0.5 rounded-full text-[11px] font-medium bg-emerald-950/80 text-emerald-300 border border-emerald-700/60';
  } else {
    badge.textContent = `● ${dayLabel} Hold Day (QDC Trades Mon & Thu Only)`;
    badge.className = 'px-2.5 py-0.5 rounded-full text-[11px] font-medium bg-amber-950/70 text-amber-300 border border-amber-700/60';
  }
}

async function initApp() {
  try {
    const res = await fetch('/api/simulation/state');
    if (res.ok) {
      const sim = await res.json();
      state.riskProfile = (sim.risk_profile || 'MODERATE').toUpperCase();
      const sortedDesc = [...(sim.available_dates || [])].sort().reverse();
      state.availableDates = sortedDesc;
      const latestDt = sim.latest_date || sortedDesc[0];
      state.tradingDate = sim.current_trading_date || latestDt;
      const recentDates = sortedDesc.slice(0, 60);
      if (state.tradingDate && !recentDates.includes(state.tradingDate)) {
        recentDates.push(state.tradingDate);
      }
      const sel = document.getElementById('header-date-select');
      sel.innerHTML = recentDates
        .map((dt) => `<option value="${dt}" ${dt === state.tradingDate ? 'selected' : ''}>${dt}</option>`).join('');
      highlightProfileButton(state.riskProfile);
    }
  } catch (e) {}
  await loadUniverseStats();
  await fetchRebalance();
}

function highlightProfileButton(prof) {
  ['CONSERVATIVE', 'MODERATE', 'AGGRESSIVE'].forEach((p) => {
    const el = document.getElementById(`prof-${p}`);
    if (!el) return;
    el.className = p === prof
      ? 'px-3 py-1 rounded-lg bg-belfius text-white transition'
      : 'px-3 py-1 rounded-lg text-dark-muted hover:text-white transition';
  });
}

function selectProfile(prof) {
  state.riskProfile = prof;
  highlightProfileButton(prof);
  fetchRebalance();
}

async function onHeaderDateChange() {
  state.tradingDate = document.getElementById('header-date-select').value;
  await fetchRebalance();
  await loadUniverseStats(state.payload && state.payload.as_of_date ? state.payload.as_of_date : null, state.tradingDate);
}

async function fetchRebalance() {
  setLoading(true);
  try {
    const res = await fetch('/api/rebalance', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        trading_date: state.tradingDate,
        risk_profile: state.riskProfile,
        mode: 'MANDATE',
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    state.payload = await res.json();
    state.tradingDate = state.payload.trading_date;

    // Reset Step 2 draft cleanly from fresh MAS proposal
    resetDraftOrdersFromProposal();
    setHitlAction('APPROVE', true);
    renderAll();
    loadUniverseStats(state.payload.as_of_date);
  } catch (err) {
    showToast(`Failed to load MAS plan: ${err.message}`, 'error');
  } finally {
    setLoading(false);
  }
}

// SINGLE ATOMIC RENDER PIPELINE
function renderAll() {
  const d = state.payload;
  if (!d) return;
  const re = d.risk_evaluation || {};
  const mb = d.macro_briefing || {};
  const lim = d.profile_limits || {};
  const pc = d.portfolio_chart || {};

  updateQdcScheduleBadge(d.trading_date);
  document.getElementById('banner-asof').textContent = d.as_of_date;
  document.getElementById('profile-limits-summary').textContent =
    `Single ≤${lim.max_single_pct}% · Theme ≤${lim.max_theme_pct}% · Lev ≤${lim.max_leveraged_pct}% · Cash ≥${lim.min_cash_buffer_pct}% · Hard VaR ≤-${lim.max_var_target}%`;

  // 4 Non-Overlapping KPIs
  document.getElementById('kpi-nav').textContent = fmtEur(d.nav);
  document.getElementById('kpi-cash').textContent = `Cash: ${fmtEur(d.cash_eur)} (${d.nav > 0 ? ((d.cash_eur / d.nav) * 100).toFixed(1) : '100.0'}%)`;

  const retVal = Number(pc.current_return_pct || 0);
  const retEl = document.getElementById('kpi-ret');
  retEl.textContent = fmtPct(retVal, true);
  retEl.className = `text-2xl font-semibold tnum ${retVal >= 0 ? 'text-emerald-400' : 'text-rose-400'}`;
  document.getElementById('kpi-bench').textContent = `MSCI World: ${fmtPct(pc.benchmark_return_pct || 0, true)}`;

  const riskPill = document.getElementById('kpi-risk-pill');
  if (re.passed) {
    riskPill.textContent = 'PASSED';
    riskPill.className = 'px-2 py-0.5 rounded-full text-[10px] font-semibold bg-emerald-950 text-emerald-300 border border-emerald-700/60';
  } else {
    riskPill.textContent = 'REVIEW';
    riskPill.className = 'px-2 py-0.5 rounded-full text-[10px] font-semibold bg-amber-950 text-amber-300 border border-amber-700/60';
  }
  const varLimit = Number(re.max_var_target || lim.max_var_target || 2.0);
  document.getElementById('kpi-var').textContent = `${Number(re.var_95_daily_pct || 0).toFixed(2)}% / -${varLimit.toFixed(2)}%`;
  document.getElementById('kpi-vol').textContent = `Ex-Ante Vol: ${Number(re.portfolio_volatility_annualized || 0).toFixed(1)}% (Soft ≤${Number(re.max_volatility_target || 18).toFixed(0)}%)`;

  const sp = Number(mb.stress_probability || 0);
  const regPill = document.getElementById('kpi-regime-pill');
  regPill.textContent = mb.regime || 'NEUTRAL';
  regPill.className = mb.regime === 'RISK_OFF'
    ? 'px-2 py-0.5 rounded-full text-[10px] font-semibold bg-rose-950 text-rose-300 border border-rose-700/60'
    : mb.regime === 'RISK_ON'
      ? 'px-2 py-0.5 rounded-full text-[10px] font-semibold bg-emerald-950 text-emerald-300 border border-emerald-700/60'
      : 'px-2 py-0.5 rounded-full text-[10px] font-semibold bg-slate-800 text-slate-300 border border-slate-700';
  const dynCorrCap = Number(re.max_corr_cap || 0.75);
  document.getElementById('kpi-corr').textContent = `Corr: ${Number(re.max_pairwise_corr_60d || 0).toFixed(2)} / ${dynCorrCap.toFixed(2)}`;
  document.getElementById('kpi-stress').textContent = `Sigmoid Stress: ${(sp * 100).toFixed(1)}%`;

  // Judge Accordion Grid
  const judgeItems = [
    ['Optimizer Blend', '60% Tech RF / 40% Quant Macro'],
    ['Position Sizing', 'Inv-Vol Risk Parity · Hurdle 0.10'],
    ['LangGraph Critique', `${re.critique_iterations || 0} / ${re.max_critique_iterations || 3} loops`],
    ['News HITL Weight', '0.0% (Isolated PDF Archive)'],
  ];
  document.getElementById('judge-audit-grid').innerHTML = judgeItems.map(([k, v]) => `
    <div class="bg-dark-bg border border-dark-border rounded-xl p-2.5">
      <div class="text-[10px] text-dark-muted">${k}</div>
      <div class="text-white font-semibold mt-0.5">${v}</div>
    </div>`).join('');

  const memos = re.critique_memos || [];
  const advBox = document.getElementById('judge-advisories');
  if (memos.length > 0) {
    advBox.classList.remove('hidden');
    advBox.innerHTML = memos.map((m) => `<div>• ${m}</div>`).join('');
  } else {
    advBox.classList.add('hidden');
  }

  renderPortfolioCharts();
  renderStep1Orders(d.orders || []);
  renderMacroAndNewsTab(mb, d.headlines || [], d.headline_window || {});
  if (state.universeStats.length > 0) {
    renderUniverseTable();
  }
  if (state.activeTab === 'portfolio') {
    loadHitlJournal();
    loadTradeHistory();
  }
}

function renderStep1Orders(orders) {
  document.getElementById('step1-count-badge').textContent = `${orders.length} / 5 orders`;
  const container = document.getElementById('step1-orders-list');
  if (orders.length === 0) {
    container.innerHTML = `
      <div class="p-8 text-center space-y-1">
        <div class="text-sm font-semibold text-white">Hold Discipline — 0 Orders Proposed</div>
        <p class="text-xs text-dark-muted">No candidate exceeded the +0.10 conviction swap hurdle and all risk guardrails are satisfied.</p>
      </div>`;
    return;
  }

  const statsByTicker = new Map((state.universeStats || []).map((e) => [e.ticker, e]));

  container.innerHTML = orders.map((o, idx) => {
    const isBuy = o.action === 'BUY';
    const vol = Number(o.asset_vol_60d_pct || 20);
    const volTag = vol < 18
      ? `<span class="px-2 py-0.5 rounded-full text-[10px] bg-emerald-950/80 text-emerald-300 border border-emerald-800/60">Low Vol · σ60d ${vol.toFixed(1)}%</span>`
      : vol < 32
        ? `<span class="px-2 py-0.5 rounded-full text-[10px] bg-sky-950/80 text-sky-300 border border-sky-800/60">Moderate Vol · σ60d ${vol.toFixed(1)}%</span>`
        : `<span class="px-2 py-0.5 rounded-full text-[10px] bg-amber-950/80 text-amber-300 border border-amber-800/60">High Vol · σ60d ${vol.toFixed(1)}%</span>`;

    const isDist = (o.distribution_policy || 'ACC').toUpperCase() === 'DIST';
    const exDivBadge = isDist
      ? `<span class="px-2 py-0.5 rounded-full text-[10px] bg-amber-950 text-amber-300 border border-amber-600/70" title="${o.ex_dividend_advisory || 'QDC FAQ Q11: Dividends not credited to cash'}">⚠ DIST Ex-Div Risk (FAQ Q11)</span>`
      : `<span class="px-2 py-0.5 rounded-full text-[10px] bg-slate-800 text-slate-400">ACC</span>`;

    const st = statsByTicker.get(o.ticker);
    let statsStripHtml = '';
    if (st) {
      const cagr = st.return_pa_pct != null ? st.return_pa_pct : st.cagr_pct;
      const annVol = st.volatility_pa_pct != null ? st.volatility_pa_pct : st.volatility_pct;
      const maxDd = st.max_drawdown_pct;
      const sharpe = st.sharpe_ratio;
      const mom6m = st.momentum_6m_pct;
      const spark30d = buildSparkline30d(st.price_history_30d, st.change_30d_pct, st.latest_close_price);
      statsStripHtml = `
        <div class="ml-7 mt-2 bg-dark-bg/80 border border-dark-border/80 rounded-xl px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-3 text-[11px] tnum">
          <div class="flex items-center gap-2">
            <span class="text-[10px] uppercase tracking-wider text-dark-muted">30D Trend</span>
            ${spark30d}
          </div>
          <div class="flex flex-wrap items-center gap-4 sm:gap-5">
            <div>
              <div class="text-[10px] text-dark-muted uppercase">CAGR</div>
              <div class="font-semibold ${Number(cagr) >= 0 ? 'text-emerald-400' : 'text-rose-400'}">${cagr != null ? fmtPct(cagr, true) : '--'}</div>
            </div>
            <div>
              <div class="text-[10px] text-dark-muted uppercase">Ann. Vol</div>
              <div class="font-semibold text-slate-200">${annVol != null ? fmtPct(annVol) : '--'}</div>
            </div>
            <div>
              <div class="text-[10px] text-dark-muted uppercase">Max DD</div>
              <div class="font-semibold text-rose-400">${maxDd != null ? fmtPct(maxDd) : '--'}</div>
            </div>
            <div>
              <div class="text-[10px] text-dark-muted uppercase">Sharpe</div>
              <div class="font-semibold text-white">${sharpe != null ? Number(sharpe).toFixed(2) : '--'}</div>
            </div>
            <div>
              <div class="text-[10px] text-dark-muted uppercase">6M Mom</div>
              <div class="font-semibold ${Number(mom6m) >= 0 ? 'text-emerald-400' : 'text-rose-400'}">${mom6m != null ? fmtPct(mom6m, true) : '--'}</div>
            </div>
          </div>
        </div>`;
    }

    return `
      <div class="px-5 py-4 hover:bg-dark-hover/60 transition space-y-2">
        <div class="flex flex-wrap items-center justify-between gap-3">
          <div class="flex items-center gap-3">
            <span class="text-xs text-dark-muted tnum w-4">${idx + 1}.</span>
            <span class="px-2.5 py-0.5 rounded-lg text-[11px] font-bold ${isBuy ? 'bg-emerald-950 text-emerald-300 border border-emerald-700/60' : 'bg-rose-950 text-rose-300 border border-rose-700/60'}">${o.action}</span>
            <div>
              <div class="font-bold text-sm text-white">${o.ticker} <span class="font-normal text-xs text-dark-muted">· ${o.theme}</span></div>
              <div class="text-[11px] text-dark-muted">${o.full_name} · <span class="font-mono text-slate-400">${o.isin}</span> · ${o.exchange}</div>
            </div>
          </div>
          <div class="text-right tnum">
            <div class="font-bold text-sm text-white">${fmtEur(o.target_amount_eur)} <span class="text-xs text-rebel-lilac font-normal">(${o.target_weight_pct.toFixed(1)}%)</span></div>
            <div class="text-[11px] text-dark-muted">${Number(o.fractional_units).toFixed(4)} units @ ${fmtEur(o.limit_price_eur)}</div>
          </div>
        </div>
        <div class="flex flex-wrap items-center justify-between gap-2 pl-7">
          <p class="text-xs text-slate-300 flex-1">${o.thesis_memo || ''}</p>
          <div class="flex items-center gap-1.5 flex-wrap">${volTag}${exDivBadge}</div>
        </div>
        ${statsStripHtml}
      </div>`;
  }).join('');
}

// STEP 2: HITL IN-PLACE EDITOR
function resetDraftOrdersFromProposal() {
  const proposalOrders = (state.payload && Array.isArray(state.payload.orders)) ? state.payload.orders : [];
  state.draftOrders = proposalOrders.map((o) => ({
    action: o.action,
    ticker: o.ticker,
    amount_eur: Number(o.target_amount_eur || 0),
    weight_pct: Number(o.target_weight_pct || 0),
    exec_price_eur: '',
    ref_price_eur: Number(o.limit_price_eur || 0),
  }));
}

function setHitlAction(mode, silent = false) {
  state.hitlMode = mode;
  ['APPROVE', 'MODIFY', 'HOLD'].forEach((m) => {
    const b = document.getElementById(`hitl-btn-${m}`);
    if (!b) return;
    if (m === mode) {
      b.className = m === 'APPROVE'
        ? 'px-3 py-1.5 rounded-lg bg-emerald-600/20 text-emerald-300 border border-emerald-500/40 transition'
        : m === 'MODIFY'
          ? 'px-3 py-1.5 rounded-lg bg-belfius/25 text-rebel-lilac border border-belfius/50 transition'
          : 'px-3 py-1.5 rounded-lg bg-amber-600/20 text-amber-300 border border-amber-500/40 transition';
    } else {
      b.className = 'px-3 py-1.5 rounded-lg text-dark-muted hover:text-white transition';
    }
  });

  document.getElementById('step2-editor-box').classList.toggle('hidden', mode !== 'MODIFY');
  document.getElementById('step2-simple-note').classList.toggle('hidden', mode === 'MODIFY');
  document.getElementById('step2-audit-result').classList.add('hidden');

  if (mode === 'MODIFY') {
    if (state.draftOrders.length === 0) {
      state.draftOrders.push({ action: 'BUY', ticker: 'WORLD MIN VOL', amount_eur: 1500, weight_pct: 15, exec_price_eur: '' });
    }
    renderEditorRows();
  } else if (mode === 'HOLD') {
    document.getElementById('step2-status-text').textContent = '0 orders will be executed today (logged as HOLD / REJECTED vs. system proposal).';
  } else {
    // Returning to Keep System Proposal restores all original MAS proposed orders cleanly
    resetDraftOrdersFromProposal();
    const n = (state.payload && state.payload.orders) ? state.payload.orders.length : 0;
    document.getElementById('step2-status-text').textContent = `Ready to log & execute all ${n} system proposed order(s) at T-1 Close.`;
  }
  updateStep3Summary();
}

function setEditorUnit(unit) {
  state.editorUnit = unit;
  document.getElementById('unit-EUR').className = unit === 'EUR' ? 'px-2.5 py-1 rounded-md bg-dark-card text-white font-medium' : 'px-2.5 py-1 rounded-md text-dark-muted hover:text-white';
  document.getElementById('unit-PCT').className = unit === 'PCT' ? 'px-2.5 py-1 rounded-md bg-dark-card text-white font-medium' : 'px-2.5 py-1 rounded-md text-dark-muted hover:text-white';
  document.getElementById('editor-col-qty').textContent = unit === 'EUR' ? 'Amount (€)' : 'Target Weight (%)';
  renderEditorRows();
}

function addEditorRow() {
  if (state.draftOrders.length >= 5) {
    showToast('QDC rule allows at most 5 orders per session.', 'error');
    return;
  }
  state.draftOrders.push({ action: 'BUY', ticker: 'GOLD', amount_eur: 1000, weight_pct: 10.0, exec_price_eur: '' });
  renderEditorRows();
  updateStep3Summary();
}

function removeEditorRow(idx) {
  state.draftOrders.splice(idx, 1);
  renderEditorRows();
  updateStep3Summary();
}

function onEditorQtyChange(idx, val) {
  const nav = (state.payload && state.payload.nav) ? Number(state.payload.nav) : 10000;
  const num = parseFloat(val || 0);
  if (state.editorUnit === 'EUR') {
    state.draftOrders[idx].amount_eur = num;
    state.draftOrders[idx].weight_pct = Number(((num / Math.max(1, nav)) * 100).toFixed(2));
  } else {
    state.draftOrders[idx].weight_pct = num;
    state.draftOrders[idx].amount_eur = Number((nav * (num / 100)).toFixed(2));
  }
  updateStep3Summary();
}

function getHeldPositions() {
  const positions = (state.payload && Array.isArray(state.payload.positions)) ? state.payload.positions : [];
  return positions
    .filter((p) => Number(p.shares || 0) > 1e-6 && Number(p.market_value || 0) > 0)
    .sort((a, b) => a.ticker.localeCompare(b.ticker));
}

function onEditorActionChange(idx, newAction) {
  const held = getHeldPositions();
  if (newAction === 'SELL') {
    if (held.length === 0) {
      showToast('You currently hold 0 ETFs — cannot create a SELL order.', 'error');
      state.draftOrders[idx].action = 'BUY';
      renderEditorRows();
      updateStep3Summary();
      return;
    }
    state.draftOrders[idx].action = 'SELL';
    const heldTickers = new Set(held.map((p) => p.ticker));
    if (!heldTickers.has(state.draftOrders[idx].ticker)) {
      state.draftOrders[idx].ticker = held[0].ticker;
    }
  } else {
    state.draftOrders[idx].action = 'BUY';
  }
  renderEditorRows();
  updateStep3Summary();
}

function renderEditorRows() {
  const tickerList = state.universeStats.length >= 50
    ? [...state.universeStats].sort((a, b) => a.ticker.localeCompare(b.ticker))
    : ((state.payload && state.payload.all_etf_tickers) || []).map((t) => ({ ticker: t, theme: '' }));
  const heldPositions = getHeldPositions();
  const heldTickers = new Set(heldPositions.map((p) => p.ticker));
  const el = document.getElementById('step2-editor-rows');
  if (state.draftOrders.length === 0) {
    el.innerHTML = '<div class="text-xs text-dark-muted py-3 text-center">No orders added. Click "+ Add Order" or switch to "Hold Today (0)".</div>';
    return;
  }
  el.innerHTML = state.draftOrders.map((r, i) => {
    if (r.action === 'SELL') {
      if (heldPositions.length === 0) {
        r.action = 'BUY';
      } else if (!heldTickers.has(r.ticker)) {
        r.ticker = heldPositions[0].ticker;
      }
    }
    const isSell = r.action === 'SELL';
    const tickerOptionsHtml = isSell
      ? heldPositions.map((p) => `<option value="${p.ticker}" ${p.ticker === r.ticker ? 'selected' : ''}>${p.ticker} — Held ${fmtEur(p.market_value)} (${Number(p.weight_pct || 0).toFixed(1)}%)</option>`).join('')
      : tickerList.map((u) => `<option value="${u.ticker}" ${u.ticker === r.ticker ? 'selected' : ''}>${u.ticker}${u.theme ? ' — ' + u.theme : ''}</option>`).join('');

    return `
    <div class="grid grid-cols-12 gap-2 items-center bg-dark-bg p-2.5 rounded-xl border border-dark-border text-xs">
      <select onchange="onEditorActionChange(${i}, this.value)" class="col-span-3 sm:col-span-2 px-2 py-1.5 rounded-lg border border-dark-border bg-dark-card text-white font-semibold">
        <option value="BUY" ${!isSell ? 'selected' : ''}>BUY</option>
        <option value="SELL" ${isSell ? 'selected' : ''} ${heldPositions.length === 0 ? 'disabled' : ''}>${heldPositions.length === 0 ? 'SELL (0 held)' : 'SELL'}</option>
      </select>
      <select onchange="state.draftOrders[${i}].ticker=this.value; updateStep3Summary();" class="col-span-9 sm:col-span-4 px-2 py-1.5 rounded-lg border border-dark-border bg-dark-card text-white">
        ${tickerOptionsHtml}
      </select>
      <input type="number" step="${state.editorUnit === 'EUR' ? '10' : '0.5'}" min="0"
        value="${state.editorUnit === 'EUR' ? r.amount_eur : r.weight_pct}"
        onchange="onEditorQtyChange(${i}, this.value)"
        placeholder="${state.editorUnit === 'EUR' ? 'EUR' : '%'}"
        class="col-span-5 sm:col-span-3 px-2.5 py-1.5 rounded-lg border border-dark-border bg-dark-card text-white font-mono">
      <input type="number" step="0.01" min="0" value="${r.exec_price_eur}"
        onchange="state.draftOrders[${i}].exec_price_eur=this.value?parseFloat(this.value):''"
        placeholder="Auto T-1"
        class="col-span-5 sm:col-span-2 px-2.5 py-1.5 rounded-lg border border-dark-border bg-dark-card text-white font-mono">
      <button onclick="removeEditorRow(${i})" class="col-span-2 sm:col-span-1 text-rose-400 hover:text-rose-300 font-bold text-base text-center">&times;</button>
    </div>`;
  }).join('');
}

function getFinalOrdersPayload() {
  const d = state.payload;
  if (!d) return [];
  if (state.hitlMode === 'HOLD') return [];
  if (state.hitlMode === 'APPROVE') {
    return (d.orders || []).map((o) => ({
      action: o.action,
      ticker: o.ticker,
      amount_eur: Number(o.target_amount_eur || 0),
      weight_pct: Number(o.target_weight_pct || 0),
      exec_price_eur: Number(o.limit_price_eur || 0),
    }));
  }
  return state.draftOrders
    .filter((r) => Number(r.amount_eur) > 0 || Number(r.weight_pct) > 0)
    .slice(0, 5)
    .map((r) => {
      const obj = {
        action: r.action,
        ticker: r.ticker,
        amount_eur: Number(r.amount_eur || 0),
        weight_pct: Number(r.weight_pct || 0),
      };
      if (r.exec_price_eur && Number(r.exec_price_eur) > 0) {
        obj.exec_price_eur = Number(r.exec_price_eur);
      }
      return obj;
    });
}

function updateStep3Summary() {
  const finalOrds = getFinalOrdersPayload();
  const el = document.getElementById('step3-summary');
  if (!el) return;
  el.textContent = `Step 2 Selection: ${state.hitlMode} · ${finalOrds.length} / 5 order(s) will be recorded alongside the AI proposal & NAV recalculated.`;
}

async function runLiveHitlAudit() {
  const d = state.payload;
  if (!d) return;
  const orders = getFinalOrdersPayload();
  const box = document.getElementById('step2-audit-result');
  try {
    const res = await fetch('/api/journal/audit', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        trading_date: d.trading_date,
        as_of_date: d.as_of_date,
        risk_profile: state.riskProfile,
        mode: 'ADVISE',
        executed_orders: orders,
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    const a = await res.json();
    box.classList.remove('hidden');

    const bannerCls = a.is_approved
      ? 'border-emerald-600/50 bg-emerald-950/35 text-emerald-200'
      : 'border-rose-600/50 bg-rose-950/35 text-rose-200';
    const bannerHtml = a.is_approved
      ? `
        <div class="font-bold">✓ PASSED MiFID II &amp; Method A VaR Audit (${a.order_count}/5 orders)</div>
        <div class="tnum text-[11px]">1D 95% VaR: <strong>${a.var_95_daily_pct.toFixed(2)}%</strong> (limit -${a.max_var_target.toFixed(2)}%) · Ex-Ante Vol: <strong>${a.portfolio_volatility_annualized.toFixed(1)}%</strong> · 60d Max Corr: <strong>${a.max_pairwise_corr_60d.toFixed(2)}</strong> · Post Cash: <strong>${a.post_cash_pct.toFixed(1)}%</strong> (${fmtEur(a.post_cash_eur)})</div>
        ${(a.warnings || []).map((w) => `<div class="text-amber-300 text-[11px]">• Advisory: ${w}</div>`).join('')}`
      : `
        <div class="font-bold">✗ RISK BREACH DETECTED — Adjust Before Submitting</div>
        <div class="tnum text-[11px]">1D 95% VaR: <strong>${a.var_95_daily_pct.toFixed(2)}%</strong> (limit -${a.max_var_target.toFixed(2)}%) · 60d Max Corr: <strong>${a.max_pairwise_corr_60d.toFixed(2)}</strong> · Post Cash: <strong>${a.post_cash_pct.toFixed(1)}%</strong> (${fmtEur(a.post_cash_eur)})</div>
        ${(a.violations || []).map((v) => `<div class="text-rose-300 text-[11px]">• ${v}</div>`).join('')}`;

    const evals = a.order_evaluations || [];
    let evalCardsHtml = '';
    if (evals.length > 0) {
      evalCardsHtml = `
        <div class="pt-2.5 mt-2.5 border-t border-white/10 space-y-2">
          <div class="text-[10px] uppercase tracking-wider text-dark-muted font-semibold">System Technical &amp; Quantitative Evaluation per HITL Order</div>
          <div class="space-y-2">
            ${evals.map((ev) => {
              const isBuy = ev.action === 'BUY';
              const actPill = isBuy
                ? 'bg-emerald-950 text-emerald-300 border-emerald-700/60'
                : 'bg-rose-950 text-rose-300 border-rose-700/60';
              const verdPill = ev.verdict_code === 'ALIGNED'
                ? 'bg-emerald-950/90 text-emerald-300 border-emerald-700/60'
                : ev.verdict_code === 'CONTRARIAN'
                  ? 'bg-rose-950/90 text-rose-300 border-rose-700/60'
                  : 'bg-amber-950/90 text-amber-300 border-amber-700/60';
              const rankTxt = ev.universe_rank != null ? `Rank #${ev.universe_rank}/${ev.universe_total || 50}` : '';
              const convCls = Number(ev.blended_conviction) >= 0 ? 'text-emerald-400' : 'text-rose-400';
              const techCls = Number(ev.tech_score) >= 0 ? 'text-emerald-400' : 'text-rose-400';
              const tiltCls = Number(ev.macro_tilt) >= 0 ? 'text-emerald-400' : 'text-rose-400';
              const r21Cls = Number(ev.roc_21d_pct) >= 0 ? 'text-emerald-400' : 'text-rose-400';
              const r63Cls = Number(ev.roc_63d_pct) >= 0 ? 'text-emerald-400' : 'text-rose-400';
              const rfCls = Number(ev.rf_probability_pct) >= 50 ? 'text-emerald-300' : 'text-amber-300';
              const corrStr = ev.max_corr_with_portfolio != null ? Number(ev.max_corr_with_portfolio).toFixed(2) : '--';
              const flagsHtml = (ev.flags || []).length > 0
                ? `<div class="pt-1 space-y-0.5">${ev.flags.map((f) => `<div class="text-[11px] text-amber-300">⚠ ${f}</div>`).join('')}</div>`
                : '';
              return `
                <div class="bg-dark-bg/90 border border-dark-border rounded-xl p-3 space-y-2 text-slate-200">
                  <div class="flex flex-wrap items-center justify-between gap-2">
                    <div class="flex flex-wrap items-center gap-2">
                      <span class="px-2 py-0.5 rounded-md text-[10px] font-bold border ${actPill}">${ev.action}</span>
                      <span class="font-bold text-white">${ev.ticker}</span>
                      <span class="text-[11px] text-dark-muted tnum">${fmtEur(ev.amount_eur)} · Post Wt ${Number(ev.post_weight_pct).toFixed(1)}%</span>
                      ${rankTxt ? `<span class="px-1.5 py-0.5 rounded bg-dark-card border border-dark-border text-[10px] text-slate-300 tnum">${rankTxt}</span>` : ''}
                    </div>
                    <span class="px-2 py-0.5 rounded-full text-[10px] font-semibold border ${verdPill}">${ev.verdict_label}</span>
                  </div>
                  <div class="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2 bg-dark-card/60 border border-dark-border/70 rounded-lg px-2.5 py-2 text-[11px] tnum">
                    <div>
                      <div class="text-[9px] uppercase text-dark-muted">RF Alpha Prob</div>
                      <div class="font-semibold ${rfCls}">${Number(ev.rf_probability_pct).toFixed(1)}%</div>
                    </div>
                    <div>
                      <div class="text-[9px] uppercase text-dark-muted">Tech Score</div>
                      <div class="font-semibold ${techCls}">${Number(ev.tech_score) >= 0 ? '+' : ''}${Number(ev.tech_score).toFixed(3)}</div>
                    </div>
                    <div>
                      <div class="text-[9px] uppercase text-dark-muted">Macro Tilt</div>
                      <div class="font-semibold ${tiltCls}">${Number(ev.macro_tilt) >= 0 ? '+' : ''}${Number(ev.macro_tilt).toFixed(3)}</div>
                    </div>
                    <div>
                      <div class="text-[9px] uppercase text-dark-muted">Conviction</div>
                      <div class="font-bold ${convCls}">${Number(ev.blended_conviction) >= 0 ? '+' : ''}${Number(ev.blended_conviction).toFixed(3)}</div>
                    </div>
                    <div>
                      <div class="text-[9px] uppercase text-dark-muted">RSI (14d)</div>
                      <div class="font-semibold text-white">${Number(ev.rsi_14).toFixed(1)}</div>
                    </div>
                    <div>
                      <div class="text-[9px] uppercase text-dark-muted">21D / 63D</div>
                      <div class="font-semibold"><span class="${r21Cls}">${fmtPct(ev.roc_21d_pct, true)}</span> / <span class="${r63Cls}">${fmtPct(ev.roc_63d_pct, true)}</span></div>
                    </div>
                    <div>
                      <div class="text-[9px] uppercase text-dark-muted">σ60d / Corr</div>
                      <div class="font-semibold text-slate-200">${Number(ev.asset_vol_60d_pct).toFixed(1)}% / ${corrStr}</div>
                    </div>
                  </div>
                  <p class="text-[11px] text-dark-muted leading-relaxed">${ev.summary_reason}</p>
                  ${flagsHtml}
                </div>`;
            }).join('')}
          </div>
        </div>`;
    }

    box.className = `p-3.5 rounded-xl border ${bannerCls} text-xs space-y-1.5`;
    box.innerHTML = bannerHtml + evalCardsHtml;
  } catch (err) {
    showToast(`Audit error: ${err.message}`, 'error');
  }
}

// STEP 3: TICKET EXPORT & SAVE EXECUTED TRADES
function openBelfiusTicketModal() {
  const d = state.payload;
  if (!d) return;
  const finalOrds = getFinalOrdersPayload();
  const uniMap = Object.fromEntries(state.universeStats.map((u) => [u.ticker, u]));
  const propMap = Object.fromEntries((d.orders || []).map((o) => [o.ticker, o]));
  const lines = [
    `BELFIUS ReBel QDC ORDER TICKET — TEAM 29 (NO FOG FINANCE)`,
    `Session: ${d.trading_date} | Anchor Close (T-1): ${d.as_of_date} | Profile: ${d.risk_profile} | HITL Mode: ${state.hitlMode}`,
    `Current NAV: ${fmtEur(d.nav)} | Orders: ${finalOrds.length} / 5`,
    `-----------------------------------------------------------------------------`,
    ...(finalOrds.length === 0 ? ['HOLD — 0 orders submitted for this session.'] : finalOrds.map((o, i) => {
      const ref = propMap[o.ticker] || {};
      const px = Number(o.exec_price_eur || ref.limit_price_eur || 0);
      const units = px > 0 ? (o.amount_eur / px).toFixed(4) : 'Auto@T-1';
      const isin = ref.isin || (uniMap[o.ticker] && uniMap[o.ticker].isin) || 'See ETF Registry';
      return `${i + 1}. ${o.action.padEnd(4)} | ${o.ticker.padEnd(18)} | ISIN: ${isin} | €${o.amount_eur.toFixed(2)} | Est. ${units} units${px > 0 ? ' @ €' + px.toFixed(4) : ''}`;
    })),
  ];
  document.getElementById('ticket-text').textContent = lines.join('\n');
  document.getElementById('ticket-modal').classList.remove('hidden');
}

function closeBelfiusTicketModal() { document.getElementById('ticket-modal').classList.add('hidden'); }
async function copyTicketClipboard() {
  await navigator.clipboard.writeText(document.getElementById('ticket-text').textContent);
  showToast('Belfius QDC ticket copied to clipboard!', 'success');
}

async function saveExecutedSession() {
  const d = state.payload;
  if (!d) return;
  const finalOrds = getFinalOrdersPayload();
  const noteEl = state.hitlMode === 'MODIFY' ? document.getElementById('hitl-notes-input') : document.getElementById('hitl-notes-simple');
  const notes = (noteEl && noteEl.value.trim()) || '';

  setLoading(true);
  try {
    const res = await fetch('/api/journal/record', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        trading_date: d.trading_date,
        as_of_date: d.as_of_date,
        risk_profile: state.riskProfile,
        mode: state.hitlMode === 'APPROVE' ? 'MANDATE' : 'ADVISE',
        executed_orders: finalOrds,
        human_notes: notes,
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    const out = await res.json();
    showToast(`Saved (${out.entry.human_decision})! Recalculated NAV: ${fmtEur(out.recalculated_portfolio.total_nav_eur)}`, 'success');
    await fetchRebalance();
    await loadHitlJournal();
    await loadTradeHistory();
  } catch (err) {
    showToast(`Failed to record session: ${err.message}`, 'error');
  } finally {
    setLoading(false);
  }
}

// TAB 2: PORTFOLIO CHARTS, HITL JOURNAL & TRADE HISTORY
function renderPortfolioCharts() {
  const d = state.payload;
  if (!d) return;
  const pc = d.portfolio_chart || {};
  document.getElementById('pf-chart-ret').textContent = fmtPct(pc.current_return_pct || 0, true);
  document.getElementById('pf-chart-world').textContent = fmtPct(pc.benchmark_return_pct || 0, true);
  document.getElementById('pf-chart-alpha').textContent = fmtPct(pc.alpha_pct || 0, true);

  const ctx = document.getElementById('equityChart').getContext('2d');
  if (state.equityChart) state.equityChart.destroy();
  state.equityChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: pc.dates || [],
      datasets: [
        { label: 'Actual Portfolio (€)', data: pc.portfolio_nav || [], borderColor: '#B40036', backgroundColor: 'rgba(180,0,54,0.14)', fill: true, tension: 0.25, borderWidth: 2.5, pointRadius: 2 },
        { label: 'MSCI World (€)', data: pc.benchmark_nav_scaled || [], borderColor: '#38BDF8', borderDash: [5, 4], tension: 0.25, borderWidth: 1.8, pointRadius: 0 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#94A3B8', font: { size: 11 } } } },
      scales: {
        x: { grid: { color: '#141926' }, ticks: { color: '#8B9BB4', font: { size: 10 }, maxTicksLimit: 8 } },
        y: { grid: { color: '#141926' }, ticks: { color: '#8B9BB4', font: { size: 10 }, callback: (v) => `€${v}` } },
      },
    },
  });

  // Donut Chart + Holdings list
  const positions = d.positions || [];
  const cashPct = d.nav > 0 ? ((d.cash_eur / d.nav) * 100) : 100;
  document.getElementById('pf-alloc-sub').textContent = `${positions.length} ETFs · ${cashPct.toFixed(1)}% Cash`;

  const labels = [...positions.map((p) => p.ticker), 'Cash'];
  const vals = [...positions.map((p) => p.weight_pct), Number(cashPct.toFixed(1))];
  const palette = ['#B40036', '#C084FC', '#38BDF8', '#34D399', '#FBBF24', '#F472B6', '#64748B'];

  const dctx = document.getElementById('allocDonut').getContext('2d');
  if (state.allocDonut) state.allocDonut.destroy();
  state.allocDonut = new Chart(dctx, {
    type: 'doughnut',
    data: { labels, datasets: [{ data: vals, backgroundColor: labels.map((_, i) => i === labels.length - 1 ? '#334155' : palette[i % (palette.length - 1)]), borderColor: '#0E121B', borderWidth: 2 }] },
    options: { responsive: true, maintainAspectRatio: false, cutout: '68%', plugins: { legend: { display: false } } },
  });

  document.getElementById('pf-positions-list').innerHTML = [
    ...positions.map((p) => `<div class="flex justify-between"><span class="text-white">${p.ticker} <span class="text-dark-muted">(${p.shares} sh)</span></span><span>${fmtEur(p.market_value)} <strong class="text-rebel-lilac">${p.weight_pct.toFixed(1)}%</strong></span></div>`),
    `<div class="flex justify-between"><span class="text-emerald-400">Cash Reserve</span><span>${fmtEur(d.cash_eur)} <strong>${cashPct.toFixed(1)}%</strong></span></div>`,
  ].join('');
}

async function loadHitlJournal() {
  try {
    const res = await fetch('/api/journal');
    if (!res.ok) return;
    const data = await res.json();
    const act = data.actual_portfolio || {};
    const shd = data.ai_proposed_shadow_portfolio || {};
    const entries = data.entries || [];

    const vaEl = document.getElementById('pf-hitl-value-add');
    if (vaEl) {
      if (entries.length > 0) {
        vaEl.textContent = `Session ${data.active_session_id || 'session-001'} · Actual Executed NAV: ${fmtEur(act.total_nav_eur)} (${fmtPct(act.cumulative_return_pct, true)}) · Pure AI Shadow: ${fmtEur(shd.total_nav_eur)} · HITL Value-Add: ${fmtEur(data.hitl_value_add_eur)} (${fmtPct(data.hitl_value_add_pct, true)})`;
      } else {
        const archNote = data.archived_sessions_count > 0
          ? ` · ${data.archived_sessions_count} previous session(s) archived in repo logs`
          : '';
        vaEl.textContent = `Active Session: ${data.active_session_id || 'session-001'} · Fresh €10,000.00 cash${archNote}`;
      }
    }
    const tbody = document.getElementById('pf-journal-body');
    if (entries.length === 0) {
      tbody.innerHTML = '<tr><td colspan="5" class="py-6 text-center text-dark-muted">No HITL trades in this active session yet. Save trades from Step 3 to populate.</td></tr>';
      return;
    }
    tbody.innerHTML = entries.slice().reverse().map((e) => {
      const cls = e.human_decision === 'APPROVED' ? 'bg-emerald-950 text-emerald-300 border-emerald-700/60'
        : e.human_decision === 'MODIFIED' ? 'bg-amber-950 text-amber-300 border-amber-700/60'
        : 'bg-slate-800 text-slate-300 border-slate-700';
      const pStr = (e.proposed_orders || []).map((o) => `${o.action} ${o.ticker} (€${Number(o.amount_eur).toFixed(0)})`).join(', ') || 'HOLD';
      const xStr = (e.executed_orders || []).map((o) => `${o.action} ${o.ticker} (€${Number(o.amount_eur).toFixed(0)})`).join(', ') || 'HOLD';
      return `
        <tr class="hover:bg-dark-hover/50">
          <td class="py-3 px-4 tnum text-white whitespace-nowrap">${e.trading_date}</td>
          <td class="py-3 px-4"><span class="px-2 py-0.5 rounded-full text-[10px] font-semibold border ${cls}">${e.human_decision}</span></td>
          <td class="py-3 px-4 text-dark-muted">${pStr}</td>
          <td class="py-3 px-4 text-white font-medium">${xStr}</td>
          <td class="py-3 px-4 text-dark-muted">${e.human_notes || '—'}</td>
        </tr>`;
    }).join('');
  } catch (e) {}
}

async function loadTradeHistory() {
  try {
    const res = await fetch('/api/ledger/history');
    if (!res.ok) return;
    const data = await res.json();
    const trades = data.trade_log || [];
    const tbody = document.getElementById('pf-trades-body');
    if (trades.length === 0) {
      tbody.innerHTML = '<tr><td colspan="6" class="py-6 text-center text-dark-muted">No executed trades recorded yet.</td></tr>';
      return;
    }
    tbody.innerHTML = trades.map((t) => `
      <tr class="hover:bg-dark-hover/50">
        <td class="py-2.5 px-4 tnum text-dark-muted">${t.trade_date}</td>
        <td class="py-2.5 px-4"><span class="px-2 py-0.5 rounded text-[10px] font-bold ${t.action === 'BUY' ? 'bg-emerald-950 text-emerald-300' : 'bg-rose-950 text-rose-300'}">${t.action}</span></td>
        <td class="py-2.5 px-4 font-semibold text-white">${t.ticker}</td>
        <td class="py-2.5 px-4 tnum">${fmtEur(t.price)}</td>
        <td class="py-2.5 px-4 tnum">${Number(t.shares).toFixed(4)}</td>
        <td class="py-2.5 px-4 tnum font-semibold text-white">${fmtEur(t.total_amount)}</td>
      </tr>`).join('');
  } catch (e) {}
}

// TAB 3: MACRO & HITL NEWS
function renderMacroAndNewsTab(mb, headlines, hw) {
  const sp = Number(mb.stress_probability || 0);
  document.getElementById('mac-regime-title').textContent = `${mb.regime || 'NEUTRAL'} · Smooth 60% Tech / 40% Macro Tilts`;
  document.getElementById('mac-stress-val').textContent = `${(sp * 100).toFixed(1)}%`;
  const bar = document.getElementById('mac-stress-bar');
  bar.style.width = `${Math.max(3, Math.min(100, sp * 100))}%`;
  bar.className = `h-full transition-all ${sp >= 0.65 ? 'bg-rose-500' : sp >= 0.35 ? 'bg-amber-400' : 'bg-emerald-400'}`;

  const qr = mb.quantitative_rates || {};
  if (qr.mmsr_ois_release_date) {
    document.getElementById('mac-mmsr-tag').textContent = `ECB MMSR OIS Release: ${qr.mmsr_ois_release_date} (+21d lag)`;
  }
  const rates = [
    ['ECB €STR', qr.eur_estr != null ? `${qr.eur_estr.toFixed(2)}%` : '--'],
    ['EUR 2Y / 10Y', qr.eur_2y != null ? `${qr.eur_2y.toFixed(2)}% / ${qr.eur_10y.toFixed(2)}%` : '--'],
    ['US EFFR / 2Y', qr.us_effr != null ? `${qr.us_effr.toFixed(2)}% / ${qr.us_2y.toFixed(2)}%` : '--'],
    ['US Real / BE 10Y', qr.us_real_10y != null ? `${qr.us_real_10y.toFixed(2)}% / ${qr.us_breakeven_10y.toFixed(2)}%` : '--'],
    ['US HY OAS / VIX', `${qr.us_hy_oas != null ? qr.us_hy_oas.toFixed(2) + '%' : '--'} / ${mb.vix_level != null ? Number(mb.vix_level).toFixed(1) : '--'}`],
  ];
  document.getElementById('mac-rates-grid').innerHTML = rates.map(([k, v]) => `
    <div class="bg-dark-bg border border-dark-border rounded-xl p-3">
      <div class="text-[10px] text-dark-muted">${k}</div>
      <div class="font-bold text-white mt-0.5">${v}</div>
    </div>`).join('');

  const tilts = mb.theme_macro_tilts || {};
  document.getElementById('mac-tilts-pills').innerHTML = Object.entries(tilts)
    .filter(([k]) => k !== 'Defensive Sectors')
    .map(([k, v]) => {
      const cls = v > 0.05 ? 'bg-emerald-950/70 text-emerald-300 border-emerald-700/60'
        : v < -0.05 ? 'bg-rose-950/70 text-rose-300 border-rose-700/60'
        : 'bg-dark-bg text-slate-300 border-dark-border';
      return `<span class="px-2.5 py-1 rounded-lg border ${cls}">${k}: <strong>${v >= 0 ? '+' : ''}${Number(v).toFixed(2)}</strong></span>`;
    }).join('');

  const qh = mb.qualitative_hitl || {};
  document.getElementById('mac-pdfs-grid').innerHTML = `
    <div class="bg-dark-bg border border-dark-border rounded-xl p-4 space-y-1.5">
      <div class="flex justify-between"><span class="font-bold text-amber-300">Federal Reserve · ${qh.fed_pub_date || 'Latest'}</span><span class="text-[10px] text-dark-muted">Local PDF Archived</span></div>
      <div class="text-[11px] font-medium text-white/90">${qh.fed_title || 'FOMC Statement'}</div>
      <p class="text-dark-muted leading-relaxed">${qh.fed_executive_summary || 'Archived in data/central_bank_reports/fed/'}</p>
    </div>
    <div class="bg-dark-bg border border-dark-border rounded-xl p-4 space-y-1.5">
      <div class="flex justify-between"><span class="font-bold text-cyan-300">European Central Bank · ${qh.ecb_pub_date || 'Latest'}</span><span class="text-[10px] text-dark-muted">Local PDF Archived</span></div>
      <div class="text-[11px] font-medium text-white/90">${qh.ecb_title || 'ECB Report'}</div>
      <p class="text-dark-muted leading-relaxed">${qh.ecb_executive_summary || 'Archived in data/central_bank_reports/ecb/'}</p>
    </div>`;

  const alerts = [...(qh.divergence_alerts || []), ...(qh.binary_event_alerts || [])];
  const abox = document.getElementById('mac-alerts-box');
  if (alerts.length > 0) {
    abox.classList.remove('hidden');
    abox.innerHTML = alerts.map((a) => `<div>• ${a}</div>`).join('');
  } else {
    abox.classList.add('hidden');
  }

  document.getElementById('news-window-meta').textContent = `${headlines.length} articles · ${hw.date_range || 'Trailing 5 days'}`;
  if (!headlines.length) {
    document.getElementById('news-table-body').innerHTML = '<tr><td colspan="4" class="py-6 text-center text-dark-muted">No headlines in trailing 5-day window.</td></tr>';
  } else {
    document.getElementById('news-table-body').innerHTML = headlines.slice(0, 35).map((h) => `
      <tr class="hover:bg-dark-hover/50">
        <td class="py-2.5 px-4 tnum text-dark-muted whitespace-nowrap">${h.date}</td>
        <td class="py-2.5 px-4"><span class="px-2 py-0.5 rounded bg-dark-bg border border-dark-border text-[10px]">${h.category_theme}</span></td>
        <td class="py-2.5 px-4 text-slate-200">${h.title}</td>
        <td class="py-2.5 px-4 whitespace-nowrap"><a href="${h.article_url}" target="_blank" rel="noopener noreferrer" class="text-rebel-lilac hover:underline">${h.source} ↗</a></td>
      </tr>`).join('');
  }
}

// TAB 4: 50 ETF UNIVERSE
async function loadUniverseStats(asOfOverride = null, tradingDateOverride = null) {
  try {
    const asOf = asOfOverride || (state.payload && state.payload.as_of_date) || '';
    const tDate = tradingDateOverride || state.tradingDate || (state.payload && state.payload.trading_date) || '';
    const params = new URLSearchParams();
    if (asOf) params.set('as_of_date', asOf);
    if (tDate) params.set('trading_date', tDate);
    const qs = params.toString();
    const url = qs ? `/api/etf/universe-stats?${qs}` : '/api/etf/universe-stats';
    const res = await fetch(url);
    if (!res.ok) return;
    const data = await res.json();
    state.universeStats = data.statistics || data.etfs || (Array.isArray(data) ? data : []);
    const optPrev = document.getElementById('uni-opt-prev-win');
    if (optPrev && data.prev_window_date) {
      optPrev.textContent = `Prev Window (${data.prev_window_date.slice(5)})`;
    }
    const themes = [...new Set(state.universeStats.map((e) => e.theme))].sort();
    const sel = document.getElementById('uni-theme-filter');
    if (sel) {
      const prevVal = sel.value || 'ALL';
      sel.innerHTML = `<option value="ALL">All Themes (${state.universeStats.length} ETFs)</option>` +
        themes.map((t) => `<option value="${t}" ${t === prevVal ? 'selected' : ''}>${t}</option>`).join('');
    }
    renderUniverseTable();
    if (state.payload && state.payload.orders) renderStep1Orders(state.payload.orders);
    if (state.hitlMode === 'MODIFY') renderEditorRows();
  } catch (e) {}
}

function buildSparkline30d(history, changePct, latestPrice, rangeLabel = '30D', subLineOverride = null) {
  const pts = (Array.isArray(history) ? history : [])
    .filter((h) => h && Number.isFinite(Number(h.price)));
  if (pts.length < 2) {
    return '<span class="text-dark-muted">--</span>';
  }
  const prices = pts.map((h) => Number(h.price));
  const minP = Math.min(...prices);
  const maxP = Math.max(...prices);
  const span = maxP - minP;
  const w = 96;
  const h = 28;
  const padX = 2;
  const padY = 4;
  const coords = prices.map((p, i) => {
    const x = padX + (i / (prices.length - 1)) * (w - padX * 2);
    const y = span > 1e-9 ? padY + (1 - (p - minP) / span) * (h - padY * 2) : h / 2;
    return [Number(x.toFixed(1)), Number(y.toFixed(1))];
  });
  const linePts = coords.map(([x, y]) => `${x},${y}`).join(' ');
  const areaPts = `${coords[0][0]},${h - 1} ${linePts} ${coords[coords.length - 1][0]},${h - 1}`;
  const isUp = Number(changePct || 0) >= 0;
  const stroke = isUp ? '#34d399' : '#fb7185';
  const fill = isUp ? 'rgba(52, 211, 153, 0.14)' : 'rgba(251, 113, 133, 0.14)';
  const lastPt = coords[coords.length - 1];
  const firstH = pts[0];
  const lastH = pts[pts.length - 1];
  const tooltip = `${firstH.date}: €${Number(firstH.price).toFixed(2)} → ${lastH.date}: €${Number(lastH.price).toFixed(2)} | ${rangeLabel} Range: €${minP.toFixed(2)} – €${maxP.toFixed(2)}`;
  const subText = subLineOverride != null ? subLineOverride : (latestPrice != null ? `€${Number(latestPrice).toFixed(2)}` : '');

  return `
    <div class="flex items-center gap-2.5" title="${tooltip}">
      <svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" class="shrink-0 overflow-visible">
        <polygon points="${areaPts}" fill="${fill}" />
        <polyline points="${linePts}" fill="none" stroke="${stroke}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" />
        <circle cx="${lastPt[0]}" cy="${lastPt[1]}" r="2.2" fill="${stroke}" />
      </svg>
      <div class="tnum leading-tight whitespace-nowrap">
        <div class="text-[11px] font-semibold ${isUp ? 'text-emerald-400' : 'text-rose-400'}">${changePct != null ? fmtPct(changePct, true) : '--'}</div>
        <div class="text-[10px] text-dark-muted">${subText}</div>
      </div>
    </div>`;
}

function renderUniverseTable() {
  const q = (document.getElementById('uni-search').value || '').toLowerCase();
  const th = document.getElementById('uni-theme-filter').value || 'ALL';
  const horizon = (document.getElementById('uni-change-horizon') && document.getElementById('uni-change-horizon').value) || 'prev_window';
  const heldMap = new Map(getHeldPositions().map((p) => [p.ticker, p]));
  const rows = state.universeStats
    .filter((e) =>
      (th === 'ALL' || e.theme === th) &&
      ((e.ticker || '').toLowerCase().includes(q) || (e.full_name || '').toLowerCase().includes(q) || (e.isin || '').toLowerCase().includes(q))
    )
    .sort((a, b) => {
      const ha = heldMap.get(a.ticker);
      const hb = heldMap.get(b.ticker);
      if (ha && !hb) return -1;
      if (!ha && hb) return 1;
      if (ha && hb) return Number(hb.market_value || 0) - Number(ha.market_value || 0);
      return 0;
    });
  const tbody = document.getElementById('uni-table-body');
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="8" class="py-6 text-center text-dark-muted">No matching ETFs found.</td></tr>';
    return;
  }
  tbody.innerHTML = rows.map((e) => {
    const held = heldMap.get(e.ticker);
    const cagr = e.return_pa_pct != null ? e.return_pa_pct : e.cagr_pct;
    const vol = e.volatility_pa_pct != null ? e.volatility_pa_pct : e.volatility_pct;

    let sparkHtml = '';
    if (horizon === 'prev_window') {
      const eurDelta = e.change_prev_window_eur != null
        ? `${Number(e.change_prev_window_eur) > 0 ? '+' : Number(e.change_prev_window_eur) < 0 ? '-' : ''}€${Math.abs(Number(e.change_prev_window_eur)).toFixed(2)}`
        : null;
      const subLine = eurDelta != null && e.latest_close_price != null
        ? `${eurDelta} · €${Number(e.latest_close_price).toFixed(2)}`
        : null;
      sparkHtml = buildSparkline30d(
        e.price_history_prev_window,
        e.change_prev_window_pct,
        e.latest_close_price,
        `Prev Window (${e.prev_window_date || ''})`,
        subLine
      );
    } else if (horizon === '6m') {
      sparkHtml = buildSparkline30d(e.price_history_6m, e.momentum_6m_pct, e.latest_close_price, '6M');
    } else {
      sparkHtml = buildSparkline30d(e.price_history_30d, e.change_30d_pct, e.latest_close_price, '30D');
    }

    const rowCls = held
      ? 'bg-belfius/15 hover:bg-belfius/20 border-l-2 border-l-belfius'
      : 'hover:bg-dark-hover/50';
    const heldBadge = held
      ? `<span class="ml-1.5 px-1.5 py-0.5 rounded-full text-[9px] font-semibold bg-belfius/30 text-rebel-lilac border border-belfius/50 align-middle" title="Currently held: ${fmtEur(held.market_value)} (${Number(held.shares || 0).toFixed(2)} units)">HELD · ${Number(held.weight_pct || 0).toFixed(1)}%</span>`
      : '';
    return `
      <tr class="${rowCls}">
        <td class="py-2.5 px-4 font-bold text-white whitespace-nowrap">${e.ticker}${heldBadge}</td>
        <td class="py-2.5 px-4 text-dark-muted">${e.full_name || ''} <span class="font-mono text-[10px] text-slate-500">${e.isin || ''}</span></td>
        <td class="py-2.5 px-4 whitespace-nowrap"><span class="px-2 py-0.5 rounded bg-dark-bg border border-dark-border text-[10px]">${e.theme}</span></td>
        <td class="py-2 px-4 whitespace-nowrap">${sparkHtml}</td>
        <td class="py-2.5 px-4 tnum ${Number(cagr) >= 0 ? 'text-emerald-400' : 'text-rose-400'}">${cagr != null ? fmtPct(cagr, true) : '--'}</td>
        <td class="py-2.5 px-4 tnum text-slate-300">${vol != null ? fmtPct(vol) : '--'}</td>
        <td class="py-2.5 px-4 tnum text-rose-400">${e.max_drawdown_pct != null ? fmtPct(e.max_drawdown_pct) : '--'}</td>
        <td class="py-2.5 px-4 tnum text-white">${e.sharpe_ratio != null ? Number(e.sharpe_ratio).toFixed(2) : '--'}</td>
      </tr>`;
  }).join('');
}

// HEADER & SETTINGS ACTIONS
async function refreshMarketPrices() {
  setLoading(true);
  try {
    const res = await fetch('/api/data/refresh', { method: 'POST' });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    if (Array.isArray(data.available_dates) && data.available_dates.length > 0) {
      const sortedDesc = [...data.available_dates].sort().reverse();
      state.availableDates = sortedDesc;
      if (data.current_trading_date) {
        state.tradingDate = data.current_trading_date;
      }
      const recentDates = sortedDesc.slice(0, 60);
      if (state.tradingDate && !recentDates.includes(state.tradingDate)) {
        recentDates.unshift(state.tradingDate);
      }
      const sel = document.getElementById('header-date-select');
      if (sel) {
        sel.innerHTML = recentDates
          .map((dt) => `<option value="${dt}" ${dt === state.tradingDate ? 'selected' : ''}>${dt}</option>`).join('');
      }
    }
    showToast(data.message || 'Market prices & live news refreshed cleanly.', 'success');
    await loadUniverseStats(data.as_of_market_date || null);
    await fetchRebalance();
  } catch (err) {
    showToast(`Price refresh notice: ${err.message}`, 'error');
  } finally {
    setLoading(false);
  }
}

async function refreshLiveNews() {
  setLoading(true);
  try {
    const res = await fetch('/api/news/refresh', { method: 'POST' });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    showToast(data.message || 'Live news headlines refreshed.', 'success');
    await fetchRebalance();
  } catch (err) {
    showToast(`News refresh notice: ${err.message}`, 'error');
  } finally {
    setLoading(false);
  }
}

async function stepNextSession() {
  toggleSettingsMenu();
  const res = await fetch('/api/simulation/step', { method: 'POST' });
  if (res.ok) {
    const s = await res.json();
    state.tradingDate = s.current_trading_date;
    document.getElementById('header-date-select').value = state.tradingDate;
    await fetchRebalance();
  }
}

async function resetPortfolio() {
  toggleSettingsMenu();
  if (!confirm('Close the current session (archived safely in repo logs) and reset the Web UI portfolio to €10,000 cash?')) return;
  setLoading(true);
  try {
    const res = await fetch('/api/reset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ trading_date: state.tradingDate }),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    state.draftOrders = [];
    state.hitlMode = 'APPROVE';
    const auditBox = document.getElementById('step2-audit-result');
    if (auditBox) auditBox.classList.add('hidden');
    showToast(data.message || 'Portfolio reset to €10,000 cash (new session started).', 'info');
    await fetchRebalance();
    await loadHitlJournal();
    await loadTradeHistory();
    renderPortfolioCharts();
    if (state.universeStats.length > 0) renderUniverseTable();
  } catch (err) {
    showToast(`Reset error: ${err.message}`, 'error');
  } finally {
    setLoading(false);
  }
}

window.addEventListener('DOMContentLoaded', initApp);
